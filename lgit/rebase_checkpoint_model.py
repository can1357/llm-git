"""Adjudicate semantic drift on a committed private checkpoint, without writing Git state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from . import api
from .errors import LgitError
from .rebase_oracle import (
    MAX_FILES,
    MAX_INTENT,
    MAX_SCOPED_BLOB,
    REGULAR,
    Evidence,
    Family,
    Ledger,
    ProtocolError,
    _index_entries,
    adjudicate,
    as_text,
    digest,
    display,
    object_sizes,
    path_id,
    read_git,
    safe_path,
    saved_question,
    string,
    tree_entries,
    watcher_active,
    watcher_ok,
)
from .rebase_plan import native_action
from .rebase_regions import checkpoint_regions
from .rebase_types import Plan, Resolution, Stage, Stop
from .rebase_workers import (
    TextFilePacket,
    _candidate_bytes,
    _dispatch,
    _family_key,
    _siblings,
    _verify_migration,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from .config import CommitConfig
    from .rebase_reorder import ReorderEvidence

_MAX_EVIDENCE_BYTES = 2_048_000
_DRIVER = "checkpoint-model"


def _clean_detached(stop: Stop) -> None:
    status = read_git(
        stop.work,
        [
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.untrackedCache=false",
            "status",
            "--porcelain=v2",
            "--branch",
            "-z",
            "--untracked-files=all",
            "--ignore-submodules=none",
        ],
    )
    if status != f"# branch.oid {stop.head}\0# branch.head (detached)\0".encode("ascii"):
        raise ProtocolError("private checkpoint HEAD, index or worktree changed or is not clean and detached")


def _projection_commits(stop: Stop, evidence: Evidence) -> dict[str, str]:
    old_parents = tuple(evidence.action["original"]["parents"])
    parents = tuple(evidence.action["current"]["parents"])
    if not 1 <= len(parents) <= 2 or len(old_parents) > 2:
        raise ProtocolError("checkpoint parent projections are unavailable or exceed the review scope")
    assert stop.original is not None
    commits = {"checkpoint": stop.head, "original_action": stop.original}
    for label, parent_ids in (("original_parent", old_parents), ("rebased_parent", parents)):
        commits.update({f"{label}_{idx}": oid for idx, oid in enumerate(parent_ids, 1)})
    if (stop.state_dir / "native" / "request.json").is_file():
        action = native_action(stop.work, stop.state_dir, stop.plan, stop.original)
        if (
            action.current_parents != parents
            or action.expected_parents != parents
            or action.original_parents != old_parents
        ):
            raise ProtocolError("checkpoint parents differ from the pinned native action")
        evidence.action.update(action_kind=action.kind, disposition=action.disposition, before=action.before)
    return commits


@dataclass(frozen=True, slots=True)
class _CheckpointFile(TextFilePacket):
    projections: dict[str, Stage | None]

    @property
    def expected(self) -> Stage | None:
        return self.projections["checkpoint"]

    def choices(self) -> dict[str, dict[str, str]]:
        choices = {"keep": {"op": "keep"}}
        if self.regions:
            choices["adapt_regions"] = {"op": "adapt_regions"}
        choices.update(
            (role, {"op": "take_projection" if entry else "delete", "projection": role})
            for role, entry in self.projections.items()
            if (role in {"original_action", "reorder_tip"} or role.startswith("rebased_parent_"))
            and entry != self.expected
        )
        return choices

    def fact(self) -> dict[str, Any]:
        return {**TextFilePacket.fact(self), "oracle_choices": list(self.choices())}

    def references(self, authored: Sequence[str] | None = None) -> dict[str, Any]:
        return {
            "projections": {
                role: {"mode": stage.mode, "oid": stage.oid} if stage is not None else None
                for role, stage in self.projections.items()
            },
            **TextFilePacket.references(self, authored),
        }


def _files(
    stop: Stop,
    evidence: Evidence,
    commits: dict[str, str],
    paths: Sequence[bytes],
    reorder_paths: set[bytes],
    migrations: dict[bytes, ReorderEvidence],
) -> tuple[_CheckpointFile, ...]:
    trees = {
        oid: tree_entries(stop.work, oid, paths)
        for oid in dict.fromkeys(oid for role, oid in commits.items() if role != "reorder_tip")
    }
    reorder_tree = tree_entries(stop.work, commits["reorder_tip"], sorted(reorder_paths)) if reorder_paths else {}
    stages = {stage for tree in (*trees.values(), reorder_tree) for stage in tree.values()}
    if any(stage.mode not in REGULAR for stage in stages):
        raise ProtocolError("checkpoint projections require manual file-kind review")
    ids = list(dict.fromkeys(stage.oid for stage in stages))
    sizes = object_sizes(stop.work, ids)
    if (
        any(sizes.get(oid, MAX_SCOPED_BLOB + 1) > MAX_SCOPED_BLOB for oid in ids)
        or sum(sizes.values()) > _MAX_EVIDENCE_BYTES
    ):
        raise ProtocolError("checkpoint projections exceed the bounded blob budget")
    stop.prefetch(stages)
    by_oid = {stage.oid: stage for stage in stages}
    texts = {oid: as_text(stop.blob(stage)) for oid, stage in by_oid.items()}
    files = []
    for path in paths:
        fid = path_id(path)
        projections = {role: trees[oid].get(path) for role, oid in commits.items() if role != "reorder_tip"}
        if path in reorder_paths:
            projections["reorder_tip"] = reorder_tree.get(path)
        content = {role: texts[stage.oid] if stage else None for role, stage in projections.items()}
        for stage in projections.values():
            if stage:
                evidence.blob_paths.setdefault(stage.oid, set()).add(fid)
        stage = projections["checkpoint"]
        candidate = content["checkpoint"]
        raw = stop.blob(stage) if stage else None
        candidate_oid = evidence.register_preimage(fid, raw) if raw is not None else "absent"
        migration = migrations.get(path)
        pinned: list[Any] = [
            fid,
            candidate_oid,
            [(role, item.mode, item.oid) if item else (role,) for role, item in projections.items()],
        ]
        if migration:
            pinned.append([migration.contract_key, migration.wire()])
        binding = digest(pinned)
        regions = (
            checkpoint_regions(
                binding,
                candidate,
                content.get("original_parent_1") or "",
                content["original_action"] or "",
                content["rebased_parent_1"] or "",
            )
            if candidate is not None
            else ()
        )
        files.append(
            _CheckpointFile(
                path,
                fid,
                tuple(content.values()),
                raw,
                candidate,
                candidate_oid,
                stage.mode if stage else None,
                regions,
                binding,
                projections,
                migration=migration,
            )
        )
    return tuple(files)


def _validate_choices(raw: Any, files: dict[str, _CheckpointFile]) -> list[dict[str, Any]]:
    if not isinstance(raw, dict):
        raise ProtocolError("choices: use a JSON object mapping reviewed file IDs to one listed role each")
    if raw.keys() - files.keys():
        raise ProtocolError("checkpoint choice path is outside the authorized scope")
    choices = []
    for fid, role in raw.items():
        allowed = files[fid].choices()
        if not isinstance(role, str) or role not in allowed:
            raise ProtocolError(f"choices.{fid}: choose one listed role: {', '.join(allowed)}")
        choices.append({"file_id": fid, **allowed[role]})
    for fid, file in files.items():
        if not file.regions and fid not in raw:
            raise ProtocolError(f"choices.{fid}: choose a listed exact role or ask the user")
    return choices


async def _implement(
    stop: Stop,
    evidence: Evidence,
    siblings: dict[str, Any],
    files: dict[str, _CheckpointFile],
    previous: Sequence[dict[str, Any]],
    rules: Sequence[dict[str, Any]],
    config: CommitConfig,
    *,
    intent: str,
    require_current: Callable[[], None],
) -> list[Resolution]:
    choices = {choice["file_id"]: choice for rule in rules for choice in rule["choices"]}
    if choices.keys() - files.keys() or any(
        {key: value for key, value in choice.items() if key != "file_id"} not in files[fid].choices().values()
        for fid, choice in choices.items()
    ):
        raise ProtocolError("checkpoint ruling no longer matches the authorized projection roles")
    resolutions = {}
    mixed = []
    for fid, file in files.items():
        choice = choices.get(fid, {"op": "adapt_regions"})
        op = choice["op"]
        if op == "adapt_regions":
            mixed.append(file)
            continue
        selected = file.expected if op == "keep" else file.projections[choice["projection"]]
        resolution = Resolution(
            file.path,
            selected.mode if selected else None,
            oid=selected.oid if selected else None,
            driver=_DRIVER,
            expected=file.expected,
        )
        _verify_migration(stop, file, resolution)
        resolutions[file.path] = resolution
    if mixed:
        answer = await _dispatch(
            stop,
            tuple(mixed),
            evidence,
            siblings,
            [*previous, *rules],
            replace(config, max_retries=1),
            intent=intent,
            require_current=require_current,
        )
        require_current()
        if answer.blocked:
            raise ProtocolError(answer.blocked)
        if answer.questions:
            question = answer.questions[0].value["question"]
            raise ProtocolError(f"could not implement the scoped ruling: {question!r}")
        resolutions.update(
            (edit.path, replace(edit, driver=_DRIVER, expected=files[path_id(edit.path)].expected))
            for edit in answer.resolutions
        )
    if resolutions.keys() != {file.path for file in files.values()}:
        raise ProtocolError("checkpoint resolutions do not cover exactly the reviewed paths")
    _watchers(stop, evidence, resolutions, previous, rules)
    return sorted(resolutions.values(), key=lambda result: result.path)


def _watchers(
    stop: Stop,
    evidence: Evidence,
    proposed: dict[bytes, Resolution],
    previous: Sequence[dict[str, Any]],
    rules: Sequence[dict[str, Any]],
) -> None:
    # Never replace an earlier watcher with one that accepts the contradiction.
    order = {oid: pos for pos, oid in enumerate(stop.plan.order or stop.plan.commits)}
    for rule in [*previous, *rules]:
        for watch in rule["watchers"]:
            path = evidence.paths.get(watch["file_id"])
            if path is None or not watcher_active(watch, stop.original, order):
                continue
            if path in proposed:
                edit = proposed[path]
                present, data = edit.mode is not None, edit.data
                if edit.oid is not None and data is None and watch["op"] not in ("present", "missing"):
                    assert edit.mode is not None
                    data = stop.blob(Stage(edit.mode, edit.oid))
            elif rule in rules:
                row = evidence.siblings[watch["file_id"]].get("staged")
                present, data = row is not None, None
                if (
                    row
                    and row["mode"] in REGULAR
                    and watch["op"] not in ("present", "missing")
                    and object_sizes(stop.work, [row["oid"]]).get(row["oid"], MAX_SCOPED_BLOB + 1) <= MAX_SCOPED_BLOB
                ):
                    data = stop.blob(Stage(row["mode"], row["oid"]))
            else:
                continue  # Previous watchers on untouched paths remain the verifier's responsibility.
            if not watcher_ok(watch, present, data):
                raise ProtocolError(
                    f"checkpoint candidate contradicts required watcher {rule['id']} for {display(path)}"
                )


async def review_checkpoint(
    work: Path,
    state_dir: Path,
    plan: Plan,
    original: str,
    paths: Sequence[bytes],
    reason: str,
    config: CommitConfig,
    *,
    intent: str,
) -> tuple[list[Resolution], str | None]:
    """Return exactly the reviewed stage-zero-bound proposals, or pause without any edits."""
    if not paths:
        return [], None
    try:
        ordered = sorted(paths)
        if len(ordered) > MAX_FILES or sum(map(len, ordered)) > 24_000:
            raise ProtocolError("checkpoint path scope exceeds the review budget")
        if len(set(ordered)) != len(ordered) or any(not safe_path(path) for path in ordered):
            raise ProtocolError("duplicate or unsafe checkpoint review path")
        string(reason, MAX_INTENT)
        string(intent, MAX_INTENT, empty=True)
        if original not in plan.commits:
            raise ProtocolError("checkpoint original action is not in the pinned replay")
        stop = Stop(work, state_dir, plan, "checkpoint", original, ())
        _clean_detached(stop)
        evidence = Evidence.gather(stop, ordered)
        commits = _projection_commits(stop, evidence)
        reorder_paths: set[bytes] = set()
        migrations: dict[bytes, ReorderEvidence] = {}
        if plan.pure_reorder:
            from .rebase_reorder import reorder_checkpoint_evidence
            from .rebase_verify import reorder_tip_paths

            migrations = reorder_checkpoint_evidence(stop, commits["rebased_parent_1"], ordered)

            reorder_paths = reorder_tip_paths(work, plan, original, ordered)
            if reorder_paths:
                commits["reorder_tip"] = plan.source
        evidence.action.update(
            verification_reason=reason,
            committed_projections=commits,
            projection_policy="Checkpoint is stage zero. Other projections are pinned commit trees, not Git conflict stages.",
        )
        files = {file.fid: file for file in _files(stop, evidence, commits, ordered, reorder_paths, migrations)}
        # Every proposed object must be a *changed*, crossed path at its actual
        # last writer. Earlier checkpoints and mixed reviews retain their normal choices.
        confirming_endpoints = bool(reorder_paths) and all("reorder_tip" in file.choices() for file in files.values())
        expected = {file.path: file.expected for file in files.values() if file.expected is not None}

        def require_current() -> None:
            _clean_detached(stop)
            if (
                _index_entries(work, ordered) != expected
                or not evidence.siblings_unchanged()
                or any(
                    _candidate_bytes(work, file.path, expected_mode=file.mode) != file.work_bytes
                    for file in files.values()
                )
            ):
                raise ProtocolError("private checkpoint stage-zero or worktree preimage changed")

        require_current()
        siblings = _siblings(evidence)
        sibling_facts = {
            fid: {
                "file_id": fid,
                "path": row["path"],
                "projections": {
                    "original_parent_1": row.get("before"),
                    "original_action": row.get("after"),
                    "checkpoint_index": row.get("staged"),
                },
                **({"original_delta_excerpt": row["delta"]} if "delta" in row else {}),
            }
            for fid, row in siblings.items()
        }
        operation = "confirm-endpoint-objects" if confirming_endpoints else "checkpoint"
        identity = (
            operation + "-" + digest([stop.fingerprint(), [file.binding for file in files.values()], sibling_facts])
        )
        ledger = Ledger(state_dir)
        prior = ledger.latest(identity)
        context = digest(intent)
        if prior and prior["questions"] and prior["context"] == context:
            return [], saved_question(prior)
        order = {oid: pos for pos, oid in enumerate(plan.order or plan.commits)}
        previous = [
            rule
            for rule in ledger.watcher_rules()
            if any(watch["file_id"] in files and watcher_active(watch, original, order) for watch in rule["watchers"])
        ]
        bindings = {fid: digest([identity, file.binding, context]) for fid, file in files.items()}
        name = (
            "confirm exact endpoints at their last writer"
            if confirming_endpoints
            else "verified checkpoint contract ownership"
        )
        members = tuple(files)
        scope = tuple(sorted(evidence.paths))
        facts = {fid: file.fact() for fid, file in files.items()} | sibling_facts
        facts["checkpoint-contract"] = {
            "verification_reason": reason,
            "active_prior_watchers": {
                rule["id"]: [
                    watch
                    for watch in rule["watchers"]
                    if watch["file_id"] in files and watcher_active(watch, original, order)
                ]
                for rule in previous
            },
            "choice_format": (
                'Return a choices object: {"<file_id>":"<listed role>"}. Each role must appear in the file’s '
                "oracle_choices. Use keep to retain the checkpoint or adapt_regions for scoped worker edits. "
                "Named roles select exact projections, including absence. Use reorder_tip only where listed for its "
                "authorized last writer. A path with no edit regions needs an exact role."
            ),
        }
        if confirming_endpoints:
            for fid in members:
                facts[fid]["oracle_choices"] = ["reorder_tip"]
            facts["checkpoint-contract"]["choice_format"] = (
                'Confirm all listed reorder_tip entries with {"confirm":true}, or decline with '
                '{"confirm":false,"question":"…"}. No partial or textual adaptation reaches the required endpoint.'
            )
        family = Family(
            _family_key(stop, name, [identity, context]),
            name,
            members,
            scope,
            (
                {
                    "question": (
                        "Can this writer apply the listed exact endpoints to all reviewed paths?"
                        if confirming_endpoints
                        else "Which action owns the contract identified by the verifier, and what must this checkpoint preserve?"
                    ),
                    "alternatives": (
                        ["Confirm these exact endpoint objects", "Decline and ask the user"]
                        if confirming_endpoints
                        else ["Keep the checkpoint", "Authorize an exact named projection", "Adapt the scoped content"]
                    ),
                    "evidence_refs": [*members[: MAX_FILES - 1], "checkpoint-contract"],
                    "affected_facts": ["Contract evidence, ordered parents, and earlier active watchers"],
                },
            ),
            facts,
            bindings,
        )
        resolutions: list[Resolution] = []

        async def accept(entry: dict[str, Any]) -> None:
            nonlocal resolutions
            resolutions = await _implement(
                stop,
                evidence,
                sibling_facts,
                files,
                previous,
                entry["rules"],
                config,
                intent=intent,
                require_current=require_current,
            )

        reused = prior if prior and prior["rules"] and prior["context"] == context else None
        if reused:
            reused_ids = {rule["id"] for rule in reused["rules"]}
            previous = [rule for rule in previous if rule["id"] not in reused_ids]
            reused_choices = [choice for rule in reused["rules"] for choice in rule["choices"]]
            direct = len(reused_choices) == len(files) and all(
                choice["op"] != "adapt_regions" for choice in reused_choices
            )
            if direct:
                await accept(reused)
                require_current()
                return resolutions, None
        config.resolve_secrets()
        parallelism = min(len(files), max(1, config.rebase_parallelism))
        async with api.oneshot_pool(config, parallelism=parallelism):
            require_current()
            if reused:
                await accept(reused)
                blocked = None
            else:
                _, blocked = await adjudicate(
                    stop,
                    evidence,
                    ledger,
                    identity,
                    [family],
                    config,
                    intent=intent,
                    previous=prior if prior and prior["questions"] else None,
                    validate_choices=lambda raw, _family: _validate_choices(raw, files),
                    require_current=require_current,
                    accept_rules=accept,
                    endpoint_entries=(
                        {
                            fid: {"mode": stage.mode, "oid": stage.oid}
                            if (stage := file.projections["reorder_tip"])
                            else None
                            for fid, file in files.items()
                        }
                        if confirming_endpoints
                        else None
                    ),
                )
        require_current()
        return ([], blocked) if blocked else (resolutions, None)
    except (ProtocolError, LgitError, OSError) as exc:
        return [], f"Rebase checkpoint review stopped: {exc}"
