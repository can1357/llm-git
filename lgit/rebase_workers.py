"""Rebase worker coordinator. Workers propose immutable scoped resolutions; Git has one writer."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from . import api, profile
from .errors import LgitError
from .rebase_conflicts import related_stages
from .rebase_oracle import (
    MAX_FILES,
    MAX_INTENT,
    MAX_SCOPED_BLOB,
    REGULAR,
    Evidence,
    EvidenceLimit,
    Family,
    Ledger,
    ProtocolError,
    _model_response,
    _native_choices,
    adjudicate,
    as_text,
    canonical,
    digest,
    display,
    fields,
    object_sizes,
    path_id,
    read_git,
    safe_path,
    saved_question,
    string,
    watcher_active,
    watcher_ok,
)
from .rebase_regions import (
    INSERTION_ORDERS,
    MAX_REPLACEMENT,
    Region,
    conflict_regions,
    fence_counts,
    projected_dependencies,
    projects_dependency,
)
from .rebase_types import Conflict, Resolution, Stage, Stop, write_json

if TYPE_CHECKING:
    from pathlib import Path

    from tree_sitter import Node

    from .config import CommitConfig
    from .rebase_producers import RecordCollision
    from .rebase_reorder import ReorderEvidence

_SCHEMA = 4
_MAX_WORKER_INPUT = 96_000
_MAX_BATCH_REGION_BYTES = 28_000
_MAX_BATCH_REGIONS = 12
_MAX_BATCHES = 16
_MAX_CONTEXT = 800
_MAX_NEARBY_BYTES = 8_000
_MAX_QUESTION = 700
_MAX_FAMILY = 120
_MAX_OPTIONS = 4
_MAX_OPTION = 180


@dataclass(frozen=True, slots=True)
class TextFilePacket:
    path: bytes
    fid: str
    sides: tuple[str | None, ...]
    work_bytes: bytes | None
    candidate: str | None
    input_oid: str
    mode: str | None
    regions: tuple[Region, ...]
    binding: str
    migration: ReorderEvidence | None = field(default=None, kw_only=True)

    def wire(self, units: Sequence[tuple[str, EditUnit]]) -> dict[str, Any]:
        authored = (
            [text for _, unit in units if unit.region is not None for text in _authored(unit.region) if text]
            if self.migration
            else None
        )
        return {
            "id": self.fid,
            "display_path": display(self.path),
            "candidate_oid": self.input_oid,
            "regions": [unit.wire(alias) for alias, unit in units],
            **self.references(authored),
        }

    def fact(self) -> dict[str, Any]:
        relevant = [region for region in self.regions if region.required] or self.regions
        return {
            "file_id": self.fid,
            "display_path": display(self.path),
            "candidate_oid": self.input_oid,
            **self.references(),
            "region_samples": [
                {
                    "kind": region.kind,
                    "candidate_lines": [region.first_line, region.last_line],
                    "slices": {
                        key: None if text is None else _excerpt(text, cap=260)
                        for key, text in zip(("base", "current", "incoming"), region.sides, strict=True)
                    },
                }
                for region in relevant[:3]
            ],
        }

    def references(self, authored: Sequence[str] | None = None) -> dict[str, Any]:
        return {"upstream_migration": self.migration.wire(authored)} if self.migration else {}


def _authored(region: Region) -> tuple[str | None, ...]:
    """The slices a region's edit writes: a conflict's incoming side, else the landed text.

    A checkpoint region also carries the original authored hunk, absent when its base is ambiguous.
    """
    if region.kind == "conflict":
        return (region.sides[2],)
    if region.kind == "checkpoint":
        return region.sides[1], region.sides[2]
    return (region.sides[1],)


@dataclass(frozen=True, slots=True)
class FilePacket(TextFilePacket):
    stages: tuple[Stage | None, Stage | None, Stage | None]

    def references(self, authored: Sequence[str] | None = None) -> dict[str, Any]:
        return {
            "stages": [
                {"stage": number, "oid": stage.oid, "mode": stage.mode} if stage else None
                for number, stage in enumerate(self.stages, 1)
            ],
            **TextFilePacket.references(self, authored),
        }

    def fact(self) -> dict[str, Any]:
        facts = TextFilePacket.fact(self)
        if not self.regions:
            facts["stage_samples"] = [None if side is None else _excerpt(side, cap=440) for side in self.sides]
        if self.migration:
            clean_uses = []
            for region in self.regions:
                authored = region.sides[1]
                if region.kind == "projected" and authored:
                    clean_uses.append(
                        {"candidate_lines": [region.first_line, region.last_line], "text": _excerpt(authored, cap=360)}
                    )
                    if len(clean_uses) == 4:
                        break
            if clean_uses:
                facts["clean_applied_api_uses"] = clean_uses
        return facts


def _excerpt(text: str, *, cap: int = _MAX_CONTEXT) -> str:
    if len(text) <= cap:
        return text
    return f"{text[: cap * 3 // 4]}\n[excerpt; see pinned object references]\n{text[-cap // 4 :]}"


def _stages(c: Conflict) -> tuple[Stage | None, Stage | None, Stage | None]:
    return (c.base, c.current, c.incoming)


def _candidate_bytes(work: Path, path: bytes, *, expected_mode: str | None = None) -> bytes | None:
    # Open every component relative to an already opened private directory. Never follow a
    # repository symlink or open an untrusted device/blocking special file as content evidence.
    parts = path.split(b"/")
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        with os.fdopen(os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as file:
            file_stat = os.fstat(file.fileno())
            if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size > MAX_SCOPED_BLOB:
                raise ProtocolError("private candidate is not bounded regular text")
            if expected_mode is not None and bool(file_stat.st_mode & stat.S_IXUSR) != (expected_mode == "100755"):
                raise ProtocolError("private candidate executable mode changed")
            data = file.read(MAX_SCOPED_BLOB + 1)
            if len(data) > MAX_SCOPED_BLOB:
                raise ProtocolError("private candidate grew beyond the text budget")
            return data
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ProtocolError("private candidate path could not be read safely") from exc
    finally:
        os.close(fd)


def _file_packet(stop: Stop, conflict: Conflict, evidence: Evidence, migration: ReorderEvidence | None) -> FilePacket:
    stages = _stages(conflict)
    base, current, incoming = (as_text(stop.blob(stage)) if stage else None for stage in stages)
    sides = (base, current, incoming)
    raw = _candidate_bytes(stop.work, conflict.path)
    candidate = as_text(raw) if raw is not None else None
    if candidate is None and conflict.current is not None and conflict.incoming is not None:
        raise ProtocolError("tracked conflict candidate is missing")
    mode = None
    if conflict.current and conflict.incoming:
        if conflict.current.mode == conflict.incoming.mode:
            mode = conflict.current.mode
        elif conflict.base and conflict.current.mode == conflict.base.mode:
            mode = conflict.incoming.mode
        elif conflict.base and conflict.incoming.mode == conflict.base.mode:
            mode = conflict.current.mode
    elif survivor := conflict.current or conflict.incoming:
        mode = survivor.mode
    fid = path_id(conflict.path)
    oid = evidence.register_preimage(fid, raw) if raw is not None else "absent"
    pinned: list[Any] = [fid, [(stage.mode, stage.oid) if stage else None for stage in stages], oid]
    if migration:
        pinned.append([migration.contract_key, migration.wire()])
    binding = digest(pinned)
    regions = (
        conflict_regions(binding, candidate, sides, migration_line=migration.required if migration else None)
        if candidate is not None
        else ()
    )
    return FilePacket(
        conflict.path, fid, sides, raw, candidate, oid, mode, regions, binding, stages, migration=migration
    )


def _side_ops(file: FilePacket) -> list[dict[str, Any]]:
    base, current, incoming = file.stages
    if current == incoming or incoming == base:
        won, number = current, 2
    elif current == base:
        won, number = incoming, 3
    else:
        return []
    return [{"op": "delete"}] if won is None else [{"op": "take_stage", "stage": number}]


@dataclass(frozen=True, slots=True)
class EditUnit:
    id: str
    file: TextFilePacket
    region: Region | None
    allowed: tuple[dict[str, Any], ...] = ()
    decide_projection: bool = False
    parent_api: str | None = None

    @property
    def required(self) -> bool:
        return (
            self.region is None
            or self.region.required
            or self.decide_projection
            or (self.region.kind == "checkpoint" and len(self.file.regions) == 1)
        )

    def wire(self, alias: str) -> dict[str, Any]:
        if self.region is not None:
            return self.region.wire(
                alias, required=self.required, keep=self.decide_projection, parent_api=self.parent_api
            )
        return {"id": alias, "kind": "whole_file", "required": True, "choices": []}


def _requires_reorder_adaptation(file: TextFilePacket) -> bool:
    return bool(file.migration and file.migration.risk and file.regions)


def _parent_api(migration: ReorderEvidence, authored: str) -> str | None:
    alternative = migration.parent_api(authored)
    if alternative is None or alternative == authored or len(alternative.encode()) > MAX_REPLACEMENT:
        return None
    return alternative


def _units(file: TextFilePacket, rules: Sequence[dict[str, Any]]) -> list[EditUnit]:
    if isinstance(file, FilePacket):
        choices = [
            {key: value for key, value in choice.items() if key != "file_id"}
            for rule in rules
            for choice in rule["choices"]
            if choice["file_id"] == file.fid
        ]
        if choices and _requires_reorder_adaptation(file):
            raise ProtocolError("whole-file choice would discard scoped reorder adaptations")
        if choices or file.mode is None or not (file.regions and file.stages[1] and file.stages[2]):
            unique = {canonical(choice): choice for choice in choices}
            if len(unique) > 1:
                raise ProtocolError("active rulings disagree on the exact whole-file edit")
            allowed = tuple(unique.values()) if unique else tuple(_side_ops(file))
            return [EditUnit("file-choice-" + digest(file.binding)[:24], file, None, allowed)]
        if file.migration:
            return [
                EditUnit(
                    region.id,
                    file,
                    region,
                    decide_projection=not region.required,
                    parent_api=_parent_api(file.migration, region.sides[1] or "") if not region.required else None,
                )
                for region in file.regions
            ]
        if not rules:
            related = projected_dependencies(file.regions)
            return [
                EditUnit(region.id, file, region)
                for region in file.regions
                if region.required or projects_dependency(region, related)
            ]
    return [
        EditUnit(
            region.id,
            file,
            region,
            decide_projection=bool(file.migration and file.migration.required(region.sides[1] or "")),
            parent_api=_parent_api(file.migration, region.sides[1] or "") if file.migration else None,
        )
        for region in file.regions
    ]


@dataclass(frozen=True, slots=True)
class Packet:
    wire: dict[str, Any]
    paths: set[str]
    files: tuple[TextFilePacket, ...]
    units: dict[str, EditUnit]


def _groups(files: Sequence[FilePacket], rules: Sequence[dict[str, Any]]) -> list[tuple[FilePacket, ...]]:
    groups: list[list[FilePacket]] = []
    couples = [set(rule["dependencies"]) | set(rule["scope"]) for rule in rules]
    for file in files:
        matches = [
            group
            for group in groups
            if any(
                related_stages(file.stages, other.stages) or any({file.fid, other.fid} <= scope for scope in couples)
                for other in group
            )
        ]
        if not matches:
            groups.append([file])
        else:
            members = [file]
            for group in matches:
                groups.remove(group)
                members.extend(group)
            groups.append(members)
    return [tuple(sorted(group, key=lambda file: file.path)) for group in groups]


def _siblings(evidence: Evidence) -> dict[str, Any]:
    facts = {fid: row.copy() for fid, row in evidence.siblings.items()}
    old = evidence.action.get("original")
    if not old or not old["parents"]:
        return facts
    for fid, row in facts.items():
        try:
            diff = evidence.lookup({"op": "diff", "old": old["parents"][0], "new": old["oid"], "files": [fid]}, {fid})
        except ProtocolError, LgitError:
            continue
        row["delta"] = _excerpt(diff["result"]["diff"])
    return facts


def _nearby_files(
    files: Sequence[TextFilePacket], evidence: Evidence, siblings: dict[str, Any], *, bound: set[str] | None = None
) -> dict[str, Any]:
    directories = {file.path.rpartition(b"/")[0] for file in files}
    stems = {file.path.rpartition(b"/")[-1].split(b".", 1)[0] for file in files}
    nearby = {}
    budget = _MAX_NEARBY_BYTES
    for fid, row in siblings.items():
        path = evidence.paths[fid]
        if (
            (bound is None or fid not in bound)
            and path.rpartition(b"/")[0] not in directories
            and not any(stem and stem in path for stem in stems)
        ):
            continue
        cost = len(canonical(row))
        if cost > budget:
            row = {key: value for key, value in row.items() if key not in {"delta", "original_delta_excerpt"}}
            cost = len(canonical(row))
        if cost <= budget:
            nearby[fid] = row
            budget -= cost
    return nearby


def _packet(
    stop: Stop,
    units: Sequence[EditUnit],
    aliases: dict[str, str],
    evidence: Evidence,
    siblings: dict[str, Any],
    rules: tuple[dict[str, Any], ...],
    intent: str,
    *,
    extra: dict[str, Any] | None,
    feedback: dict[str, str] | None,
) -> Packet:
    by_file: dict[str, list[tuple[str, EditUnit]]] = defaultdict(list)
    scoped = {}
    for unit in units:
        alias = aliases[unit.id]
        if alias in scoped:
            raise ProtocolError("worker region alias collision")
        scoped[alias] = unit
        by_file[unit.file.fid].append((alias, unit))
    files = tuple(group[0][1].file for group in by_file.values())
    bound = {fid for rule in rules for fid in rule["scope"]}
    siblings = _nearby_files(files, evidence, siblings, bound=bound)
    paths = set(by_file) | siblings.keys()
    constraints = [
        {
            "decision": rule["decision"],
            "required": rule["required"],
            "forbidden": rule["forbidden"],
            "watchers": rule["watchers"],
            "scope": {fid: display(evidence.paths[fid]) for fid in rule["scope"] if fid in evidence.paths},
        }
        for rule in rules
    ]
    body = {
        "schema": _SCHEMA,
        "operation": stop.phase,
        "replay": evidence.action,
        "pure_reorder": stop.plan.pure_reorder,
        **({"original_series_tip": stop.plan.source} if stop.plan.pure_reorder else {}),
        "authorized_context": intent,
        "files": [file.wire(by_file[file.fid]) for file in files],
        "context": {"clean_siblings": siblings, "additional_evidence": extra, "active_rulings": constraints},
        "allowed_read_files": sorted(paths),
        "allowed_commit_oids": sorted(evidence.commits),
        "limits": {"replacement_utf8_bytes": MAX_REPLACEMENT, "question_utf8_bytes": _MAX_QUESTION},
        **({"validation_feedback": feedback} if feedback else {}),
    }
    return Packet(body, paths, files, scoped)


type Proposals = dict[str, dict[str, Any] | None]


class WireError(ProtocolError):
    def __init__(self, code: str, feedback: str, *, size: int | None = None, hard: bool = False) -> None:
        super().__init__(feedback)
        self.code = code
        self.size = size
        self.hard = hard


def _wire_fields(raw: Any, field: str, *, required: set[str], optional: set[str]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise WireError("type", f"{field}: expected a JSON object")
    missing = required - raw.keys()
    excess = len(raw.keys() - required - optional)
    if missing or excess:
        allowed = ", ".join(sorted(required | optional))
        if missing:
            details = f"missing {', '.join(sorted(missing))}" + (f"; {excess} unexpected field(s)" if excess else "")
        else:
            details = f"{excess} unexpected field(s)"
        raise WireError("fields", f"{field}: {details}; allowed fields: {allowed}")
    return raw


def _wire_text(raw: Any, field: str, limit: int, *, empty: bool = False) -> str:
    if not isinstance(raw, str) or "\0" in raw or (not empty and not raw.strip()):
        description = "a" if empty else "a nonempty"
        raise WireError("type", f"{field}: expected {description} JSON string without NUL")
    try:
        size = len(raw.encode())
    except UnicodeEncodeError:
        raise WireError("utf8", f"{field}: use valid UTF-8 text") from None
    if size > limit:
        raise WireError("length", f"{field}: {size} UTF-8 bytes; maximum {limit}", size=size)
    return raw


def _wire_diagnostic(error: WireError, alias: str = "reply") -> None:
    profile.print_llm_progress(
        lambda: (
            f"rebase worker schema={_SCHEMA} type={error.code} region={alias}"
            + (f" bytes={error.size}" if error.size is not None else "")
        )
    )


@dataclass(frozen=True, slots=True)
class Question:
    paths: set[str]
    value: dict[str, Any]
    facts: dict[str, Any]


@dataclass(frozen=True, slots=True)
class WorkerAnswer:
    files: tuple[TextFilePacket, ...]
    resolutions: tuple[Resolution, ...] = ()
    questions: tuple[Question, ...] = ()
    blocked: str | None = None


def _replacement(unit: EditUnit, edit: dict[str, Any]) -> str:
    region = unit.region
    assert region is not None and unit.file.candidate is not None
    if edit["op"] == "take_side":
        fields(edit, {"region_id", "op", "side"})
        for side, text in zip(("base", "current", "incoming"), region.sides, strict=True):
            if edit["side"] == side and region.required and text is not None:
                return text
        raise ProtocolError("side is not authorized for this region")
    if edit["op"] == "order_insertions":
        fields(edit, {"region_id", "op", "order"})
        text = region.ordered_insertion(edit["order"])
        if text is None:
            raise ProtocolError("insertion order is not authorized for this region")
    elif edit["op"] == "parent_api":
        fields(edit, {"region_id", "op"})
        text = unit.parent_api
        if text is None:
            raise ProtocolError("parent API choice is not authorized for this region")
    elif edit["op"] == "replace_region":
        fields(edit, {"region_id", "op", "text"})
        text = edit["text"]
    else:
        raise ProtocolError("operation is not authorized for this region")
    text = string(text, MAX_REPLACEMENT, empty=True)
    if text and not text.endswith("\n"):
        if region.end < len(unit.file.candidate):
            raise ProtocolError("replacement must end with a newline before following lines")
        if all(side.endswith("\n") for side in region.sides if side):
            raise ProtocolError("replacement must keep the file's final newline")
    trusted: Counter[str] = Counter()
    for side_text in region.sides:
        if side_text is not None:
            trusted |= fence_counts(side_text)
    if fence_counts(text) - trusted:
        raise ProtocolError("replacement introduced an untrusted conflict marker")
    return text


def _edit(unit: EditUnit, raw: Any) -> dict[str, Any]:
    edit = fields(raw, {"region_id", "op"}, {"side", "text", "stage", "order"})
    if edit["region_id"] != unit.id:
        raise ProtocolError("edit is outside the exact region preimage")
    if unit.region is not None:
        if edit["op"] == "keep_region" and unit.decide_projection:
            return fields(edit, {"region_id", "op"})
        _replacement(unit, edit)
    elif (edit["op"] == "take_stage" and type(edit.get("stage")) is not int) or {
        key: value for key, value in edit.items() if key != "region_id"
    } not in unit.allowed:
        raise ProtocolError("whole-file side or delete operation not authorized by evidence or ruling")
    return edit


class RegionSyntaxError(ProtocolError):
    def __init__(self, region: str, start: int, end: int) -> None:
        super().__init__(f"invalid Rust syntax at output byte range [{start}, {end}); replace the entire listed slice")
        self.region = region


def _rust_region_error(
    root: Node,
    text: str,
    spans: list[tuple[str, int, int]],
    patches: Sequence[tuple[int, int, str]],
) -> RegionSyntaxError | None:
    def offset(char: int) -> int:
        return char + sum(len(replacement) - (end - start) for start, end, replacement in patches if end <= char)

    ranges = []
    cursor = written = 0
    for rid, start, end in spans:
        left, right = offset(start), offset(end)
        first = written + len(text[cursor:left].encode())
        last = first + len(text[left:right].encode())
        ranges.append((rid, first, last))
        cursor, written = right, last
    pending = [root]
    culprit: str | None = None
    first_error = root.end_byte
    last_error = 0
    while pending:
        node = pending.pop()
        if node.is_error or node.is_missing:
            a, b = node.start_byte, node.end_byte
            ids = [rid for rid, left, right in ranges if left <= a <= b <= right]
            if len(ids) != 1 or (culprit is not None and ids[0] != culprit):
                return None
            culprit = ids[0]
            first_error, last_error = min(first_error, a), max(last_error, b)
        else:
            pending.extend(child for child in node.children if child.has_error or child.is_missing)
    return RegionSyntaxError(culprit, first_error, last_error) if culprit is not None else None


def _apply_edits(file: TextFilePacket, units: Sequence[EditUnit], proposals: Proposals) -> Resolution:
    if units[0].region is None:
        assert isinstance(file, FilePacket)
        edit = proposals[units[0].id]
        assert edit is not None
        if edit["op"] == "delete":
            return Resolution(file.path, None, driver="worker")
        stage = file.stages[edit["stage"] - 1]
        assert stage is not None
        return Resolution(file.path, stage.mode, oid=stage.oid, driver="worker")

    assert file.candidate is not None
    rust = file.path.lower().endswith(b".rs")
    pieces: list[str] = []
    scopes: list[tuple[int, int]] = []
    changed_spans: list[tuple[str, int, int]] = []
    cursor = written = 0
    for unit in units:
        region = unit.region
        assert region is not None
        edit = proposals[unit.id]
        if edit is None or edit["op"] == "keep_region":
            if not file.migration:
                continue
            text = file.candidate[region.start : region.end]
        else:
            text = _replacement(unit, edit)
        if region.start < cursor:
            raise ProtocolError("region scopes overlap")
        start = written + region.start - cursor
        pieces.extend((file.candidate[cursor : region.start], text))
        cursor, written = region.end, start + len(text)
        if file.migration:
            scopes.append((start, written))
        if (
            rust
            and edit is not None
            and edit["op"] != "keep_region"
            and text != file.candidate[region.start : region.end]
        ):
            changed_spans.append((unit.id, start, written))
    pieces.append(file.candidate[cursor:])
    updated = "".join(pieces)
    if len(updated) > MAX_SCOPED_BLOB:
        raise ProtocolError("resolved text exceeds bounded file size")
    patches = file.migration.adaptations(updated) if file.migration else ()
    if patches:
        pieces, cursor = [], 0
        for start, end, text in patches:
            if start < cursor or not any(left <= start <= end <= right for left, right in scopes):
                raise MigrationCandidateError("witnessed migration adaptation falls outside the scoped edit regions")
            pieces.extend((updated[cursor:start], text))
            cursor = end
        pieces.append(updated[cursor:])
        updated = "".join(pieces)
    if updated == file.candidate:
        raise ProtocolError("text resolution did not change the candidate")
    data = updated.encode()
    if len(data) > MAX_SCOPED_BLOB:
        raise ProtocolError("resolved text exceeds bounded file size")
    trusted: Counter[str] = Counter()
    for side in file.sides:
        if side is not None:
            trusted |= fence_counts(side)
    if fence_counts(updated) - trusted:
        raise ProtocolError("resolution left or invented conflict markers not in trusted stages")
    from .rebase_verify import validate_scoped_syntax

    root = None
    if rust:
        from .syntax_tree import parse

        root = parse(data, "rust", allow_errors=True)
        assert root is not None
        issue = "invalid rust syntax" if root.has_error else None
    else:
        issue = validate_scoped_syntax(file.path, data)
    if issue and (
        not isinstance(file, FilePacket)
        or any(side is not None and validate_scoped_syntax(file.path, side.encode()) is None for side in file.sides)
    ):
        if root is not None and (error := _rust_region_error(root, updated, changed_spans, patches)):
            raise error
        raise ProtocolError(f"scoped syntax validation failed: {issue}")
    return Resolution(file.path, file.mode, data=data, driver="worker")


def _ask(packet: Packet, raw: Any) -> Question:
    ask = _wire_fields(raw, "ask", required={"family", "question"}, optional={"options", "lookup", "environment"})
    lookup = ask.get("lookup")
    environment = ask.get("environment", False)
    if type(environment) is not bool or (environment and "lookup" in ask):
        raise WireError("type", "ask.environment: expected a boolean, incompatible with ask.lookup")
    if "lookup" in ask and not isinstance(lookup, dict):
        raise WireError("type", "ask.lookup: expected one scoped lookup object")
    reason = "environment" if environment else "need_evidence" if lookup is not None else "semantic_ambiguity"
    family = _wire_text(ask["family"], "ask.family", _MAX_FAMILY)
    question = _wire_text(ask["question"], "ask.question", _MAX_QUESTION)
    minimum = 2 if reason == "semantic_ambiguity" else 0
    options = ask.get("options", [])
    if not isinstance(options, list) or not minimum <= len(options) <= _MAX_OPTIONS:
        raise WireError("choices", f"ask.options: expected {minimum}–{_MAX_OPTIONS} distinct short strings")
    alternatives = [_wire_text(option, f"ask.options[{i}]", _MAX_OPTION) for i, option in enumerate(options)]
    if len(set(alternatives)) != len(alternatives):
        raise WireError("choices", "ask.options: each option must be distinct")
    context = packet.wire["context"]
    facts = {file.fid: file.fact() for file in packet.files} | context["clean_siblings"]
    if extra := context["additional_evidence"]:
        facts[extra["id"]] = extra
    return Question(
        packet.paths,
        {
            "reason": reason,
            "proposed_family": family,
            "question": question,
            "alternatives": alternatives,
            "evidence_refs": list(facts),
            **({"required_lookup": lookup} if lookup is not None else {}),
        },
        facts,
    )


def _answer(packet: Packet, raw: Any) -> tuple[Proposals, dict[str, str], Question | None]:
    if raw is None:
        raise WireError("json", "reply: return one complete JSON object with no duplicate keys or trailing text")
    value = _wire_fields(raw, "reply", required=set(), optional={"edits", "ask"})
    if not value:
        raise WireError("fields", "reply: supply edits, ask, or both")
    edits = value.get("edits", {})
    if not isinstance(edits, dict):
        raise WireError("type", "edits: expected a JSON object keyed by the listed region aliases (not a list)")
    if any(alias not in packet.units for alias in edits):
        raise WireError("scope", "edits: outside the exact region preimage (unknown or stale region)", hard=True)
    result: Proposals = {}
    rejected: dict[str, str] = {}
    question = _ask(packet, value["ask"]) if "ask" in value else None
    for alias, action in edits.items():
        unit = packet.units[alias]
        try:
            if unit.region is None:
                raise WireError("scope", "edits: no action is authorized for this whole-file region", hard=True)
            if action == "keep" and unit.decide_projection:
                edit = {"region_id": unit.id, "op": "keep_region"}
            elif isinstance(action, str):
                if action in ("base", "current", "incoming"):
                    edit = {"region_id": unit.id, "op": "take_side", "side": action}
                elif action in INSERTION_ORDERS:
                    edit = {"region_id": unit.id, "op": "order_insertions", "order": action}
                elif action == "parent_api":
                    edit = {"region_id": unit.id, "op": action}
                else:
                    raise WireError("choice", 'action: use a listed choice or {"text":"…"}')
            else:
                replacement = _wire_fields(action, "action", required={"text"}, optional=set())
                edit = {
                    "region_id": unit.id,
                    "op": "replace_region",
                    "text": _wire_text(replacement["text"], "text", MAX_REPLACEMENT, empty=True),
                }
            result[unit.id] = _edit(unit, edit)
        except WireError as exc:
            if exc.hard:
                raise
            _wire_diagnostic(exc, alias)
            rejected[unit.id] = str(exc)
        except ProtocolError as exc:
            _wire_diagnostic(WireError("replacement", str(exc)), alias)
            rejected[unit.id] = str(exc)
    if question is None:
        for alias, unit in packet.units.items():
            if alias in edits:
                continue
            if unit.required:
                error = WireError("missing", "edits: missing required region action or scoped question")
                _wire_diagnostic(error, alias)
                rejected[unit.id] = str(error)
        if not rejected:
            result.update((unit.id, None) for alias, unit in packet.units.items() if alias not in edits)
    return result, rejected, question


class MigrationCandidateError(ProtocolError):
    """Assembled text violates a mechanically witnessed dependency."""


def _verify_migration(stop: Stop, file: TextFilePacket, resolution: Resolution) -> None:
    if file.migration is None or resolution.mode is None:
        return
    data = resolution.data
    if resolution.oid is not None:
        data = stop.blob(Stage(resolution.mode, resolution.oid))
    if issue := file.migration.violation(as_text(data)):
        raise MigrationCandidateError(f"candidate preserves unavailable upstream API: {issue}")


def _verify_reply_watchers(stop: Stop, resolution: Resolution, rules: Sequence[dict[str, Any]]) -> None:
    fid = path_id(resolution.path)
    order = {oid: i for i, oid in enumerate(stop.plan.order or stop.plan.commits)}
    for rule in rules:
        for watch in rule["watchers"]:
            if watch["file_id"] != fid or not watcher_active(watch, stop.original, order):
                continue
            data = resolution.data
            if resolution.oid is not None and watch["op"] not in ("present", "missing"):
                assert resolution.mode is not None
                data = stop.blob(Stage(resolution.mode, resolution.oid))
            if not watcher_ok(watch, resolution.mode is not None, data):
                raise ProtocolError(
                    f"candidate failed required ruling watcher {rule['id']} for {display(resolution.path)}"
                )


def _read_proposals(path: Path, key: str, units: dict[str, EditUnit], siblings: dict[str, Any]) -> Proposals:
    try:
        raw = json.loads(path.read_text())
        dependencies = raw["siblings"]
        if (
            raw["binding"] != key
            or not isinstance(dependencies, dict)
            or any(siblings.get(fid) != row for fid, row in dependencies.items())
        ):
            return {}
        parsed: Proposals = {}
        for rid, edit in raw["edits"].items():
            unit = units[rid]
            if edit is None and unit.required:
                return {}
            parsed[rid] = _edit(unit, edit) if edit is not None else None
        return parsed
    except OSError, AttributeError, KeyError, TypeError, ValueError:
        return {}


def _batches(units: Sequence[EditUnit]) -> list[list[EditUnit]]:
    batches: list[list[EditUnit]] = []
    batch: list[EditUnit] = []
    files: set[str] = set()
    file_costs: dict[str, int] = {}
    size = 0
    # Keep conflict scopes first; continuations can ask for any remaining clean adaptations only.
    for unit in sorted(units, key=lambda item: not item.required):
        fid = unit.file.fid
        if fid not in file_costs:
            file_costs[fid] = len(canonical(unit.file.wire(())))
        cost = len(canonical(unit.wire("r0000000000")))
        metadata = file_costs[fid]
        total = cost if fid in files else cost + metadata
        if batch and (len(batch) == _MAX_BATCH_REGIONS or size + total > _MAX_BATCH_REGION_BYTES):
            batches.append(batch)
            batch, size = [], 0
            files.clear()
            total = cost + metadata
        batch.append(unit)
        files.add(fid)
        size += total
    if batch:
        batches.append(batch)
    return batches


async def _request_regions(
    stop: Stop,
    batch: list[EditUnit],
    units: dict[str, EditUnit],
    aliases: dict[str, str],
    evidence: Evidence,
    siblings: dict[str, Any],
    rules: tuple[dict[str, Any], ...],
    guards: tuple[dict[str, Any], ...],
    config: CommitConfig,
    *,
    intent: str,
    require_current: Callable[[], None],
    accepted: Proposals,
    settle: Callable[[set[str]], dict[str, str]],
    deadline: float,
) -> tuple[Question | None, str | None]:
    extra = None
    feedback = None
    corrected = False
    current = batch
    live_aliases = aliases
    constraints = (*rules, *guards)
    while True:
        try:
            packet = _packet(
                stop, current, live_aliases, evidence, siblings, constraints, intent, extra=extra, feedback=feedback
            )
            payload = canonical(packet.wire)
            if len(payload) > _MAX_WORKER_INPUT:
                _wire_diagnostic(WireError("packet_length", "bounded worker packet budget exceeded", size=len(payload)))
                return None, "bounded worker packet budget exceeded"
            require_current()
            async with asyncio.timeout_at(deadline):
                response = await _model_response(config, "worker", payload)
            require_current()
            try:
                if response.stop_reason in ("length", "max_tokens"):
                    raise WireError(
                        "tokens",
                        "reply: output hit the token limit; use exact side choices or only the listed replacement lines",
                    )
                proposed, rejected, question = _answer(packet, response.output)
            except WireError as exc:
                _wire_diagnostic(exc)
                if exc.hard:
                    return None, str(exc)
                proposed, rejected, question = {}, {"reply": str(exc)}, None
        except TimeoutError:
            return None, "worker time budget exceeded"
        except ProtocolError as exc:
            return None, str(exc)
        accepted.update(proposed)
        failed = settle(set(proposed))
        for rid, reason in failed.items():
            _wire_diagnostic(WireError("candidate", reason), live_aliases.get(rid, aliases[rid]))
        rejected.update(failed)
        if rejected:
            feedback = {live_aliases.get(rid, aliases.get(rid, rid)): reason for rid, reason in rejected.items()}
            if corrected:
                return None, "; ".join(f"{alias}: {reason}" for alias, reason in feedback.items())
            corrected = True
            pending = {unit.id: unit for unit in current if unit.id not in accepted}
            pending.update((rid, units[rid]) for rid in rejected if rid in units)
            current = list(pending.values())
            if extra is not None:
                extra_binding = digest(extra)
                live_aliases = {unit.id: "r" + digest([aliases[unit.id], extra_binding])[:10] for unit in current}
                feedback = {
                    live_aliases[rid] if rid in live_aliases else rid: reason for rid, reason in rejected.items()
                }
            continue
        if question is None:
            return None, None
        value = question.value
        if value["reason"] == "semantic_ambiguity":
            return question, None
        if value["reason"] == "environment":
            return None, f"environment or manual work required: {value['question']!r}"
        if extra is not None:
            # The local worker used its one evidence read. Route a valid outstanding
            # question to the context holder; never expand the worker's path authority.
            if rules or stop.phase == "checkpoint":
                return None, f"missing context after one scoped lookup: {value['question']!r}"
            try:
                evidence.lookup(value["required_lookup"], packet.paths)
            except EvidenceLimit:
                pass
            except (ProtocolError, LgitError) as exc:
                return None, f"missing authorized context: {exc}; {value['question']!r}"
            return question, None
        try:
            extra = evidence.lookup(value["required_lookup"], packet.paths)
        except EvidenceLimit as exc:
            if not rules and stop.phase != "checkpoint":
                # Authorization has already succeeded. Preserve the ownership question,
                # not the oversized diff, and let the oracle use its pinned history facts.
                return question, None
            extra = {
                "id": "evidence-limit-" + digest(value["required_lookup"])[:20],
                "request": value["required_lookup"],
                "result": {"unavailable": str(exc)},
            }
        except (ProtocolError, LgitError) as exc:
            details = str(exc) if isinstance(exc, ProtocolError) else "Git evidence unavailable"
            return None, f"missing authorized context: {details}; {value['question']!r}"
        feedback = None
        current = [unit for unit in current if unit.id not in accepted]
        if not current:
            return question, None
        extra_binding = digest(extra)
        live_aliases = {unit.id: "r" + digest([aliases[unit.id], extra_binding])[:10] for unit in current}


def _reorder_question(group: tuple[TextFilePacket, ...], siblings: dict[str, Any]) -> Question | None:
    owners = sorted(
        {
            owner
            for file in group
            if isinstance(file, FilePacket) and file.migration and file.migration.risk
            for owner in file.migration.contract_key
        }
    )
    if not owners:
        return None
    facts = {file.fid: file.fact() for file in group} | siblings
    paths = set(facts)
    for file in group:
        if file.migration and file.migration.risk:
            # Only controller-derived crossings may offer a future exact entry;
            # a worker's free-form family name or suggested owner cannot do so.
            facts[f"api-crossing-{file.fid}"] = {"actions": list(file.migration.contract_key)}
    return Question(
        paths,
        {
            "reason": "semantic_ambiguity",
            "proposed_family": "crossed API ownership " + digest(owners)[:16],
            "question": (
                "What feature behavior must this action keep on its replay parent's API, including clean-applied uses?"
                " The proposed contract gives the named deferred writer its exact pinned endpoint, not this action."
                " Rule on both ownership and intermediate behavior now. Narrow the listed deferrals explicitly if needed."
            ),
            "alternatives": [
                "Adapt the feature to the current API and defer the migration",
                "A necessary prerequisite cannot be deferred without changing the feature's meaning",
            ],
            "evidence_refs": list(facts),
        },
        facts,
    )


async def _dispatch(
    stop: Stop,
    group: tuple[TextFilePacket, ...],
    evidence: Evidence,
    siblings: dict[str, Any],
    rules: Sequence[dict[str, Any]],
    config: CommitConfig,
    *,
    intent: str,
    require_current: Callable[[], None],
    watcher_rules: Sequence[dict[str, Any]] = (),
    deadline: float | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> WorkerAnswer:
    fids = {file.fid for file in group}
    active = tuple(rule for rule in rules if stop.phase == "checkpoint" or fids & set(rule["dependencies"]))
    siblings = _nearby_files(group, evidence, siblings)
    if not active and (question := _reorder_question(group, siblings)):
        return WorkerAnswer(group, questions=(question,))
    active_ids = {rule["id"] for rule in active}
    order = {oid: i for i, oid in enumerate(stop.plan.order or stop.plan.commits)}
    guards = tuple(
        rule
        for rule in watcher_rules
        if rule["id"] not in active_ids
        and any(watch["file_id"] in fids and watcher_active(watch, stop.original, order) for watch in rule["watchers"])
    )
    try:
        by_file = {file.fid: _units(file, active) for file in group}
    except ProtocolError as exc:
        return WorkerAnswer(group, blocked=str(exc))
    if any(not items for items in by_file.values()):
        return WorkerAnswer(group, blocked="no proven scoped edit region")
    units = {item.id: item for items in by_file.values() for item in items}
    key = digest(
        [
            _SCHEMA,
            _action_binding(stop, evidence),
            [file.binding for file in group],
            active,
            guards,
            intent,
            config.effective_rebase_worker_model,
            config.prompts_dir,
        ]
    )
    directory = stop.state_dir / "worker-regions"
    storage = directory / f"{key}.json"
    accepted = _read_proposals(storage, key, units, siblings)
    alias_scope = digest([key, siblings])
    aliases = {rid: "r" + digest([alias_scope, rid])[:10] for rid in units}
    prior = accepted.copy()
    if deadline is None:
        deadline = asyncio.get_running_loop().time() + 105
    questions: list[Question] = []
    failures: list[str] = []
    results: dict[str, Resolution] = {}

    def validated(file: TextFilePacket, file_units: list[EditUnit]) -> Resolution:
        edit = _apply_edits(file, file_units, accepted)
        _verify_migration(stop, file, edit)
        _verify_reply_watchers(stop, edit, (*active, *guards))
        return edit

    def settle(touched: set[str], *, current_reply: bool = True) -> dict[str, str]:
        rejected = {}
        for file in group:
            file_units = by_file[file.fid]
            if file.fid in results or not all(unit.id in accepted for unit in file_units):
                continue
            try:
                edit = validated(file, file_units)
            except ProtocolError as exc:
                if isinstance(exc, RegionSyntaxError) and any(unit.id in touched for unit in file_units):
                    rid = exc.region
                    original = accepted[rid]
                    if units[rid].parent_api is not None and original != {"region_id": rid, "op": "parent_api"}:
                        accepted[rid] = {"region_id": rid, "op": "parent_api"}
                        try:
                            edit = validated(file, file_units)
                        except ProtocolError:
                            pass
                        else:
                            results[file.fid] = edit
                            continue
                    rejected[rid] = str(exc)
                    del accepted[rid]
                    continue
                if isinstance(exc, MigrationCandidateError):
                    affected = [unit for unit in file_units if unit.id in touched and unit.region is not None]
                    if affected:
                        for unit in affected:
                            rejected[unit.id] = str(exc)
                            del accepted[unit.id]
                        continue
                changed = [
                    unit
                    for unit in file_units
                    if (proposal := accepted[unit.id]) is not None and proposal["op"] != "keep_region"
                ]
                if len(changed) == 1 and changed[0].id in touched and changed[0].region is not None:
                    # A syntax/watcher failure can be fed back only if there is one possible culprit.
                    rid = changed[0].id
                    rejected[rid] = str(exc)[:500]
                    del accepted[rid]
                else:
                    if current_reply:
                        failures.append(str(exc))
                    for unit in file_units:
                        del accepted[unit.id]
            else:
                results[file.fid] = edit
        return rejected

    settle(set(), current_reply=False)  # Persisted edits still pass complete-file validation.
    exact = {
        unit.id: {"region_id": unit.id, **unit.allowed[0]}
        for unit in units.values()
        if unit.region is None and unit.allowed and unit.id not in accepted
    }
    accepted.update(exact)
    settle(set(exact))

    def pending(scope: Sequence[EditUnit]) -> list[list[EditUnit]]:
        return _batches([unit for unit in scope if unit.id not in accepted and unit.id not in exact])

    if active and len(group) > 1:
        jobs = [pending(file_units) for file_units in by_file.values()]
    else:
        jobs = [pending(tuple(units.values()))]
    jobs = [batches for batches in jobs if batches]
    if sum(map(len, jobs)) > _MAX_BATCHES:
        return WorkerAnswer(group, blocked="bounded worker region count exceeded")
    if semaphore is None:
        semaphore = asyncio.Semaphore(max(1, config.rebase_parallelism))
    gate = semaphore
    dispatch_deadline = deadline

    async def run_file(batches: list[list[EditUnit]]) -> list[tuple[Question | None, str | None]]:
        replies: list[tuple[Question | None, str | None]] = []
        async with gate:
            for batch in batches:
                if asyncio.get_running_loop().time() >= dispatch_deadline:
                    replies.append((None, "worker time budget exceeded"))
                    break
                replies.append(
                    await _request_regions(
                        stop,
                        batch,
                        units,
                        aliases,
                        evidence,
                        siblings,
                        active,
                        guards,
                        config,
                        intent=intent,
                        require_current=require_current,
                        accepted=accepted,
                        settle=settle,
                        deadline=dispatch_deadline,
                    )
                )
        return replies

    for replies in await asyncio.gather(*(run_file(batches) for batches in jobs), return_exceptions=True):
        if isinstance(replies, BaseException):
            raise replies
        for question, failure in replies:
            if question:
                questions.append(question)
            if failure:
                failures.append(failure)
    # A complete connected component is the only unit of application. Incomplete proposals
    # can survive within this exact scope, but never acquire edit authority in a later ruling.
    require_current()
    if accepted != prior:
        directory.mkdir(exist_ok=True)
        write_json(storage, {"binding": key, "siblings": siblings, "edits": accepted})
    if len(results) != len(group) and not (failures or questions):
        failures.append("incomplete conflict region set")
    return WorkerAnswer(
        group,
        tuple(results.values()) if not (failures or questions) else (),
        tuple(questions),
        "; ".join(dict.fromkeys(failures)) if failures else None,
    )


async def _dispatch_all(
    stop: Stop,
    groups: Sequence[tuple[FilePacket, ...]],
    evidence: Evidence,
    siblings: dict[str, Any],
    rules: Sequence[dict[str, Any]],
    config: CommitConfig,
    *,
    intent: str,
    parallelism: int,
    require_current: Callable[[], None],
    watcher_rules: Sequence[dict[str, Any]],
) -> list[WorkerAnswer]:
    semaphore = asyncio.Semaphore(parallelism)
    worker = replace(config, max_retries=1)
    deadline = asyncio.get_running_loop().time() + 105

    async def one(group: tuple[FilePacket, ...]) -> WorkerAnswer:
        return await _dispatch(
            stop,
            group,
            evidence,
            siblings,
            rules,
            worker,
            intent=intent,
            require_current=require_current,
            watcher_rules=watcher_rules,
            deadline=deadline,
            semaphore=semaphore,
        )

    answers = []
    for result in await asyncio.gather(*(one(group) for group in groups), return_exceptions=True):
        if isinstance(result, BaseException):
            raise result
        answers.append(result)
    return answers


def _action_binding(stop: Stop, evidence: Evidence) -> str:
    # The stop fingerprint also includes every conflict, so it changes when an
    # independent path is staged. Bind durable proposals to the pinned action instead.
    return digest([stop.plan.source, stop.plan.cut, stop.plan.target, stop.plan.order, evidence.action])


def _family_key(stop: Stop, name: str, origin: Any) -> str:
    return "family-" + digest([stop.plan.source, stop.plan.cut, stop.plan.target, name, origin])[:24]


def _families(stop: Stop, answers: Sequence[WorkerAnswer], bindings: dict[str, str]) -> list[Family]:
    grouped: dict[str, list[tuple[WorkerAnswer, Question]]] = defaultdict(list)
    for answer in answers:
        for question in answer.questions:
            name = " ".join(question.value["proposed_family"].casefold().split())
            grouped[name].append((answer, question))
    families = []
    for name, group in sorted(grouped.items()):
        members = tuple(sorted({file.fid for answer, _ in group for file in answer.files}))
        scope = tuple(sorted(set(members) | {fid for _, question in group for fid in question.paths}))
        questions = []
        facts = {}
        for answer, question in group:
            facts.update(question.facts)
            for file in answer.files:
                if file.fid not in facts:
                    facts[file.fid] = file.fact()
            questions.append(
                {
                    key: value
                    for key, value in question.value.items()
                    if key in {"question", "alternatives", "evidence_refs", "affected_facts", "required_lookup"}
                }
            )
        key = _family_key(stop, name, stop.original or stop.phase)
        families.append(
            Family(key, name, members, scope, tuple(questions), facts, {fid: bindings[fid] for fid in members})
        )
    return families


async def _cluster(config: CommitConfig, families: list[Family], size: int) -> list[Family]:
    if not config.rebase_judge_min_files or size < max(6, config.rebase_judge_min_files) or len(families) < 2:
        return families
    from .judgment import Choice, ChoiceAnswer, Judge, JudgmentRequest

    judge = Judge.from_config(config)
    if judge is None:
        return families
    state = [{"key": family.key, "contract": family.name, "members": family.members} for family in families]
    request = JudgmentRequest(
        state,
        {
            family.key: Choice(
                f"Which other contract plausibly overlaps {family.name} in this stop?",
                {
                    "independent": "No evidenced overlap",
                    **{other.key: other.name for other in families if other != family},
                },
            )
            for family in families
        },
    )
    try:
        (results,) = await judge.judge_all("rebase-cluster", [request])
    except ValueError, TypeError:
        return families
    if not results:
        return families
    # Reciprocal high-probability labels are advisory, never authority to merge scopes.
    hints = {}
    for key, answer in results.items():
        if (
            isinstance(answer, ChoiceAnswer)
            and answer.choice in results
            and answer.probabilities.get(answer.choice, 0) >= 0.8
        ):
            reciprocal = results[answer.choice]
            if (
                isinstance(reciprocal, ChoiceAnswer)
                and reciprocal.choice == key
                and reciprocal.probabilities.get(key, 0) >= 0.8
            ):
                hints[key] = answer.choice
    return [replace(family, hint=hints.get(family.key)) for family in families]


def _blocked(answers: Sequence[WorkerAnswer]) -> str | None:
    failures = [
        f"{', '.join(display(file.path) for file in answer.files)}: {answer.blocked}"
        for answer in answers
        if answer.blocked
    ]
    return "Rebase worker stopped: " + "; ".join(failures) if failures else None


def _require_current(stop: Stop, files: Sequence[FilePacket], evidence: Evidence) -> None:
    # Reload the exact selected stage records and check the private preimage after API awaits.
    paths = {file.path for file in files}
    raw = read_git(stop.work, ["ls-files", "-u", "-z", "--", *(os.fsdecode(path) for path in sorted(paths))])
    actual = {}
    for row in raw.split(b"\0"):
        meta, _, path = row.partition(b"\t")
        if path not in paths:
            continue
        mode, oid, number = meta.decode("ascii").split()
        actual[(path, int(number))] = Stage(mode, oid)
    expected = {(file.path, number): stage for file in files for number, stage in enumerate(file.stages, 1) if stage}
    if (
        actual != expected
        or read_git(stop.work, ["rev-parse", "--verify", "HEAD"]).strip().decode("ascii") != stop.head
        or not evidence.siblings_unchanged()
        or any(_candidate_bytes(stop.work, file.path) != file.work_bytes for file in files)
    ):
        raise ProtocolError("private conflict preimage changed while the model was running")


async def resolve_workers(
    stop: Stop,
    conflicts: Sequence[Conflict],
    config: CommitConfig,
    *,
    intent: str,
    require_current: Callable[[], None] | None = None,
    reorder_evidence: Mapping[bytes, ReorderEvidence] | None = None,
) -> tuple[list[Resolution], str | None]:
    """Return complete, independent groups even if another group remains pending."""
    if not conflicts:
        return [], None
    if len(conflicts) > MAX_FILES or len(intent.encode()) > MAX_INTENT:
        return [], "Rebase worker scope or context exceeds the supported budget"
    ordered = sorted(conflicts, key=lambda item: item.path)
    if len({c.path for c in ordered}) != len(ordered) or any(not safe_path(c.path) for c in ordered):
        return [], "Rebase worker received duplicate or unsafe conflict paths"
    try:
        stages = [s for c in ordered for s in _stages(c) if s and s.mode in REGULAR]
        sizes = object_sizes(stop.work, list(dict.fromkeys(stage.oid for stage in stages)))
        stop.prefetch(stage for stage in stages if sizes.get(stage.oid, MAX_SCOPED_BLOB + 1) <= MAX_SCOPED_BLOB)
        evidence = Evidence.gather(stop, [conflict.path for conflict in ordered])
        files = []
        rejected: dict[bytes, str] = {}
        for conflict in ordered:
            try:
                for stage in (stage for stage in _stages(conflict) if stage):
                    if stage.mode not in REGULAR:
                        raise ProtocolError("requires a manual file-kind resolution")
                    if sizes.get(stage.oid, MAX_SCOPED_BLOB + 1) > MAX_SCOPED_BLOB:
                        raise ProtocolError("conflict blob is missing or exceeds bounded text evidence")
                migration = reorder_evidence.get(conflict.path) if stop.plan.pure_reorder and reorder_evidence else None
                files.append(_file_packet(stop, conflict, evidence, migration))
            except ProtocolError as exc:
                rejected[conflict.path] = str(exc)

        reasons = [f"{display(path)}: {reason}" for path, reason in rejected.items()]
        blocked = [c for c in ordered if c.path in rejected]
        # A rename-connected surviving path is not independent of a declined input.
        while blocked:
            coupled = [file for file in files if any(related_stages(file.stages, _stages(c)) for c in blocked)]
            if not coupled:
                break
            paths = {file.path for file in coupled}
            blocked = [c for c in ordered if c.path in paths]
            files = [file for file in files if file.path not in paths]
            reasons.extend(
                f"{display(path)}: shares a rename dependency with a declined input" for path in sorted(paths)
            )

        if not files:
            return [], "Rebase worker stopped: " + "; ".join(reasons)

        def current() -> None:
            if require_current is not None:
                require_current()
            _require_current(stop, files, evidence)

        current()
        anchor = _action_binding(stop, evidence)
        identity = "workers-" + anchor
        context = digest(intent)

        def scoped_binding(file: FilePacket, context_hash: str) -> str:
            return digest([anchor, file.binding, context_hash])

        bindings = {file.fid: scoped_binding(file, context) for file in files}
        by_id = {file.fid: file for file in files}
        needs_adaptation = {file.fid for file in files if _requires_reorder_adaptation(file)}

        def validate_choices(raw: Any, family: Family) -> list[dict[str, Any]]:
            choices = _native_choices([] if raw == {} else raw, family, stop)
            if any(choice["file_id"] in needs_adaptation for choice in choices):
                raise ProtocolError(
                    "choices: omit whole-file side choices for crossed API paths with scoped adaptations"
                )
            return choices

        choice_validator = validate_choices if needs_adaptation else None
        ledger = Ledger(stop.state_dir)
        siblings = _siblings(evidence)

        def matching_family(family: dict[str, Any], context_hash: str) -> bool:
            scope = set(family["scope"])
            members = set(family["members"])
            return (
                scope <= evidence.paths.keys()
                and all(
                    fid in by_id and scoped_binding(by_id[fid], context_hash) == binding
                    for fid, binding in family["dependencies"].items()
                )
                and all(
                    fid in siblings and all(siblings[fid].get(key) == value for key, value in fact.items())
                    for fid, fact in family["facts"].items()
                    if fid in scope - members
                )
            )

        entries = [entry for entry in ledger.entries if entry["identity"] == identity]
        prior = next(
            (
                entry
                for entry in reversed(entries)
                if all(matching_family(family, entry["context"]) for family in entry["families"])
            ),
            None,
        )
        prior_families = (
            [Family.restore(family) for family in prior["families"]] if prior and prior["questions"] else []
        )
        allowed_rules = {
            rule["id"]
            for entry in entries
            if entry["context"] == context
            for rule in entry["rules"]
            for family in entry["families"]
            if family["key"] == rule["key"] and matching_family(family, context)
        }
        active = [rule for rule in ledger.rules() if rule["id"] in allowed_rules]
        # Superseded edit choices confer no authority; unexpired watchers still apply.
        watches = ledger.watcher_rules()
        parallelism = min(MAX_FILES, max(1, config.rebase_parallelism))
        config.resolve_secrets()
        async with api.oneshot_pool(config, parallelism=parallelism):
            profile.print_llm_progress(
                lambda: f"rebase workers stop={stop.fingerprint()[:12]} files={len(files)} concurrency={parallelism}"
            )
            hold: set[str] = set()
            reason: str | None
            if prior_families:
                assert prior is not None
                if prior["context"] == context:
                    reason = saved_question(prior)
                else:
                    # Revisit saved contract choices with the new human context, not a rediscovery round.
                    families = [
                        replace(family, dependencies={fid: bindings[fid] for fid in family.members})
                        for family in prior_families
                    ]
                    accepted, reason = await adjudicate(
                        stop,
                        evidence,
                        ledger,
                        identity,
                        families,
                        config,
                        intent=intent,
                        previous=prior,
                        validate_choices=choice_validator,
                        require_current=current,
                    )
                    active.extend(accepted)
                if reason:
                    reasons.append(reason)
                    hold = {fid for family in prior_families for fid in family.scope}

            async def dispatch(groups: Sequence[tuple[FilePacket, ...]]) -> list[WorkerAnswer]:
                return await _dispatch_all(
                    stop,
                    groups,
                    evidence,
                    siblings,
                    active,
                    config,
                    intent=intent,
                    parallelism=parallelism,
                    require_current=current,
                    watcher_rules=watches,
                )

            answers = await dispatch(
                [group for group in _groups(files, active) if hold.isdisjoint(file.fid for file in group)]
            )
            families = _families(stop, answers, bindings)
            if families:
                families = await _cluster(config, families, len(files))
                accepted, reason = await adjudicate(
                    stop,
                    evidence,
                    ledger,
                    identity,
                    families,
                    config,
                    intent=intent,
                    validate_choices=choice_validator,
                    require_current=current,
                )
                if reason:
                    reasons.append(reason)
                else:
                    active = [rule for rule in active if rule["key"] not in {new["key"] for new in accepted}] + accepted
                    escalated = {fid for family in families for fid in family.members}
                    connected = [
                        group
                        for group in _groups(files, active)
                        if escalated.intersection(file.fid for file in group)
                        and hold.isdisjoint(file.fid for file in group)
                    ]
                    affected = {file.fid for group in connected for file in group}
                    follow = await dispatch(connected)
                    answers = [
                        answer
                        for answer in answers
                        if not answer.questions and affected.isdisjoint(file.fid for file in answer.files)
                    ] + follow
                    if unresolved := _families(stop, follow, bindings):
                        entry = {
                            "identity": identity,
                            "context": context,
                            "original": stop.original,
                            "families": [family.saved() for family in unresolved],
                            "rules": [],
                            "questions": [
                                {"key": family.key, "question": family.questions[0]["question"]}
                                for family in unresolved
                            ],
                        }
                        current()
                        ledger.append(entry)
                        reasons.append(saved_question(entry))
            if reason := _blocked(answers):
                reasons.append(reason)
        current()
        return sorted(
            (resolution for answer in answers for resolution in answer.resolutions), key=lambda item: item.path
        ), "; ".join(reasons) if reasons else None
    except ProtocolError as exc:
        return [], f"Rebase worker stopped: {exc}"


async def resolve_records(
    stop: Stop,
    collisions: Sequence[RecordCollision],
    config: CommitConfig,
    *,
    intent: str,
    require_current: Callable[[], None] | None = None,
) -> tuple[dict[str, str], str | None]:
    """Bind normalized collision choices to producer-owned IDs without exposing encoded blobs."""
    if not collisions:
        return {}, None
    if len(collisions) > 128 or len(intent.encode()) > MAX_INTENT:
        return {}, "Normalized record collisions exceed the semantic request budget"
    keys = {item.key for item in collisions}
    paths = sorted({item.path for item in collisions})
    if len(keys) != len(collisions) or len(paths) > MAX_FILES or any(not safe_path(path) for path in paths):
        return {}, "Duplicate normalized keys or invalid collision scope"
    record_facts = {
        item.key: {
            "pointer": item.pointer,
            **{
                label: {"present": value.present, **({"value": value.value} if value.present else {})}
                for label, value in (("base", item.base), ("current", item.current), ("incoming", item.incoming))
            },
        }
        for item in collisions
    }
    try:
        identity = "records-" + digest([stop.fingerprint(), record_facts])
        ledger = Ledger(stop.state_dir)
        latest = ledger.latest(identity)
        if require_current is not None:
            require_current()
        if latest and latest["context"] == digest(intent):
            if latest["questions"]:
                return {}, saved_question(latest)
            return {key: side for rule in latest["rules"] for key, side in rule["record_choices"].items()}, None
        evidence = Evidence.gather(stop, paths)
        bindings: dict[str, list[RecordCollision]] = defaultdict(list)
        for item in sorted(collisions, key=lambda c: c.key):
            bindings[_family_key(stop, "normalized records", [path_id(item.path), item.pointer[:1]])].append(item)
        families = []
        for key, group in sorted(bindings.items()):
            fid = path_id(group[0].path)
            facts = {item.key: record_facts[item.key] for item in group}
            # Don't allow the oracle to ask for the opaque encoded catalog; it reasons only over these records.
            evidence.opaque.add(fid)
            question = f"Which evidenced normalized values preserve the intended record/provider contract at {group[0].pointer[:1]!r}?"
            families.append(
                Family(
                    key,
                    "normalized records",
                    (fid,),
                    (fid,),
                    ({"question": question},),
                    facts,
                    {fid: digest([facts, intent])},
                    tuple(facts),
                )
            )
        config.resolve_secrets()
        async with api.oneshot_pool(config, parallelism=1):
            accepted, reason = await adjudicate(
                stop,
                evidence,
                ledger,
                identity,
                families,
                config,
                intent=intent,
                previous=latest if latest and latest["questions"] else None,
                require_current=require_current,
            )
        if require_current is not None:
            require_current()
        if reason:
            return {}, reason
        return {key: side for rule in accepted for key, side in rule["record_choices"].items()}, None
    except ProtocolError as exc:
        return {}, f"Rebase oracle stopped: {exc}"


__all__ = ["resolve_records", "resolve_workers"]
