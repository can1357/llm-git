"""Replay a pinned Git graph privately; publish only a verified checkout generation."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

from . import git, profile
from .config import CommitConfig
from .conflict_solver import deterministic_resolutions, producer_resolutions, worker_resolutions
from .errors import LgitError
from .rebase_conflicts import apply_resolutions, rename_cohorts, unmerged
from .rebase_journal import ConflictReceipt, Transaction, select, transaction_lock, transactions
from .rebase_plan import NativeAction, NativeController, plan_rebase, possible_overlaps
from .rebase_producers import is_produced
from .rebase_types import Plan, RebasePaused, Resolution, Stop, write_json
from .rebase_verify import CheckpointVerifier, apply_checkpoint_review, verify_final
from .rebase_workspace import (
    WorkspaceBlocked,
    check_workspace_replay,
    create_workspace,
    describe_publication,
    guard_git_environment,
    overlay,
    preflight,
    preflight_plan,
    publish_workspace,
    remove_workspace,
    source_unchanged,
    workspace_dirty_summary,
    workspace_path,
)
from .rebase_workspace_git import one


def _plan_summary(plan: Plan, dirty: str) -> None:
    mode = "preserve merges" if plan.preserve_merges else "linear"
    print(f"{plan.action}: {plan.source} onto {plan.target} (cut {plan.cut})")
    print(f"{len(plan.commits)} local commits; {len(plan.merges)} merges; {mode}; {dirty}")
    if plan.order:
        print("order: " + " ".join(plan.order))
    if plan.merges and not plan.preserve_merges:
        print("flatten: " + " ".join(plan.merges))
    for tracking in plan.tracking:
        print(tracking)


def _pending(tx: Transaction, work: Path | None, status: str, reason: str) -> int:
    tx.reason = reason
    tx.save()
    print(f"{status} [{tx.directory.name}, {tx.phase}]: {reason}")
    if work is not None:
        print(f"private checkout: {work}")
        if (tx.directory / "stop.json").exists():
            for conflict in unmerged(work):
                print(f"  unmerged: {os.fsdecode(conflict.path)!r}")
    if tx.verified:
        print(f"verified commit: {tx.verified}")
    if tx.phase == "preparing":
        print(f"lgit rebase --abort {tx.directory.name}")
    else:
        print(f"lgit rebase --continue {tx.directory.name}   |   lgit rebase --abort {tx.directory.name}")
    return 2


def _discard(tx: Transaction) -> bool:
    """Remove the transaction; return whether its result had already been published."""
    published = remove_workspace(tx.root, tx.directory)
    shutil.rmtree(tx.directory)
    return published


def _counts(tx: Transaction) -> str:
    counts: Counter[str] = Counter()
    for base in (tx.directory, tx.directory / "object-replay"):
        for path in (base / "resolutions").glob("*.json"):
            counts.update(row["driver"] for row in json.loads(path.read_bytes()).values())
    return ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "no conflicts"


def _accept(stop: Stop, receipt: ConflictReceipt, edits: Sequence[Resolution], *, produced: bool = False) -> None:
    if {c.path for c in stop.conflicts}.isdisjoint(e.path for e in edits):
        raise LgitError("resolver did not resolve any of the pending paths")
    check_workspace_replay(stop.work, stop.state_dir, current=True)
    if produced:
        receipt.bind_siblings(stop, edits)
    apply_resolutions(stop, edits, produced=produced)
    receipt.note(stop, edits)


async def _resolve(tx: Transaction, work: Path, phase: str, original: str | None, config: CommitConfig) -> str | None:
    """Finish a single native stop, keeping source decisions ahead of all derived outputs."""
    conflicts = unmerged(work)
    if not conflicts and not (tx.directory / "stop.json").exists():
        return None
    receipt = None
    initial = True
    while True:
        stop = Stop(work, tx.directory, tx.plan, phase, original, conflicts)
        if receipt is None:
            receipt = ConflictReceipt.open(stop)
        if not conflicts:
            receipt.finish(stop)
            return None
        generated = {c.path for c in conflicts if is_produced(config, c.path, phase)}
        blocked = {
            path for cohort in rename_cohorts(conflicts) if cohort & generated and cohort - generated for path in cohort
        }
        sources = [c for c in conflicts if c.path not in generated and c.path not in blocked]
        if sources:
            edits = deterministic_resolutions(stop, sources) if initial else []
            initial = False
            if edits:
                _accept(stop, receipt, edits)
            else:
                edits, reason = await worker_resolutions(stop, sources, config, intent=tx.intent)
                if edits:
                    _accept(stop, receipt, edits)
                if reason:
                    return reason
                if {e.path for e in edits} != {c.path for c in sources}:
                    return "worker did not cover its complete conflict set"
        else:
            outputs = [c for c in conflicts if c.path not in blocked]
            if not outputs:
                return "generated/source rename is coupled; resolve its related paths together"
            edits, reason = await producer_resolutions(stop, outputs, config, intent=tx.intent)
            if edits:
                _accept(stop, receipt, edits, produced=True)
            if reason:
                return reason
            if not edits:
                return "producer did not resolve the remaining conflicts"
        conflicts = unmerged(work)


def _can_replay_objects(tx: Transaction, config: CommitConfig) -> bool:
    plan = tx.plan
    # Short, reordered and externally checked histories already have a native
    # worktree path. Don't speculate if doing so would rerun a command or signer.
    return (
        plan.action == "replay"
        and len(plan.commits) >= 3
        and not (plan.merges or plan.order or plan.pure_reorder or config.gpg_sign)
        and not any(check.repo.resolve() == tx.root for check in config.rebase_checks)
        and not any("replay" in d.phases for d in (*config.rebase_drivers.generators, *config.rebase_drivers.codecs))
    )


def _object_series(
    tx: Transaction, config: CommitConfig, work: Path, policy: Callable[[str], None], guard: Callable[[], None]
) -> str | None:
    """Adopt a complete sequence of independently verified picks, or leave the native runner a fresh start."""
    from .rebase_objects import ObjectPick, ObjectReplay

    plan = tx.plan
    accepted = tx.directory / "object-replay"
    if os.path.lexists(accepted):
        raise LgitError("the private object replay already has an acceptance record")
    with (
        profile.section("rebase.objects"),
        tempfile.TemporaryDirectory(prefix="object-attempt-", dir=tx.directory) as tmp,
    ):
        proof = Path(tmp) / "proof"
        proof.mkdir(mode=0o700)
        guard()
        engine = ObjectReplay.open(work, Path(tmp), plan)
        if engine is None:
            profile.trace_event("object_replay_declined", step="eligibility")
            return None

        def commit_tree(pick: ObjectPick, tree: str) -> str:
            guard()
            return engine.commit(pick, tree)

        verifier = CheckpointVerifier(work, proof, plan, config, root=tx.root)
        parent = plan.target
        candidates = []
        for original in plan.commits:
            with profile.section("rebase.objects.pick"):
                guard()
                pick = engine.pick(original, parent)
            if pick is None:
                profile.trace_event("object_replay_declined", step="pick", original=original)
                return None
            with profile.section("rebase.objects.checkpoint"):
                try:
                    candidate = verifier.verify_object(pick, commit=partial(commit_tree, pick), policy=policy)
                except WorkspaceBlocked:
                    # Let the native runner surface policy restrictions at the causal checkpoint.
                    candidate = None
            if candidate is None:
                profile.trace_event("object_replay_declined", step="checkpoint", original=original)
                return None
            candidates.append(candidate)
            parent = candidate
        write_json(
            proof / "series.json",
            {
                "version": 1,
                "source": plan.source,
                "cut": plan.cut,
                "target": plan.target,
                "order": list(plan.commits),
                "candidates": candidates,
                "tip": parent,
            },
        )
        # No speculative receipt is visible on fallback. The transaction remains
        # in preparing until the guarded checkout of this exact tip has finished.
        proof.rename(accepted)
        profile.trace_event("object_replay_accepted", commits=len(candidates), tip=parent)
        return parent


async def _replay(tx: Transaction, work: Path, config: CommitConfig, *, start: bool) -> str | None:
    native = NativeController(work, tx.directory, tx.plan)
    verifier = CheckpointVerifier(work, tx.directory, tx.plan, config, root=tx.root)

    def policy(action: NativeAction) -> None:
        check_workspace_replay(work, tx.directory, current=True, candidate_tree=action.tree)

    check_workspace_replay(work, tx.directory)
    with profile.section("rebase.native"):
        event = native.advance(start=True) if start else native.inspect()
        if event.kind == "not_started":
            event = native.advance(start=True)
    while True:
        stop_file = tx.directory / "stop.json"
        if stop_file.exists() and event.kind not in ("conflict", "blocked"):
            # A finished receipt stays until Git commits its attested index, which may
            # happen just before an interruption. Nothing else may move the sequencer.
            if (
                event.kind != "checkpoint"
                or json.loads(stop_file.read_bytes())["original"] != event.original
                or not (tx.directory / "resolutions" / f"{event.original}.json").exists()
            ):
                return "the private sequencer moved away from its pending conflict; cannot adopt unknown resolutions"
            stop_file.unlink()
        if event.kind == "done":
            return None
        receipt = None
        if event.kind == "checkpoint" and event.original is not None:
            original = event.original

            current_action = partial(native.action, event)

            with profile.section("rebase.checkpoint"):
                disputed: set[bytes] = set()
                receipt, reason = verifier.verify(
                    original, current_action, semantic_paths=disputed, before_verify=policy
                )
                if reason and disputed:
                    from .rebase_checkpoint_model import review_checkpoint

                    candidate = one(work, "rev-parse", "HEAD")
                    edits, reason = await review_checkpoint(
                        work, tx.directory, tx.plan, original, sorted(disputed), reason, config, intent=tx.intent
                    )
                    if not reason:
                        check_workspace_replay(work, tx.directory)
                        apply_checkpoint_review(work, tx.directory, original, candidate, disputed, edits)
                        receipt, reason = verifier.verify(original, current_action, before_verify=policy)
                if not reason and receipt is None:
                    raise LgitError(f"No verified checkpoint for {original}")
        elif event.kind == "conflict":
            reason = await _resolve(tx, work, "replay", event.original, config)
        else:
            return event.detail or f"unexpected native replay state: {event.kind}"
        if reason:
            return reason
        with profile.section("rebase.native"):
            check_workspace_replay(work, tx.directory)
            event = native.advance(start=False, verified=receipt)


async def _drive(tx: Transaction, config: CommitConfig, *, fresh: bool) -> int:
    work = None
    try:
        if tx.phase == "published":
            _discard(tx)
            return 0
        if tx.phase == "preparing":
            if not fresh:
                return _pending(
                    tx, None, "blocked", "checkout creation was interrupted; abort this transaction and restart"
                )
            object_tip: str | None = None

            def initial_checkout(private: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> str | None:
                nonlocal object_tip
                object_tip = _object_series(tx, config, private, policy, guard)
                return object_tip

            with profile.section("rebase.prepare"):
                work = create_workspace(
                    tx.root,
                    tx.directory,
                    tx.plan,
                    gpg_sign=config.gpg_sign,
                    initial_checkout=initial_checkout if _can_replay_objects(tx, config) else None,
                )
            _plan_summary(tx.plan, workspace_dirty_summary(tx.directory))
            tx.enter("verify" if object_tip is not None else "replay")
        else:
            work = workspace_path(tx.directory)
        if not fresh and tx.phase != "publishing" and not source_unchanged(tx.root, tx.directory):
            return _pending(tx, work, "stale", "source checkout changed; live state was not replaced")
        if tx.phase == "replay":
            if reason := await _replay(tx, work, config, start=fresh):
                return _pending(tx, work, "blocked", reason)
            tx.enter("verify")
        if tx.phase == "verify":
            with profile.section("rebase.verify"):
                check_workspace_replay(work, tx.directory, current=True)
                if reason := verify_final(work, tx.directory, tx.plan, config, root=tx.root):
                    return _pending(tx, work, "blocked", reason)
            tx.verified = one(work, "rev-parse", "HEAD")
            tx.enter("staged")
        for phase in ("staged", "unstaged"):
            if tx.phase not in {phase, f"{phase}-restore"}:
                continue
            if one(work, "rev-parse", "HEAD") != tx.verified:
                return _pending(tx, work, "stale", "the verified private commit changed before dirty restoration")
            resume = tx.phase.endswith("-restore")
            if not resume:
                tx.enter(f"{phase}-restore")
            with profile.section(f"rebase.overlay.{phase}"):
                if resume and (tx.directory / "stop.json").exists():
                    if reason := await _resolve(tx, work, phase, None, config):
                        return _pending(tx, work, "blocked", reason)
                if not overlay(work, tx.directory, phase, resume=resume):
                    if not unmerged(work):
                        return _pending(
                            tx, work, "blocked", f"{phase} restore did not finish or provide unmerged entries"
                        )
                    if reason := await _resolve(tx, work, phase, None, config):
                        return _pending(tx, work, "blocked", reason)
                    if not overlay(work, tx.directory, phase, resume=True):
                        return _pending(tx, work, "blocked", f"{phase} restore did not consume the resolved index")
            tx.enter("unstaged" if phase == "staged" else "publishing")
        if tx.phase != "publishing":
            raise LgitError(f"unknown rebase recovery phase: {tx.phase!r}")
        if one(work, "rev-parse", "HEAD") != tx.verified:
            return _pending(tx, work, "stale", "private HEAD no longer matches the verified commit")
        with profile.section("rebase.publish"):
            status, detail = publish_workspace(tx.root, work, tx.directory, tx.plan, config)
        summary = f"{detail}; {_counts(tx)}"
        if status != "published":
            return _pending(tx, work, status, summary)
        tx.enter("published")
        print(f"published {tx.verified}: {summary}")
        _discard(tx)
        return 0
    except (WorkspaceBlocked, RebasePaused) as exc:
        if fresh and tx.phase == "preparing":
            _discard(tx)
            print(f"blocked before replay: {exc}")
            return 2
        return _pending(tx, work, "blocked", str(exc))
    except (OSError, LgitError) as exc:
        if fresh and tx.phase == "preparing":
            # Nothing was replayed; an unusable half-built checkout must not block the next run.
            _discard(tx)
        else:
            # Keep the exact failed operation and owned checkout for inspection, even on fatal errors.
            _pending(tx, work, "failed", str(exc))
        raise LgitError(str(exc)) from exc


async def run_rebase(
    root: Path,
    config: CommitConfig,
    *,
    where: str | None = None,
    onto: str | None = None,
    reorder: Path | None = None,
    no_merges: bool = False,
    dry_run: bool = False,
    context: str = "",
    resume: str | None = None,
    abort: str | None = None,
) -> int:
    """Run a pinned private replay. Exit 2 leaves an inspectable pending, stale, or handoff result."""
    guard_git_environment()
    root = Path(
        os.fsdecode(git.run_git_bytes(["rev-parse", "--show-toplevel"], cwd=root).stdout.removesuffix(b"\n"))
    ).resolve()
    config = replace(config, rebase_drivers=config.rebase_drivers.for_repo(root))
    if resume is None and abort is None:
        if where is None:
            raise LgitError("rebase requires a destination")
        dirty_paths: set[bytes] = set()
        try:
            if dry_run:
                dirty = preflight(root, dirty_paths=dirty_paths)
            else:
                preflight_plan(root)
        except WorkspaceBlocked as exc:
            print(f"blocked before replay: {exc}")
            return 2
        if dry_run:
            plan = plan_rebase(root, where, onto=onto, reorder=reorder, no_merges=no_merges, dry_run=True)
            _plan_summary(plan, dirty)
            if dirty_paths and (overlaps := possible_overlaps(root, plan, dirty_paths)):
                print(f"{len(overlaps)} potential dirty overlaps (not necessarily conflicts):")
                for path in overlaps[:32]:
                    print(f"  {os.fsdecode(path)!r}")
            if plan.action != "noop":
                print(f"publication: {describe_publication(root, config)}")
            print("plan only; no fetch, replay, publication or model calls")
            return 0
    store = git.get_git_dir(root) / "llm-git" / "rebase"
    with transaction_lock(store):
        if resume is not None or abort is not None:
            directory = select(store, abort if abort is not None else resume or "")
            tx = Transaction.load(root, directory)
            if abort is not None:
                try:
                    published = _discard(tx)
                except WorkspaceBlocked as exc:
                    return _pending(tx, None, "blocked", str(exc))
                if published:
                    print(f"removed private rebase {directory.name}; its result was already published")
                else:
                    print(f"removed private rebase {directory.name}; no live history rewound")
                return 0
            if context:
                tx.intent = f"{tx.intent}\n{context}".strip()
                tx.save()
            return await _drive(tx, config, fresh=False)
        if active := transactions(store):
            raise LgitError(f"an existing rebase is pending: {active[0].name}; use --continue or --abort")
        assert where is not None
        validated: str | None = None

        def guard_fetch() -> None:
            nonlocal validated
            validated = preflight(root)

        try:
            with profile.section("rebase.plan"):
                plan = plan_rebase(
                    root,
                    where,
                    onto=onto,
                    reorder=reorder,
                    no_merges=no_merges,
                    dry_run=False,
                    before_fetch=guard_fetch,
                )
            if plan.action == "noop":
                _plan_summary(plan, validated if validated is not None else preflight(root))
        except WorkspaceBlocked as exc:
            print(f"blocked before replay: {exc}")
            return 2
        if plan.action == "noop":
            if git.get_head_hash(root) != plan.source:
                raise LgitError("source HEAD moved while planning the rebase")
            print("already up to date; index and worktree unchanged")
            return 0
        tx = Transaction.create(root, store, plan, context)
        print(f"private rebase {tx.directory.name}; resume after interruption with lgit rebase --continue")
        return await _drive(tx, config, fresh=True)
