"""Shared conflict drivers; checkout-specific controllers own preimage checks and installation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from . import profile
from .config import CommitConfig
from .rebase_conflicts import exact_resolution, rename_cohorts
from .rebase_drivers import structural_resolution
from .rebase_producers import RecordCollision, resolve_produced
from .rebase_types import Conflict, Resolution, Stage, Stop, blob_sizes
from .rebase_verify import original_resolution


def deterministic_resolutions(stop: Stop, sources: Sequence[Conflict]) -> list[Resolution]:
    with profile.section("rebase.deterministic"):
        edits = []
        dependencies: set[bytes] = set()
        if stop.phase == "replay" and stop.plan.pure_reorder:
            from .rebase_reorder import collect_reorder_evidence, reorder_resolutions, reorder_roundtrip_resolutions

            evidence = collect_reorder_evidence(stop, [conflict.path for conflict in sources])
            edits = reorder_resolutions(stop, sources, evidence=evidence)
            early = {edit.path for edit in edits}
            edits.extend(
                reorder_roundtrip_resolutions(stop, [conflict for conflict in sources if conflict.path not in early])
            )
            dependencies = {path for path, proof in evidence.items() if proof.risk}
            dependencies.update(edit.path for edit in edits)
        text = []
        for conflict in sources:
            # A structural/text merge does not prove the clean-applied lines
            # were authored against the API available at this point in replay.
            if conflict.path in dependencies:
                continue
            edit = exact_resolution(conflict) or original_resolution(stop, conflict)
            if edit is not None:
                edits.append(edit)
            elif all(s and s.mode.startswith("100") for s in (conflict.base, conflict.current, conflict.incoming)):
                text.append(conflict)
        # Do not hydrate megabyte binary/packed conflicts to discover that no text driver applies.
        limit = 1 << 20
        sizes = blob_sizes(
            stop.work, list(dict.fromkeys(s.oid for c in text for s in (c.base, c.current, c.incoming) if s))
        )
        eligible = [
            c for c in text if all(s and sizes.get(s.oid, limit + 1) <= limit for s in (c.base, c.current, c.incoming))
        ]
        if sum(sizes.values()) <= 8 * limit:
            stop.prefetch(stage for c in eligible for stage in (c.base, c.current, c.incoming))
        for conflict in eligible:
            if edit := structural_resolution(stop, conflict):
                edits.append(edit)
        proved = {edit.path for edit in edits}
        for cohort in rename_cohorts(stop.conflicts):
            if not cohort <= proved:
                proved.difference_update(cohort)
        return edits if len(proved) == len(edits) else [edit for edit in edits if edit.path in proved]


async def worker_resolutions(
    stop: Stop,
    conflicts: Sequence[Conflict],
    config: CommitConfig,
    *,
    intent: str,
    require_current: Callable[[], None] | None = None,
) -> tuple[list[Resolution], str | None]:
    from .rebase_workers import resolve_workers

    with profile.section("rebase.workers"):
        if stop.phase == "replay" and stop.plan.pure_reorder:
            from .rebase_reorder import collect_reorder_evidence

            return await resolve_workers(
                stop,
                conflicts,
                config,
                intent=intent,
                require_current=require_current,
                reorder_evidence=collect_reorder_evidence(stop, [conflict.path for conflict in conflicts]),
            )
        if require_current is not None:
            return await resolve_workers(stop, conflicts, config, intent=intent, require_current=require_current)
        return await resolve_workers(stop, conflicts, config, intent=intent)


async def producer_resolutions(
    stop: Stop,
    conflicts: Sequence[Conflict],
    config: CommitConfig,
    *,
    intent: str,
    require_current: Callable[[], None] | None = None,
    pinned_index: Mapping[bytes, Mapping[int, Stage]] | None = None,
) -> tuple[list[Resolution], str | None]:
    with profile.section("rebase.producers"):
        if require_current is not None:
            require_current()
        collisions: list[RecordCollision] = []
        edits, reason = resolve_produced(stop, conflicts, config, collisions=collisions, pinned_index=pinned_index)
        if collisions:
            from .rebase_workers import resolve_records

            if require_current is not None:
                require_current()
                choices, blocked = await resolve_records(
                    stop, collisions, config, intent=intent, require_current=require_current
                )
                require_current()
            else:
                choices, blocked = await resolve_records(stop, collisions, config, intent=intent)
            if blocked:
                return edits, "; ".join(filter(None, (reason, blocked)))
            return resolve_produced(stop, conflicts, config, choices=choices, pinned_index=pinned_index)
        return edits, reason
