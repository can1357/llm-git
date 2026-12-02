"""Private transaction receipts and compare-before-resume guards for an interrupted rebase."""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .errors import LgitError
from .rebase_conflicts import index_seal, stage_zero, validate_blob
from .rebase_types import Conflict, Plan, RebasePaused, Resolution, Stage, Stop, write_json
from .rebase_workspace_git import git

_ID = re.compile(r"[0-9a-f]{16}\Z")


@contextmanager
def transaction_lock(directory: Path) -> Iterator[None]:
    """Serialize lgit controllers only; this lock is NOT a live workspace publication lock."""
    import fcntl

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "lock").open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            raise LgitError("another lgit rebase controller owns this checkout") from exc
        yield


def _read(path: Path) -> dict:
    try:
        obj = json.loads(path.read_bytes())
    except (OSError, UnicodeError, ValueError) as exc:
        raise LgitError(f"cannot read rebase recovery record {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise LgitError(f"invalid rebase recovery record {path}")
    return obj


@dataclass(slots=True)
class Transaction:
    """A private sequencer's next operation; written before live or private state transitions."""

    root: Path
    directory: Path
    plan: Plan
    intent: str
    phase: str = "preparing"
    verified: str = ""
    reason: str = ""

    @classmethod
    def create(cls, root: Path, store: Path, plan: Plan, intent: str) -> Transaction:
        """Reserve one private transaction and make its immutable plan recoverable."""
        directory = store / uuid.uuid4().hex[:16]
        directory.mkdir(mode=0o700)
        tx = cls(root, directory, plan, intent)
        write_json(directory / "plan.json", asdict(plan))
        tx.save()
        return tx

    @classmethod
    def load(cls, root: Path, directory: Path) -> Transaction:
        """Open a journal only for the checkout that created it."""
        state = _read(directory / "transaction.json")
        if state.get("version") != 1 or state.get("root") != str(root):
            raise LgitError(f"rebase transaction does not belong to this checkout: {directory}")
        values = _read(directory / "plan.json")
        try:
            for key in ("commits", "merges", "order", "object_sources", "tracking"):
                values[key] = tuple(values[key])
            return cls(
                root, directory, Plan(**values), state["intent"], state["phase"], state["verified"], state["reason"]
            )
        except (KeyError, TypeError) as exc:
            raise LgitError(f"invalid rebase transaction {directory}: {exc}") from exc

    def save(self) -> None:
        """Replace the small mutable journal without copying the immutable commit graph."""
        write_json(
            self.directory / "transaction.json",
            {
                "version": 1,
                "root": str(self.root),
                "phase": self.phase,
                "intent": self.intent,
                "verified": self.verified,
                "reason": self.reason,
            },
        )

    def enter(self, phase: str) -> None:
        """Record a new resumable phase before executing it."""
        self.phase, self.reason = phase, ""
        self.save()


def transactions(store: Path) -> list[Path]:
    """List owned journal directories, ignoring unrelated files and symlinks."""
    return sorted(p for p in store.iterdir() if _ID.fullmatch(p.name) and not p.is_symlink() and p.is_dir())


def select(store: Path, requested: str) -> Path:
    """Require a unique active transaction or an exact transaction ID."""
    candidates = transactions(store)
    if requested:
        candidates = [p for p in candidates if p.name == requested]
    if len(candidates) != 1:
        raise LgitError(
            "expected one rebase transaction; available: " + (", ".join(p.name for p in transactions(store)) or "none")
        )
    return candidates[0]


def _sides(conflict: Conflict) -> list[list[str] | None]:
    return [
        [stage.mode, stage.oid] if stage else None for stage in (conflict.base, conflict.current, conflict.incoming)
    ]


@dataclass(slots=True)
class ConflictReceipt:
    """Limit manual and generated edits to a native stop's original scope."""

    phase: str
    original: str | None
    head: str
    inputs: dict[str, list[list[str] | None]]
    outside: str
    siblings: list[str] = field(default_factory=list)
    applied: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def open(cls, stop: Stop) -> ConflictReceipt:
        """Capture initial stage preimages or reject a resume with unrelated edits."""
        path = stop.state_dir / "stop.json"
        if not path.exists():
            receipt = cls(
                stop.phase,
                stop.original,
                stop.head,
                {c.path.hex(): _sides(c) for c in stop.conflicts},
                index_seal(stop.work, {c.path for c in stop.conflicts}),
            )
            receipt.save(stop)
            return receipt
        receipt = cls(**_read(path))
        if (stop.phase, stop.original, stop.head) != (receipt.phase, receipt.original, receipt.head):
            raise RebasePaused("private sequencer/HEAD moved away from its pending conflict")
        for c in stop.conflicts:
            if receipt.inputs.get(c.path.hex()) != _sides(c):
                raise RebasePaused(f"unmerged index stages changed for {c.path!r}; refusing stale resolution")
        receipt.check_scope(stop)
        return receipt

    def check_scope(self, stop: Stop) -> None:
        """Do not allow edits elsewhere in the private index to ride this commit."""
        if index_seal(stop.work, self.allowed()) != self.outside:
            raise RebasePaused(
                "private index changed outside the pending conflict paths; undo that staging before continuing"
            )

    def allowed(self) -> set[bytes]:
        """Paths this stop owns, including specifically bound outputs of approved producers."""
        return {bytes.fromhex(p) for p in (*self.inputs, *self.siblings)}

    def bind_siblings(self, stop: Stop, edits: Sequence[Resolution]) -> None:
        """Extend the seal only for exact, currently tracked producer outputs."""
        extra = {e.path for e in edits if e.expected is not None} - self.allowed()
        if extra:
            self.check_scope(stop)
            known = stage_zero(stop.work, extra)
            if any(e.path in extra and e.expected != known.get(e.path) for e in edits):
                raise LgitError("generator's clean output changed before staging")
            self.siblings.extend(p.hex() for p in sorted(extra))
            self.outside = index_seal(stop.work, self.allowed())
            self.save(stop)

    def note(self, stop: Stop, edits: Sequence[Resolution]) -> None:
        """Attribute the actual staged objects, not predicted model output, to their resolver."""
        actual = stage_zero(stop.work, {e.path for e in edits})
        for edit in edits:
            stage = actual.get(edit.path)
            self.applied[edit.path.hex()] = {
                "mode": stage.mode if stage else None,
                "oid": stage.oid if stage else None,
                "driver": edit.driver,
            }
        self.save(stop)

    def save(self, stop: Stop) -> None:
        """Persist the scope while a multi-phase or manually resolved stop is incomplete."""
        write_json(stop.state_dir / "stop.json", asdict(self))

    def finish(self, stop: Stop) -> None:
        """Attest resolved blobs (including scoped user resolutions) for checkpoint verification.

        The receipt stays until its consumer records the resolved index as used, so a
        continuation that fails first is validated again on the next resume.
        """
        if stop.conflicts:
            raise LgitError("cannot finish a conflict receipt with unmerged entries")
        self.check_scope(stop)
        paths = self.allowed()
        actual = stage_zero(stop.work, paths)
        dirty = set(
            git(
                stop.work, "diff-files", "--name-only", "-z", "--no-ext-diff", "--no-textconv", private=True
            ).stdout.split(b"\0")
        )
        if problem := sorted(paths & dirty):
            # diff-files may see stale stat info after update-index --index-info. Diff against
            # the working bytes with Git's filters; exit status, not an empty display, decides.
            for path in problem:
                if git(
                    stop.work,
                    "--literal-pathspecs",
                    "diff",
                    "--quiet",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--",
                    os.fsdecode(path),
                    private=True,
                    allow=(0, 1),
                ).returncode:
                    raise RebasePaused(f"private working copy of {path!r} is not the staged resolution")
        for path in paths:
            key = path.hex()
            stage = actual.get(path)
            row = self.applied.get(key, {})
            mode, oid = (stage.mode, stage.oid) if stage else (None, None)
            if not row or (row["mode"], row["oid"]) != (mode, oid):
                if stage and key in self.inputs:
                    sides = [Stage(*s) if s else None for s in self.inputs[key]]
                    validate_blob(stop, Conflict(path, *sides), stage)
                self.applied[key] = {"mode": mode, "oid": oid, "driver": "manual"}
        directory = stop.state_dir / "resolutions"
        directory.mkdir(exist_ok=True)
        name = self.original if self.phase == "replay" else self.phase
        write_json(directory / f"{name}.json", self.applied)
