"""Immutable inputs to a replay step, shared by Git, conflict drivers, and model workers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from .errors import LgitError
from .rebase_workspace_git import object_reader, one


class RebasePaused(LgitError):
    """The prepared state cannot advance without operator action in the private checkout."""


@dataclass(frozen=True, slots=True)
class Plan:
    """A replay range and destination pinned before an isolated checkout is opened."""

    source: str
    cut: str
    target: str
    commits: tuple[str, ...]
    merges: tuple[str, ...]
    order: tuple[str, ...]
    preserve_merges: bool
    pure_reorder: bool
    action: str
    object_sources: tuple[str, ...] = ()
    tracking: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Stage:
    """One index entry's exact file mode and object ID (including gitlinks)."""

    mode: str
    oid: str


@dataclass(frozen=True, slots=True)
class Conflict:
    """The actual three-way preimage; an absent stage denotes a missing path."""

    path: bytes
    base: Stage | None
    current: Stage | None
    incoming: Stage | None


@dataclass(frozen=True, slots=True)
class Resolution:
    """A scoped private-index edit, represented by bytes, an existing object, or absence."""

    path: bytes
    mode: str | None
    data: bytes | None = None
    oid: str | None = None
    driver: str = ""
    expected: Stage | None = None


@dataclass(frozen=True, slots=True)
class LiveOperation:
    """Git's observed operation metadata, never a guessed identity for a stash."""

    kind: str
    head: str
    head_ref: str
    incoming: tuple[str, ...]
    bases: tuple[str, ...]
    source: str | None
    pins: str


@dataclass(frozen=True, slots=True)
class Stop:
    """A conflict snapshot whose identity remains fixed while workers are answering."""

    work: Path
    state_dir: Path
    plan: Plan
    phase: str
    original: str | None
    conflicts: tuple[Conflict, ...]
    live: LiveOperation | None = None
    head: str = field(init=False)
    _id: str = field(init=False, repr=False)
    _blobs: dict[str, bytes] = field(init=False, default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        head = self.live.head if self.live is not None else one(self.work, "rev-parse", "HEAD")
        object.__setattr__(self, "head", head)
        digest = hashlib.sha256()
        for key in (self.plan.source, self.plan.cut, self.plan.target, self.phase, self.original or "", head):
            digest.update(key.encode("ascii") + b"\0")
        if self.live is not None:
            digest.update(self.live.pins.encode("ascii") + b"\0")
        for conflict in self.conflicts:
            digest.update(conflict.path + b"\0")
            for stage in (conflict.base, conflict.current, conflict.incoming):
                if stage is not None:
                    digest.update(f"{stage.mode} {stage.oid}".encode("ascii"))
                digest.update(b"\0")
        object.__setattr__(self, "_id", digest.hexdigest())

    def fingerprint(self) -> str:
        """Bind suggestions to this operation, step, HEAD, paths, modes and complete stage set."""
        return self._id

    def prefetch(self, stages: Iterable[Stage | None]) -> None:
        """Read each requested blob once in a single Git process, retaining exact bytes."""
        oids = dict.fromkeys(s.oid for s in stages if s and s.mode != "160000" and s.oid not in self._blobs)
        if not oids:
            return
        with object_reader(self.work, "blob") as read:
            for oid in oids:
                self._blobs[oid] = read(oid)

    def blob(self, stage: Stage) -> bytes:
        """Return a stage's stored bytes; gitlinks do not contain file content."""
        if stage.mode == "160000":
            raise LgitError(f"gitlink {stage.oid} has no file content")
        if stage.oid not in self._blobs:
            self.prefetch((stage,))
        return self._blobs[stage.oid]


def _unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _non_finite(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON value {value}")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        _non_finite(value)
    return result


def parse_json(raw: bytes | str, *, finite: bool = True) -> Any:
    """Parse JSON with unambiguous keys and no NaN/Infinity tokens; raise ValueError otherwise.

    `finite=False` accepts an out-of-range literal such as 1e999 (as infinity): it is
    valid JSON grammar in a user's file, but never in a record lgit or a producer emits.
    """
    return json.loads(
        raw,
        object_pairs_hook=_unique_keys,
        parse_constant=_non_finite,
        parse_float=_finite_float if finite else float,
    )


def write_json(path: Path, value: object) -> None:
    """Atomically replace a private transaction record before its next side effect."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        try:
            json.dump(value, tmp, separators=(",", ":"), allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            os.unlink(tmp.name)
            raise
    try:
        os.replace(tmp.name, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
