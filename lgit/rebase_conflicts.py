"""Capture native Git conflicts and install verified resolutions into an owned checkout."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from . import git
from .errors import LgitError
from .rebase_types import Conflict, RebasePaused, Resolution, Stage, Stop
from .rebase_workspace_git import git as run_private_git

_MODES = {"100644", "100755", "120000", "160000"}


def _entries(raw: bytes) -> Iterator[tuple[bytes, int, Stage]]:
    for record in raw.split(b"\0"):
        if record:
            meta, path = record.split(b"\t", 1)
            mode, oid, slot = meta.split(b" ")
            yield path, int(slot), Stage(mode.decode("ascii"), oid.decode("ascii"))


def unmerged(work: Path, *, index_file: Path | None = None) -> tuple[Conflict, ...]:
    """Read actual stage 1/2/3 entries, including markerless blobs and absent sides."""
    raw = git.run_git_bytes(
        ["ls-files", "-u", "-z"],
        cwd=work,
        index_file=index_file,
        env={"GIT_OPTIONAL_LOCKS": "0"},
        disable_background_features=True,
    ).stdout
    files: dict[bytes, list[Stage | None]] = {}
    for path, slot, stage in _entries(raw):
        if path not in files:
            files[path] = [None, None, None]
        files[path][slot - 1] = stage
    return tuple(Conflict(path, slots[0], slots[1], slots[2]) for path, slots in files.items())


def stage_zero(work: Path, paths: set[bytes]) -> dict[bytes, Stage]:
    """Look up exact resolved entries; paths absent from the index are omitted."""
    if not paths:
        return {}
    args = ["--literal-pathspecs", "ls-files", "--stage", "-z"]
    if sum(map(len, paths)) < 32768:
        args.extend(("--", *map(os.fsdecode, paths)))
    return {p: s for p, n, s in _entries(git.run_git_bytes(args, cwd=work).stdout) if n == 0 and p in paths}


def index_seal(work: Path, ignored: set[bytes]) -> str:
    """Detect manual staging outside this conflict, independent of index stat-cache refreshes."""
    raw = git.run_git_bytes(["ls-files", "--stage", "-z"], cwd=work).stdout
    digest = hashlib.sha256()
    for record in raw.split(b"\0"):
        if record and record.split(b"\t", 1)[1] not in ignored:
            digest.update(record)
            digest.update(b"\0")
    return digest.hexdigest()


def related_stages(a: Sequence[Stage | None], b: Sequence[Stage | None]) -> bool:
    """An exact delete/add blob correspondence is evidence for a coupled rename."""
    for deleted, added in ((a, b), (b, a)):
        if deleted[0] is not None and added[0] is None and (deleted[1] is None or deleted[2] is None):
            if deleted[0] in added[1:]:
                return True
    return False


def rename_cohorts(conflicts: Sequence[Conflict]) -> list[set[bytes]]:
    """Find connected exact delete/add groups without comparing every conflict pair."""
    deletions: dict[Stage, set[bytes]] = {}
    additions: dict[Stage, set[bytes]] = {}
    for conflict in conflicts:
        if conflict.base is None:
            for stage in (conflict.current, conflict.incoming):
                if stage is not None:
                    additions.setdefault(stage, set()).add(conflict.path)
        elif conflict.current is None or conflict.incoming is None:
            deletions.setdefault(conflict.base, set()).add(conflict.path)
    groups: dict[bytes, set[bytes]] = {}
    for stage in deletions.keys() & additions.keys():
        paths = deletions[stage] | additions[stage]
        for path in tuple(paths):
            if path in groups:
                paths.update(groups[path])
        for path in paths:
            groups[path] = paths
    return list({id(paths): paths for paths in groups.values()}.values())


def exact_resolution(conflict: Conflict) -> Resolution | None:
    """Select identical or unchanged sides, merging an independent executable-bit change."""
    base, current, incoming = conflict.base, conflict.current, conflict.incoming
    if current == incoming or incoming == base:
        choice = current
    elif current == base:
        choice = incoming
    elif base and current and incoming and all(s.mode.startswith("100") for s in (base, current, incoming)):
        if current.oid == incoming.oid or incoming.oid == base.oid:
            oid = current.oid
        elif current.oid == base.oid:
            oid = incoming.oid
        else:
            return None
        mode = incoming.mode if current.mode == base.mode else current.mode
        choice = Stage(mode, oid)
    else:
        return None
    return Resolution(
        conflict.path, choice.mode if choice else None, oid=choice.oid if choice else None, driver="exact"
    )


def _target(work: Path, path: bytes) -> Path:
    parts = path.split(b"/")
    if any(p in {b"", b".", b".."} or p.lower() == b".git" for p in parts):
        raise LgitError(f"invalid index path {path!r}")
    target = work / os.fsdecode(path)
    if os.name == "nt" and (b"\\" in path or b":" in path):
        raise LgitError(f"invalid Windows index path {path!r}")
    for parent in target.parents:
        if parent == work:
            break
        if parent.is_symlink():
            raise RebasePaused(f"refusing to write through a symlink ancestor of {path!r}")
    return target


def _dirty_paths(work: Path, paths: Iterable[bytes]) -> set[bytes]:
    wanted = set(paths)
    if not wanted:
        return set()
    args = ["--literal-pathspecs", "diff-files", "--name-only", "-z", "--no-ext-diff"]
    if sum(map(len, wanted)) < 32768:
        args.extend(("--", *map(os.fsdecode, wanted)))
    raw = run_private_git(work, *args, private=True).stdout
    return wanted.intersection(raw.split(b"\0"))


def _markers(data: bytes) -> Counter[bytes]:
    if b"\x00" in data[:8192] or (b"<<<<<<<" not in data and b">>>>>>>" not in data):
        return Counter()
    return Counter(line for line in data.splitlines() if line.startswith((b"<<<<<<< ", b">>>>>>> ", b"||||||| ")))


def validate_blob(stop: Stop, conflict: Conflict, stage: Stage) -> None:
    """Reject newly introduced marker lines, without penalizing existing fixture markers."""
    if stage.mode not in {"100644", "100755"} or stage in (conflict.base, conflict.current, conflict.incoming):
        return
    markers = _markers(stop.blob(stage))
    if markers:
        allowed: Counter[bytes] = Counter()
        for side in (conflict.base, conflict.current, conflict.incoming):
            if side and side.mode != "160000":
                allowed |= _markers(stop.blob(side))
        if markers - allowed:
            raise RebasePaused(f"introduced unresolved conflict markers in {conflict.path!r}")


def apply_resolutions(stop: Stop, edits: Sequence[Resolution], *, produced: bool = False) -> None:
    """Install one validated batch. Only a trusted producer may update a bound clean sibling."""
    if not edits:
        return
    work = stop.work
    if git.get_head_hash(work) != stop.head or unmerged(work) != stop.conflicts:
        raise RebasePaused("private conflict preimage changed; discarded stale resolutions")
    inputs = {c.path: c for c in stop.conflicts}
    siblings = {e.path for e in edits if e.path not in inputs}
    if siblings and not produced:
        raise LgitError("resolution included a path outside its conflict")
    known = stage_zero(work, siblings)
    if _dirty_paths(work, siblings):
        raise RebasePaused("generator would overwrite unstaged edits to a clean output")
    entries = bytearray()
    files = bytearray()
    deletes: list[Path] = []
    seen: set[bytes] = set()
    null = b"0" * len(stop.head)
    for edit in edits:
        path = edit.path
        if path in seen:
            raise LgitError(f"duplicate resolution for {path!r}")
        seen.add(path)
        if path in siblings and (edit.expected is None or known.get(path) != edit.expected):
            raise LgitError(f"generator output {path!r} is not bound to its original tracked entry")
        target = _target(work, path)
        if edit.mode != "160000" and not target.is_symlink() and target.is_dir():
            raise RebasePaused(f"refusing to replace a directory at {path!r}")
        entries.extend(b"0 " + null + b"\t" + path + b"\0")
        if edit.mode is None:
            if edit.data is not None or edit.oid is not None:
                raise LgitError(f"unexpected object for deletion {path!r}")
            deletes.append(target)
            continue
        if edit.mode not in _MODES or (edit.oid is None) == (edit.data is None):
            raise LgitError(f"invalid resolution for {path!r}")
        if edit.data is not None:
            if edit.mode == "160000":
                raise LgitError("gitlink requires a commit object ID")
            oid = git.hash_blob(edit.data, work)
        else:
            assert edit.oid is not None
            oid = edit.oid
        if len(oid) != len(null) or any(c not in "0123456789abcdef" for c in oid):
            raise LgitError(f"invalid resolution object for {path!r}")
        if edit.mode != "160000":
            if conflict := inputs.get(path):
                validate_blob(stop, conflict, Stage(edit.mode, oid))
            files.extend(path + b"\0")
        entries.extend(f"{edit.mode} {oid}\t".encode("ascii") + path + b"\0")
    # Materialize the candidate using Git's checkout filters, BEFORE resolving the real private
    # index. An interrupt cannot mark a still-conflicted working file as successfully restored.
    updates = bytes(entries)
    cmd = ["update-index", "-z", "--index-info"]
    if files:
        index = os.fsdecode(
            git.run_git_bytes(["rev-parse", "--git-path", "index"], cwd=work).stdout.removesuffix(b"\n")
        )
        with git.TempGitIndex(work) as temp:
            shutil.copyfile(work / index, temp.path)
            git.run_git_bytes(cmd, cwd=work, index_file=temp.path, input_bytes=updates)
            run_private_git(
                work, "checkout-index", "--force", "--stdin", "-z", index=temp.path, data=bytes(files), private=True
            )
    for target in deletes:
        target.unlink(missing_ok=True)
    git.run_git_bytes(cmd, cwd=work, input_bytes=updates)
