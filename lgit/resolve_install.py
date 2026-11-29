"""Install verified resolutions using Git's index lock and recoverable worktree moves."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict, Unpack

from . import git
from .rebase_conflicts import _entries, validate_blob
from .rebase_types import RebasePaused, Resolution, Stage, Stop, write_json
from .rebase_workspace_eol import TextPolicy

_READ_ENV = {"GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"}
_REGULAR = {"100644", "100755"}
_MAX_WORK = 32 << 20
_DIR = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)


class _GitOptions(TypedDict, total=False):
    index_file: Path
    input_bytes: bytes
    check: bool


def read_git(work: Path, args: Sequence[str], **kwargs: Unpack[_GitOptions]) -> git.GitBytesResult:
    return git.run_git_bytes(args, cwd=work, env=_READ_ENV, disable_background_features=True, **kwargs)


def index_entries(work: Path, index: Path | None = None) -> dict[bytes, dict[int, Stage]]:
    result: dict[bytes, dict[int, Stage]] = {}
    args = ["ls-files", "--stage", "-z"]
    raw = (read_git(work, args) if index is None else read_git(work, args, index_file=index)).stdout
    for path, slot, stage in _entries(raw):
        result.setdefault(path, {})[slot] = stage
    return result


def _identity(st: os.stat_result) -> tuple[int, int]:
    return st.st_dev, st.st_ino


@contextmanager
def _parent(work: Path, path: bytes) -> Iterator[tuple[int, bytes]]:
    parts = path.split(b"/")
    if any(part in {b"", b".", b".."} or part.lower() == b".git" for part in parts):
        raise RebasePaused(f"unsafe index path {path!r}")
    parent = os.open(work, _DIR)
    try:
        for part in parts[:-1]:
            child = os.open(part, _DIR, dir_fd=parent)
            os.close(parent)
            parent = child
        yield parent, parts[-1]
    finally:
        os.close(parent)


@dataclass(frozen=True, slots=True)
class Image:
    dev: int
    ino: int
    mode: int
    size: int
    mtime: int
    sha256: str

    @classmethod
    def capture(cls, st: os.stat_result, data: bytes) -> Image:
        return cls(st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, hashlib.sha256(data).hexdigest())


def _regular(parent: int, name: bytes, *, with_data: bool) -> tuple[Image, bytes | None] | None:
    try:
        entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(entry.st_mode) or entry.st_mode & 0o7000 or entry.st_size > _MAX_WORK:
        raise RebasePaused(f"not a bounded regular working file: {name!r}")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    with os.fdopen(fd, "rb") as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or _identity(before) != _identity(entry):
            raise RebasePaused(f"file type or identity changed: {name!r}")
        if before.st_size > _MAX_WORK:
            raise RebasePaused(f"working file exceeded capture limit: {name!r}")
        digest = hashlib.sha256()
        if with_data:
            data = f.read(before.st_size + 1)
            size = len(data)
            digest.update(data)
        else:
            data = None
            size = 0
            while chunk := f.read(min(131072, before.st_size - size + 1)):
                size += len(chunk)
                digest.update(chunk)
                if size > before.st_size:
                    break
        after = os.fstat(f.fileno())
    if (
        size > _MAX_WORK
        or after.st_size != size
        or (before.st_mode, before.st_ctime_ns, before.st_mtime_ns, before.st_size)
        != (after.st_mode, after.st_ctime_ns, after.st_mtime_ns, after.st_size)
    ):
        raise RebasePaused(f"file changed during capture: {name!r}")
    return Image(after.st_dev, after.st_ino, after.st_mode, size, after.st_mtime_ns, digest.hexdigest()), data


@dataclass(frozen=True, slots=True)
class Snapshot:
    parent: tuple[int, int]
    file: Image | None


def capture(work: Path, path: bytes, *, with_data: bool = True) -> tuple[Snapshot, bytes | None]:
    """Capture only literal bounded regular files and absence, never traverse symlinks."""
    if os.name != "posix":
        raise RebasePaused("live installation requires POSIX no-follow file operations")
    try:
        with _parent(work, path) as (parent, name):
            value = _regular(parent, name, with_data=with_data)
            return Snapshot(_identity(os.fstat(parent)), value[0] if value else None), value[1] if value else None
    except OSError as exc:
        raise RebasePaused(f"cannot safely capture {path!r}: {exc.strerror}") from exc


def _same_file(parent: int, name: bytes, expected: Image | None) -> bool:
    value = _regular(parent, name, with_data=False)
    return (value[0] if value else None) == expected


@dataclass(slots=True)
class Move:
    path: str
    scratch: str
    parent: tuple[int, int]
    original: Image | None
    candidate: Image | None

    @classmethod
    def decode(cls, raw: dict) -> Move:
        if not re.fullmatch(r"\.lgit-resolve-[0-9a-f]{32}", raw["scratch"]):
            raise RebasePaused("invalid backup path in resolve recovery journal")
        return cls(
            raw["path"],
            raw["scratch"],
            tuple(raw["parent"]),
            Image(**raw["original"]) if raw["original"] is not None else None,
            Image(**raw["candidate"]) if raw["candidate"] is not None else None,
        )

    @contextmanager
    def open(self, work: Path) -> Iterator[tuple[int, bytes, int]]:
        with _parent(work, bytes.fromhex(self.path)) as (parent, name):
            if _identity(os.fstat(parent)) != self.parent:
                raise RebasePaused(f"working parent moved; inspect saved backup {self.scratch}/old")
            scratch = os.open(self.scratch, _DIR, dir_fd=parent)
            try:
                yield parent, name, scratch
            finally:
                os.close(scratch)


@contextmanager
def _serialized(store: Path) -> Iterator[None]:
    import fcntl

    fd = os.open(store / "install.guard", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _exists(fd: int, name: bytes) -> bool:
    try:
        os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _undo(parent: int, name: bytes, scratch: int, move: Move) -> None:
    """Restore with link-if-absent; preserve anything a concurrent writer displaced."""
    old = _exists(scratch, b"old")
    if not old and move.original is not None:
        return  # The original was not moved, or has already been restored.
    if old and _exists(parent, name):
        left = os.stat(name, dir_fd=parent, follow_symlinks=False)
        right = os.stat(b"old", dir_fd=scratch, follow_symlinks=False)
        if _identity(left) == _identity(right):
            return  # Restore completed before an interruption.
    if _exists(parent, name):
        if move.candidate is None or not _same_file(parent, name, move.candidate):
            if not old:
                return  # Our candidate was never linked; this is somebody else's new file.
            raise RebasePaused(f"concurrent work at {os.fsdecode(name)!r}; saved copies in {move.scratch}")
        if _exists(scratch, b"discard"):
            raise RebasePaused(f"additional concurrent work at {os.fsdecode(name)!r}; inspect {move.scratch}")
        os.rename(name, b"discard", src_dir_fd=parent, dst_dir_fd=scratch)
        if not _same_file(scratch, b"discard", move.candidate):
            os.link(b"discard", name, src_dir_fd=scratch, dst_dir_fd=parent, follow_symlinks=False)
            raise RebasePaused(f"concurrent work at {os.fsdecode(name)!r}; saved copies in {move.scratch}")
    elif _exists(scratch, b"discard") and not _same_file(scratch, b"discard", move.candidate):
        os.link(b"discard", name, src_dir_fd=scratch, dst_dir_fd=parent, follow_symlinks=False)
        raise RebasePaused(f"concurrent work at {os.fsdecode(name)!r}; saved copies in {move.scratch}")
    if old:
        os.link(b"old", name, src_dir_fd=scratch, dst_dir_fd=parent, follow_symlinks=False)


def _cleanup_move(work: Path, move: Move, *, committed: bool) -> None:
    with _parent(work, bytes.fromhex(move.path)) as (parent, _):
        if _identity(os.fstat(parent)) != move.parent:
            raise RebasePaused(f"working parent moved; inspect saved backup {move.scratch}/old")
        try:
            scratch = os.open(move.scratch, _DIR, dir_fd=parent)
        except FileNotFoundError:
            return  # Journaled before the scratch directory was created, or already cleaned.
        try:
            if not committed:
                _undo(parent, bytes.fromhex(move.path).rsplit(b"/", 1)[-1], scratch, move)
            elif _exists(scratch, b"old") and not _same_file(scratch, b"old", move.original):
                raise RebasePaused(
                    f"original was edited through another file handle; inspect saved backup {move.scratch}/old"
                )
            for name in (b"new", b"old", b"discard"):
                if _exists(scratch, name):
                    os.unlink(name, dir_fd=scratch)
            os.fsync(parent)
        finally:
            os.close(scratch)
        os.rmdir(move.scratch, dir_fd=parent)
        os.fsync(parent)


def _recover(work: Path, index: Path, store: Path) -> None:
    journal = store / "install.json"
    if not journal.exists():
        return
    try:
        record = json.loads(journal.read_bytes())
    except ValueError as exc:
        raise RebasePaused(f"cannot read interrupted installation record: {journal}") from exc
    if record["index"] != os.fspath(index):
        raise RebasePaused(f"pending installation belongs to another index: {journal}")
    if not re.fullmatch(r"index-[0-9a-f]{32}", record["token"]):
        raise RebasePaused(f"invalid index lock pin in interrupted installation record: {journal}")
    token = store / record["token"]
    index_lock = index.with_name(index.name + ".lock")
    owned: tuple[int, int] = tuple(record["owner"])
    try:
        committed = record["committed"] or _identity(index.stat()) == owned
        if not committed and record["moves"]:
            try:
                os.link(token, index_lock)
            except FileExistsError:
                if _identity(index_lock.lstat()) != owned:
                    raise RebasePaused(f"Git index locked during recovery; retry after it is idle: {journal}") from None
            indexed = index_entries(work)
            current = _stage_manifest(indexed, {bytes.fromhex(p) for p in record["before"]})
            committed = current == record["after"]
            if not committed and current != record["before"]:
                raise RebasePaused(
                    f"index changed during interrupted installation; inspect {journal} and saved backups"
                )
        for item in reversed(record["moves"]):
            _cleanup_move(work, Move.decode(item), committed=committed)
    finally:
        try:
            if _identity(index_lock.lstat()) == owned:
                index_lock.unlink()
        except FileNotFoundError:
            pass
    alt = store / (token.name + "-prepared")
    alt.unlink(missing_ok=True)
    alt.with_name(alt.name + ".lock").unlink(missing_ok=True)
    token.unlink(missing_ok=True)
    journal.unlink()
    _sync_dir(store)
    _sync_dir(index.parent)


def recover_install(work: Path, index: Path, store: Path) -> None:
    if (store / "install.json").exists():
        with _serialized(store):
            _recover(work, index, store)


def _sync_dir(path: Path) -> None:
    fd = os.open(path, _DIR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _stage_manifest(entries: Mapping[bytes, dict[int, Stage]], paths: set[bytes]) -> dict[str, list[list]]:
    return {p.hex(): [[n, s.mode, s.oid] for n, s in sorted(entries.get(p, {}).items())] for p in sorted(paths)}


def install_resolutions(
    stop: Stop,
    index: Path,
    store: Path,
    edits: Sequence[Resolution],
    preimages: Mapping[bytes, Snapshot],
    require_current: Callable[[], None],
    require_publish: Callable[[], None],
    *,
    eol: Mapping[bytes, TextPolicy | None],
) -> None:
    """Hold index.lock only while publishing; never unlink/overwrite a competing index or file."""
    if not edits:
        return
    conflicts = {c.path: c for c in stop.conflicts}
    targets = {edit.path for edit in edits}
    if len(targets) != len(edits) or targets - preimages.keys():
        raise RebasePaused("worker proposed duplicate or unauthorized paths")
    prepared: dict[bytes, tuple[Stage | None, bytes | None]] = {}
    updates = bytearray()
    for edit in edits:
        path = edit.path
        if path not in conflicts and edit.expected is None:
            raise RebasePaused(f"unbound producer output {path!r}")
        updates.extend(b"0 " + b"0" * len(stop.head) + b"\t" + path + b"\0")
        if edit.mode is None and edit.oid is None and edit.data is None:
            prepared[path] = None, None
            continue
        if edit.mode not in _REGULAR or (edit.oid is None) == (edit.data is None):
            raise RebasePaused(f"unsupported live resolution kind for {path!r}")
        stage: Stage | None
        data: bytes | None
        assert edit.mode is not None
        policy = eol.get(path)
        if edit.data is not None:
            data = policy.clean(edit.data) if policy else edit.data
            oid = read_git(stop.work, ["hash-object", "--no-filters", "-w", "--stdin"], input_bytes=data)
            stage = Stage(edit.mode, oid.stdout.strip().decode("ascii"))
        else:
            assert edit.oid is not None
            if len(edit.oid) != len(stop.head) or any(c not in "0123456789abcdef" for c in edit.oid):
                raise RebasePaused(f"invalid resolution object for {path!r}")
            stage = Stage(edit.mode, edit.oid)
            data = stop.blob(stage)
        if len(data) > _MAX_WORK:
            raise RebasePaused(f"resolution exceeds live working-file limit: {path!r}")
        if conflict := conflicts.get(path):
            validate_blob(stop, conflict, stage)
        if policy and policy.clean(data) != data:
            raise RebasePaused(f"noncanonical resolution would change on Git check-in: {path!r}")
        prepared[path] = stage, policy.checkout(data) if policy else data
        updates.extend(f"{stage.mode} {stage.oid}\t".encode("ascii") + path + b"\0")

    with _serialized(store):
        _recover(stop.work, index, store)
        journal = store / "install.json"
        token = store / ("index-" + uuid.uuid4().hex)
        token.touch(exist_ok=False, mode=0o600)
        owner = _identity(token.stat())
        record: dict = {"index": os.fspath(index), "token": token.name, "owner": owner, "moves": [], "committed": False}
        write_json(journal, record)
        lock = index.with_name(index.name + ".lock")
        try:
            try:
                os.link(token, lock)
            except FileExistsError as exc:
                raise RebasePaused("Git index is locked by another process; no resolution installed") from exc
            require_current()
            before = index_entries(stop.work)
            record["before"] = _stage_manifest(before, targets)
            for edit in edits:
                if edit.path not in conflicts and before.get(edit.path) != {0: edit.expected}:
                    raise RebasePaused(f"tracked producer output changed: {edit.path!r}")
            index_bytes = index.read_bytes()
            alt = store / (token.name + "-prepared")
            try:
                alt.write_bytes(index_bytes)
                read_git(
                    stop.work,
                    ["-c", "core.splitIndex=false", "update-index", "--no-split-index", "-z", "--index-info"],
                    index_file=alt,
                    input_bytes=bytes(updates),
                )
                expected = dict(before)
                for path, (stage, _) in prepared.items():
                    if stage:
                        expected[path] = {0: stage}
                    else:
                        expected.pop(path, None)
                record["after"] = _stage_manifest(expected, targets)
                if index_entries(stop.work, alt) != expected:
                    raise RebasePaused("incremental index update would alter unrelated or D/F entries")
                with token.open("wb") as file:
                    file.write(alt.read_bytes())
                    os.fchmod(file.fileno(), stat.S_IMODE(index.stat().st_mode))
                    file.flush()
                    os.fsync(file.fileno())
            finally:
                alt.unlink(missing_ok=True)
                alt.with_name(alt.name + ".lock").unlink(missing_ok=True)

            require_current()
            moves = []
            for path, (stage, data) in prepared.items():
                snapshot = preimages[path]
                move = Move(path.hex(), ".lgit-resolve-" + uuid.uuid4().hex, snapshot.parent, snapshot.file, None)
                record["moves"].append(asdict(move))
                write_json(journal, record)
                with _parent(stop.work, path) as (parent, name):
                    if _identity(os.fstat(parent)) != snapshot.parent or not _same_file(parent, name, snapshot.file):
                        raise RebasePaused(f"worktree preimage changed: {path!r}")
                    os.mkdir(move.scratch, mode=0o700, dir_fd=parent)
                    os.fsync(parent)
                with move.open(stop.work) as (parent, name, scratch):
                    if data is not None:
                        assert stage is not None
                        fd = os.open(b"new", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=scratch)
                        with os.fdopen(fd, "wb") as file:
                            file.write(data)
                            file.flush()
                            permissions = stat.S_IMODE(snapshot.file.mode) if snapshot.file else 0o644
                            if bool(permissions & 0o100) != (stage.mode == "100755"):
                                permissions = permissions | 0o111 if stage.mode == "100755" else permissions & ~0o111
                            os.fchmod(file.fileno(), permissions)
                            os.fsync(file.fileno())
                            move.candidate = Image.capture(os.fstat(file.fileno()), data)
                        record["moves"][-1] = asdict(move)
                        write_json(journal, record)
                    if not _same_file(parent, name, snapshot.file):
                        raise RebasePaused(f"worktree preimage changed: {path!r}")
                    if snapshot.file is not None:
                        os.rename(name, b"old", src_dir_fd=parent, dst_dir_fd=scratch)
                        os.fsync(scratch)
                        os.fsync(parent)
                        if not _same_file(scratch, b"old", snapshot.file):
                            raise RebasePaused(f"concurrent worktree change moved to backup: {path!r}")
                    if data is not None:
                        os.link(b"new", name, src_dir_fd=scratch, dst_dir_fd=parent)
                    os.fsync(scratch)
                    os.fsync(parent)
                moves.append(move)
            require_publish()
            for move in moves:
                with move.open(stop.work) as (parent, name, scratch):
                    if not _same_file(parent, name, move.candidate) or not _same_file(scratch, b"old", move.original):
                        raise RebasePaused(f"worktree changed before publishing: {bytes.fromhex(move.path)!r}")
            if _identity(lock.lstat()) != owner or index.read_bytes() != index_bytes:
                raise RebasePaused("live Git index changed before publication")
            os.replace(lock, index)
            _sync_dir(index.parent)
            record["committed"] = True
            write_json(journal, record)
        finally:
            _recover(stop.work, index, store)
