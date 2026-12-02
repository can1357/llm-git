"""Git and byte-preserving filesystem primitives for the workspace transaction."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import stat
import subprocess
import tempfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Literal, NamedTuple

from .errors import GitError, LgitError

Entry = tuple[str, str]
Entries = dict[bytes, Entry]

# Reject repository/config redirection: the plan, verifier and workspace must all
# interpret the requested directory as the same repository.
_REDIRECT = {
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_ATTR_SOURCE",
    "GIT_COMMON_DIR",
    "GIT_CONFIG",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_DIR",
    "GIT_GRAFT_FILE",
    "GIT_GLOB_PATHSPECS",
    "GIT_ICASE_PATHSPECS",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_LITERAL_PATHSPECS",
    "GIT_NAMESPACE",
    "GIT_NOGLOB_PATHSPECS",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_QUARANTINE_PATH",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_WORK_TREE",
}


def guard_git_environment() -> None:
    bad = sorted(
        name for name in os.environ if name in _REDIRECT or name.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    )
    if bad:
        raise LgitError(
            f"lgit cannot use inherited Git repository/config overrides: {', '.join(bad)}; unset them first"
        )


def is_private_checkout(root: Path) -> bool:
    return root.name.startswith("lgit-rebase-") and (root / ".git" / "lgit-private").is_file()


def git_env(*, index: Path | None = None, private: bool = False) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _REDIRECT and not key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    }
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1", LC_ALL="C")
    if private:
        env.update(
            GIT_ALLOW_PROTOCOL="",
            GIT_ATTR_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_SYSTEM=os.devnull,
        )
    if index is not None:
        env["GIT_INDEX_FILE"] = os.fspath(index)
    return env


def git_argv(args: Sequence[str | os.PathLike[str]]) -> list[str]:
    return [
        "git",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "-c",
        "core.splitIndex=false",
        "-c",
        "core.trustctime=true",
        "-c",
        "core.checkStat=default",
        *(os.fspath(arg) for arg in args),
    ]


def git(
    root: Path,
    *args: str | os.PathLike[str],
    data: bytes | None = None,
    index: Path | None = None,
    allow: tuple[int, ...] = (0,),
    private: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    try:
        result = subprocess.run(
            git_argv(args),
            cwd=root,
            input=data,
            capture_output=True,
            env=git_env(index=index, private=private or is_private_checkout(root)),
        )
    except OSError as exc:
        raise GitError(f"could not run git {args[0]}: {exc}") from exc
    if result.returncode not in allow:
        detail = (result.stderr or result.stdout).decode(errors="replace").strip()
        raise GitError(f"{args[0]}: {detail or f'exit {result.returncode}'}")
    return result


def one(root: Path, *args: str | os.PathLike[str], index: Path | None = None, private: bool = False) -> str:
    return os.fsdecode(git(root, *args, index=index, private=private).stdout.removesuffix(b"\n"))


def _advance_detached_head(root: Path, source: str, tip: str) -> None:
    # A normal --no-deref CAS also accepts a symbolic HEAD whose referent has
    # the expected OID. Check detachment while Git holds the prepared ref lock.
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            git_argv(["update-ref", "-m", "lgit: verified initial checkout", "--stdin"]),
            cwd=root,
            env=git_env(private=True),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as transaction,
    ):
        assert transaction.stdin is not None and transaction.stdout is not None
        requests, responses = transaction.stdin, transaction.stdout
        try:
            requests.write(f"start\noption no-deref\nupdate HEAD {tip} {source}\nprepare\n".encode("ascii"))
            requests.flush()
            if responses.readline() == b"start: ok\n" and responses.readline() == b"prepare: ok\n":
                if git(root, "symbolic-ref", "--no-recurse", "-q", "HEAD", allow=(0, 1)).returncode != 1:
                    raise LgitError("private HEAD is no longer detached; initial checkout was not installed")
                requests.write(b"commit\n")
                requests.flush()
                if responses.readline() == b"commit: ok\n":
                    requests.close()
                    if transaction.wait() == 0:
                        return
        except BrokenPipeError:
            pass
        finally:
            requests.close()
        transaction.wait()
        errors.seek(0)
        detail = errors.read().decode(errors="replace").strip()
        raise GitError(f"could not advance the initial detached HEAD: {detail or 'ref transaction declined'}")


def checkout_initial(root: Path, source: str, tip: str, tree: str) -> None:
    """Populate a sealed blank checkout without overwriting even ignored paths."""
    admin = root / ".git"
    index, lock = admin / "index", admin / "index.lock"
    with lock.open("xb") as owned:
        lock_info = os.fstat(owned.fileno())
        try:
            if os.path.lexists(index):
                raise LgitError("the private index appeared before initial checkout")
            if tip != source:
                _advance_detached_head(root, source, tip)
            with tempfile.TemporaryDirectory(dir=admin, prefix="lgit-initial-") as directory:
                shadow = Path(directory) / "index"
                git(root, "read-tree", tree, index=shadow)
                # Unlike read-tree -u/--reset, checkout-index without --force
                # refuses existing files even if Git's ignore rules cover them.
                git(root, "-c", "checkout.workers=8", "checkout-index", "--all", "--index", index=shadow)
                os.link(shadow, index)
        finally:
            if os.path.lexists(lock) and os.path.samestat(lock_info, lock.lstat()):
                lock.unlink()


def rows(raw: bytes) -> list[bytes]:
    return raw.removesuffix(b"\0").split(b"\0") if raw else []


def index_entries(raw: bytes) -> Entries:
    result = {}
    for row in rows(raw):
        meta, path = row.split(b"\t", 1)
        tag, mode, oid, stage = meta.decode("ascii").split()
        if stage != "0":
            raise LgitError("rebase requires an index without unmerged entries")
        if tag != "H" or mode not in ("100644", "100755", "120000"):
            raise LgitError("rebase does not support sparse, assume-unchanged, or submodule index entries")
        result[path] = (mode, oid)
    return result


def tree_entries(root: Path, tree: str, *, paths: set[bytes] | None = None) -> Entries:
    if paths is not None and not paths:
        return {}
    # Use literal lookups for small deltas; avoid an oversized argv when
    # validating a policy change spanning many paths.
    select = (
        ["--", *map(os.fsdecode, sorted(paths))]
        if paths is not None and len(paths) <= 64 and sum(map(len, paths)) < 32_768
        else []
    )
    result = {}
    for row in rows(git(root, "--literal-pathspecs", "ls-tree", "-r", "-z", tree, *select).stdout):
        meta, path = row.split(b"\t", 1)
        if paths is not None and path not in paths:
            continue
        mode, kind, oid = meta.decode("ascii").split()
        if kind != "blob" or mode not in ("100644", "100755", "120000"):
            raise LgitError("rebase does not support trees containing submodules")
        result[path] = (mode, oid)
    return result


class PathAttrs(NamedTuple):
    filter: bytes
    encoding: bytes
    ident: bytes
    eol: bytes
    text: bytes
    crlf: bytes
    merge: bytes
    diff: bytes
    binary: bytes
    lgit_format: bytes

    def protected(self) -> bool:
        inactive = (b"unspecified", b"unset")
        return self.filter not in (*inactive, b"set") or self.encoding not in inactive or self.ident == b"set"


_ATTR_NAMES = (
    "filter",
    "working-tree-encoding",
    "ident",
    "eol",
    "text",
    "crlf",
    "merge",
    "diff",
    "binary",
    "lgit-format",
)

_NO_ATTRS = PathAttrs(*((b"unspecified",) * len(_ATTR_NAMES)))
_ATTR_SLOTS = {name.encode("ascii"): slot for slot, name in enumerate(_ATTR_NAMES)}


def read_attrs(
    root: Path,
    paths: Iterable[bytes],
    *,
    source: str | None = None,
    cached: bool = False,
    index: Path | None = None,
) -> dict[bytes, PathAttrs]:
    result = dict.fromkeys(paths, _NO_ATTRS)
    if not result:
        return result
    args = ["check-attr", "-z", "--stdin", "--all"]
    if source is not None:
        args.append(f"--source={source}")
    if cached:
        args.append("--cached")
    # With --all Git omits unspecified attributes. Group its path-ordered
    # records and share profiles instead of allocating an attribute map per path.
    fields = iter(rows(git(root, *args, data=b"\0".join(result) + b"\0", index=index).stdout))
    previous = None
    values = list(_NO_ATTRS)
    profiles = {_NO_ATTRS: _NO_ATTRS}
    for path, name, value in zip(fields, fields, fields, strict=True):
        slot = _ATTR_SLOTS.get(name)
        if slot is None:
            continue
        if previous != path:
            if previous is not None:
                profile = PathAttrs(*values)
                result[previous] = profiles.setdefault(profile, profile)
                values[:] = _NO_ATTRS
            previous = path
        values[slot] = value
    if previous is not None:
        profile = PathAttrs(*values)
        result[previous] = profiles.setdefault(profile, profile)
    return result


_INDEX_DEBUG = re.compile(
    rb"  ctime: (\d+):(\d+)\n  mtime: (\d+):(\d+)\n  dev: (\d+)\tino: (\d+)\n"
    rb"  uid: (\d+)\tgid: (\d+)\n  size: (\d+)\tflags: ([0-9a-f]+)\n"
)


class IndexStat(NamedTuple):
    mtime_ns: int
    size: int
    synthetic: bool
    ctime_ns: int
    dev: int
    ino: int
    uid: int
    gid: int


def index_stat(root: Path, *, index: Path | None = None) -> tuple[Entries, dict[bytes, IndexStat]]:
    """Read only the index; retain cached mtime and size without opening tracked files."""
    raw = git(root, "ls-files", "--stage", "-v", "--debug", "-z", index=index).stdout
    entries, stats = {}, {}
    start = 0
    while start < len(raw):
        end = raw.index(b"\0", start)
        meta, path = raw[start:end].split(b"\t", 1)
        tag, mode, oid, stage = meta.decode("ascii").split()
        if stage != "0":
            raise LgitError("rebase requires an index without unmerged entries")
        if tag != "H" or mode not in ("100644", "100755", "120000"):
            raise LgitError("rebase does not support sparse, assume-unchanged, or submodule index entries")
        match = _INDEX_DEBUG.match(raw, end + 1)
        if match is None:
            raise GitError("Git did not provide index stat information")
        csec, cnsec, seconds, nanos, dev, ino, uid, gid, size = map(int, match.groups()[:-1])
        # The intent-to-add bit in Git's extended index flags is not a blob.
        if int(match[10], 16) & (1 << 29):
            raise LgitError("rebase does not support intent-to-add entries; stage or unstage them first")
        entries[path] = (mode, oid)
        stats[path] = IndexStat(
            seconds * 10**9 + nanos, size, not (csec or cnsec or dev or ino), csec * 10**9 + cnsec, dev, ino, uid, gid
        )
        start = match.end()
    return entries, stats


def object_sizes(root: Path, kind: Literal["blob", "commit"], oids: Iterable[str]) -> dict[str, int]:
    """Size pinned objects of one type without loading them; any other object or expression is an error."""
    wanted = dict.fromkeys(oids)
    if not wanted:
        return {}
    raw = git(
        root,
        "cat-file",
        "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        data="".join(f"{oid}\n" for oid in wanted).encode("ascii"),
    ).stdout
    expected = kind.encode("ascii")
    rows = raw.splitlines()
    if len(rows) != len(wanted):
        raise GitError(f"incomplete pinned {kind} sizes")
    sizes = {}
    for oid, row in zip(wanted, rows, strict=True):
        fields = row.split()
        if len(fields) != 3 or fields[0] != oid.encode("ascii") or fields[1] != expected:
            raise GitError(f"pinned {kind} {oid} is unavailable")
        sizes[oid] = int(fields[2])
    return sizes


def read_objects(root: Path, kind: Literal["blob", "tree", "commit"], oids: Iterable[str]) -> dict[str, bytes]:
    """Read each distinct pinned object of one type through a single Git process."""
    wanted = dict.fromkeys(oids)
    if not wanted:
        return {}
    with object_reader(root, kind) as read:
        return {oid: read(oid) for oid in wanted}


@contextmanager
def object_reader(root: Path, kind: Literal["blob", "tree", "commit"]) -> Iterator[Callable[[str], bytes]]:
    """Stream pinned objects of one type through a single Git process."""
    expected = kind.encode("ascii")
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            git_argv(["cat-file", "--batch"]),
            cwd=root,
            env=git_env(private=is_private_checkout(root)),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as process,
    ):
        assert process.stdin is not None and process.stdout is not None
        requests, responses = process.stdin, process.stdout

        def read(oid: str) -> bytes:
            requests.write(oid.encode("ascii") + b"\n")
            requests.flush()
            header = responses.readline().split()
            if len(header) != 3 or header[0] != oid.encode("ascii") or header[1] != expected:
                raise GitError(f"pinned {kind} {oid} is unavailable")
            size = int(header[2])
            data = responses.read(size)
            if len(data) != size or responses.read(1) != b"\n":
                raise GitError(f"incomplete pinned {kind} {oid}")
            return data

        try:
            yield read
        finally:
            requests.close()
            responses.close()
        if process.wait():
            errors.seek(0)
            raise GitError(f"could not read pinned {kind}s: {errors.read().decode(errors='replace').strip()}")


def path_stamp(info: os.stat_result) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _regular_capture(
    parent: int,
    name: bytes,
    initial: os.stat_result,
    path: bytes,
    algorithm: str,
    objects: Path | None,
    expected: str,
    content: dict[bytes, bytes] | None,
    sha256: dict[bytes, bytes] | None,
    stamps: dict[bytes, list[int]] | None,
    *,
    materializes: bool,
) -> Entry:
    stamp = path_stamp(initial)
    issue = LgitError(f"workspace path changed during capture: {os.fsdecode(path)!r}")
    fd_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    for attempt in range(2 if materializes else 1):
        try:
            fd = os.open(name, fd_flags, dir_fd=parent)
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise issue from exc
        with os.fdopen(fd, "rb") as file:
            opened = os.fstat(file.fileno())
            at_open = path_stamp(opened)
            if at_open[:4] != stamp[:4] or not stat.S_ISREG(opened.st_mode):
                raise issue
            header = f"blob {opened.st_size}\0".encode()
            hasher = hashlib.new(algorithm, header)
            digest = hashlib.sha256() if sha256 is not None else None
            data = None
            if content is not None:
                data = file.read()
                size = len(data)
                hasher.update(data)
                if digest is not None:
                    digest.update(data)
            else:
                size = 0
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    size += len(chunk)
                    hasher.update(chunk)
                    if digest is not None:
                        digest.update(chunk)

            def same_path() -> list[int]:
                try:
                    return path_stamp(os.stat(name, dir_fd=parent, follow_symlinks=False))
                except (FileNotFoundError, NotADirectoryError) as exc:
                    raise issue from exc

            closed = path_stamp(os.fstat(file.fileno()))
            named = same_path()
            if size != opened.st_size or named[:4] != stamp[:4] or closed[:4] != stamp[:4]:
                raise issue
            if stamp != at_open or stamp != closed or stamp != named:
                if attempt == 0 and materializes and closed == named:
                    # An authenticated COW mount may update the timestamps on its
                    # first open/read. Retry only the same named inode/type/size,
                    # discarding that first read before any bytes become visible.
                    stamp = named
                    continue
                raise issue
            oid = hasher.hexdigest()
            if objects is not None and oid != expected:
                if data is not None:
                    _store_blob(objects, oid, header, data)
                else:
                    file.seek(0)

                    def verify(expected_stamp: list[int] = stamp) -> bool:
                        return path_stamp(os.fstat(file.fileno())) == expected_stamp == same_path()

                    _store_blob(objects, oid, header, file, algorithm=algorithm, verify=verify, changed=issue)
            if content is not None and data is not None:
                content[path] = data
            if sha256 is not None and digest is not None:
                sha256[path] = digest.hexdigest().encode("ascii")
            if stamps is not None:
                stamps[path] = stamp
            return "100755" if opened.st_mode & stat.S_IXUSR else "100644", oid
    raise issue


def read_path(
    root: int,
    path: bytes,
    algorithm: str,
    objects: Path | None = None,
    expected: str = "",
    content: dict[bytes, bytes] | None = None,
    sha256: dict[bytes, bytes] | None = None,
    stamps: dict[bytes, list[int]] | None = None,
    *,
    materializes: bool = False,
) -> Entry | None:
    """Read the literal path without following symlink parents or opening special files."""
    parts = path.split(b"/")
    if any(p in (b"", b".", b"..") or p.lower() == b".git" for p in parts):
        raise LgitError(f"rebase cannot capture workspace path {os.fsdecode(path)!r}")
    parent = root
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            if parent != root:
                os.close(parent)
            parent = child
        name = parts[-1]
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            return None
        if stat.S_ISLNK(info.st_mode):
            data = os.readlink(name, dir_fd=parent)
            stamp = path_stamp(info)
            if stamp != path_stamp(os.stat(name, dir_fd=parent, follow_symlinks=False)):
                raise LgitError(f"workspace path changed during capture: {os.fsdecode(path)!r}")
            mode = "120000"
            if content is not None:
                content[path] = data
            if stamps is not None:
                stamps[path] = stamp
        elif stat.S_ISREG(info.st_mode):
            return _regular_capture(
                parent,
                name,
                info,
                path,
                algorithm,
                objects,
                expected,
                content,
                sha256,
                stamps,
                materializes=materializes,
            )
        else:
            raise LgitError(f"rebase cannot preserve special workspace path {os.fsdecode(path)!r}")
    except FileNotFoundError, NotADirectoryError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP and len(parts) > 1:
            return None
        raise LgitError(f"could not capture workspace path {os.fsdecode(path)!r}: {exc}") from exc
    finally:
        if parent != root:
            os.close(parent)
    header = f"blob {len(data)}\0".encode()
    hasher = hashlib.new(algorithm, header)
    hasher.update(data)
    oid = hasher.hexdigest()
    if objects is not None and oid != expected:
        _store_blob(objects, oid, header, data)
    return mode, oid


def _store_blob(
    objects: Path,
    oid: str,
    header: bytes,
    data: bytes | BinaryIO,
    *,
    algorithm: str = "",
    verify: Callable[[], bool] | None = None,
    changed: LgitError | None = None,
) -> None:
    path = objects / oid[:2] / oid[2:]
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            compressor = zlib.compressobj()
            file.write(compressor.compress(header))
            if isinstance(data, bytes):
                file.write(compressor.compress(data))
            else:
                assert verify is not None and changed is not None
                proof = hashlib.new(algorithm, header)
                while chunk := data.read(1024 * 1024):
                    proof.update(chunk)
                    file.write(compressor.compress(chunk))
                if proof.hexdigest() != oid or not verify():
                    raise changed
            file.write(compressor.flush())
            file.flush()
            os.fsync(file.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def capture_paths(
    root: Path,
    paths: Mapping[bytes, Entry],
    algorithm: str,
    objects: Path | None = None,
    *,
    content: dict[bytes, bytes] | None = None,
    sha256: dict[bytes, bytes] | None = None,
    stamps: dict[bytes, list[int]] | None = None,
    materializes: bool = False,
) -> Entries:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        out = {}
        for path, (_, expected) in paths.items():
            value = read_path(
                fd, path, algorithm, objects, expected, content, sha256, stamps, materializes=materializes
            )
            if value is not None:
                out[path] = value
        return out
    finally:
        os.close(fd)


def store_bytes(data: bytes, algorithm: str, objects: Path | None, *, known_oid: str = "") -> str:
    header = f"blob {len(data)}\0".encode()
    oid = known_oid
    if not oid:
        hasher = hashlib.new(algorithm, header)
        hasher.update(data)
        oid = hasher.hexdigest()
    if objects is not None:
        _store_blob(objects, oid, header, data)
    return oid


def write_tree(root: Path, entries: Mapping[bytes, Entry | None], scratch: Path, *, base: str | None = None) -> str:
    if base is not None and not entries:
        return base
    with tempfile.TemporaryDirectory(dir=scratch, prefix="tree-") as directory:
        index = Path(directory) / "index"
        if base is not None:
            git(root, "read-tree", base, index=index)
        if entries:
            data = b""
            if base is not None:  # Deletions from an empty index are no-ops.
                zero = b"0 " + b"0" * len(base) + b"\t"
                data = b"".join(zero + path + b"\0" for path, entry in entries.items() if entry is None)
            data += b"".join(
                f"{entry[0]} {entry[1]}\t".encode() + path + b"\0"
                for path, entry in entries.items()
                if entry is not None
            )
            git(root, "update-index", "-z", "--index-info", data=data, index=index)
        return one(root, "write-tree", index=index)


def _directory_stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_ino, info.st_mtime_ns, info.st_ctime_ns


def seed_objects(source: Path, dest: Path, *, pin_dir: Path | None = None) -> bool:
    """Pin immutable local object pools without making recovery depend on their source names.

    A linked checkout often has almost no objects of its own. Pin its local alternates
    too. When work and Git administration live on different devices, keep the owned
    links beside the transaction journal, not in the original repository's object pool.
    Unsupported layouts and repack races fall back to acquiring the requested graph.
    """
    if not source.is_dir():
        return False
    dest_device = dest.stat().st_dev
    pool = dest
    if source.stat().st_dev != dest_device:
        if pin_dir is None or pin_dir.parent.stat().st_dev != source.stat().st_dev:
            return False
        pool = pin_dir.resolve()
        if b"\n" in os.fsencode(pool) or b"\r" in os.fsencode(pool):
            return False
        pool.mkdir(mode=0o700, exist_ok=True)
        (pool / "pack").mkdir(exist_ok=True)
    device = pool.stat().st_dev
    stack = [source.resolve()]
    seen: set[Path] = set()
    try:
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            if current in (pool, dest) or current.stat().st_dev != device:
                return False
            seen.add(current)
            if not _link_object_pool(current, pool, stack):
                return False
        if pool != dest:
            (dest / "info").mkdir(exist_ok=True)
            with (dest / "info" / "alternates").open("xb") as file:
                file.write(os.fsencode(pool) + b"\n")
                file.flush()
                os.fsync(file.fileno())
        return True
    except OSError:
        return False


def _link_object_pool(source: Path, pool: Path, stack: list[Path]) -> bool:
    """Take owned names for pack triplets and loose objects; never follow network alternates."""
    if os.path.lexists(source / "info" / "http-alternates"):
        return False
    alternate = source / "info" / "alternates"
    stamps = {p: _directory_stamp(p) for p in (source, source / "pack", alternate)}
    if stamps[alternate] is not None:
        for name in alternate.read_bytes().splitlines():
            if not name or name.startswith(b"#"):
                continue
            if name.startswith(b'"') or b"\0" in name:
                return False  # Let Git handle C-quoted alternate paths.
            stack.append((source / os.fsdecode(name)).resolve(strict=True))

    def link(path: Path, target: Path) -> None:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise OSError(errno.EINVAL, "object is not a regular immutable file", path)
        if not target.exists():
            os.link(path, target, follow_symlinks=False)

    for path in (source / "pack").glob("pack-*"):
        if path.suffix in (".pack", ".idx", ".rev"):
            link(path, pool / "pack" / path.name)
    for bucket in source.iterdir():
        if len(bucket.name) != 2 or any(c not in "0123456789abcdef" for c in bucket.name):
            continue
        if not stat.S_ISDIR(bucket.lstat().st_mode):
            return False
        stamps[bucket] = _directory_stamp(bucket)
        target = pool / bucket.name
        target.mkdir(exist_ok=True)
        for path in bucket.iterdir():
            if len(path.name) in (38, 62) and all(c in "0123456789abcdef" for c in path.name):
                link(path, target / path.name)
    return all(_directory_stamp(path) == stamp for path, stamp in stamps.items())


def present_objects(root: Path, oids: Iterable[str], *, commits: bool = False) -> set[str]:
    wanted = tuple(dict.fromkeys(oids))
    if not wanted:
        return set()
    raw = git(
        root,
        "cat-file",
        "--batch-check=%(objectname) %(objecttype)",
        data=("".join(f"{oid}\n" for oid in wanted)).encode(),
    ).stdout
    return {
        parts[0].decode("ascii")
        for row in raw.splitlines()
        if len(parts := row.split()) == 2 and parts[1] != b"missing" and (not commits or parts[1] == b"commit")
    }


def import_objects(source: Path, dest: Path, oids: Iterable[str]) -> None:
    wanted = tuple(dict.fromkeys(oids))
    if not wanted:
        return
    # A self-contained pack: no persistent alternates, no source refs or object changes.
    thin = ["--thin"] if any(oid.startswith("^") for oid in wanted) else []
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(
            git_argv(["pack-objects", "--revs", "--stdout", "--delta-base-offset", *thin]),
            cwd=source,
            env=git_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as pack:
            assert pack.stdin is not None and pack.stdout is not None
            try:
                pack.stdin.write(("\n".join(wanted) + "\n").encode())
                pack.stdin.close()
                result = subprocess.run(
                    git_argv(["index-pack", "--stdin", "--fix-thin"]),
                    cwd=dest,
                    env=git_env(),
                    stdin=pack.stdout,
                    capture_output=True,
                )
            finally:
                pack.stdout.close()
            source_status = pack.wait()
            if result.returncode or source_status:
                errors.seek(0)
                detail = (errors.read() + result.stderr).decode(errors="replace").strip()
                raise GitError(f"could not import pinned objects: {detail}")


def has_commit(root: Path, oid: str) -> bool:
    return git(root, "cat-file", "-e", f"{oid}^{{commit}}", allow=(0, 1, 128)).returncode == 0


def merge_trees(root: Path, base: str, current: str, incoming: str) -> tuple[str, list[bytes]]:
    if base == incoming or current == incoming:
        return current, []
    if base == current:
        return incoming, []

    # Old enough Git versions lack --merge-base. Synthetic siblings enforce the
    # exact base on every supported merge-tree version; never enter the replay DAG.
    def commit(tree: str, parent: str | None = None) -> str:
        return os.fsdecode(
            git(
                root,
                "-c",
                "user.name=lgit",
                "-c",
                "user.email=lgit@localhost",
                "commit-tree",
                tree,
                "--no-gpg-sign",
                *(["-p", parent] if parent is not None else []),
                data=b"lgit workspace overlay\n",
            ).stdout.strip()
        )

    ancestor = commit(base)
    ours, theirs = commit(current, ancestor), commit(incoming, ancestor)
    proc = git(
        root,
        "-c",
        "merge.renames=true",
        "merge-tree",
        "--write-tree",
        "-z",
        "--no-messages",
        ours,
        theirs,
        allow=(0, 1),
    )
    width = len(base)
    tree = proc.stdout[:width].decode("ascii")
    conflicts = rows(proc.stdout[width:].lstrip(b"\n\0"))
    if len(tree) != width or any(c not in "0123456789abcdef" for c in tree) or (proc.returncode != 0 and not conflicts):
        raise GitError(f"could not determine three-way overlay result: {proc.stderr.decode(errors='replace').strip()}")
    return tree, conflicts


def install_stages(root: Path, stages: Iterable[bytes], zero: str, *, index: Path) -> None:
    entries = list(stages)
    paths = dict.fromkeys(row.split(b"\t", 1)[1] for row in entries)
    if not paths:
        return
    deletes = [f"0 {zero}\t".encode() + path for path in paths]
    git(root, "update-index", "-z", "--index-info", data=b"\0".join([*deletes, *entries]) + b"\0", index=index)
