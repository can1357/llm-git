"""A durable private rebase workspace; live activation is a separate operation."""

from __future__ import annotations

import base64
import errno
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import tempfile
import unicodedata
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

from . import profile
from .errors import GitError, LgitError
from .rebase_types import write_json
from .rebase_workspace_eol import TextPolicy, text_policy
from .rebase_workspace_git import (
    Entries,
    Entry,
    IndexStat,
    PathAttrs,
    capture_paths,
    checkout_initial,
    git,
    git_argv,
    git_env,
    has_commit,
    import_objects,
    index_entries,
    index_stat,
    install_stages,
    merge_trees,
    object_reader,
    object_sizes,
    one,
    path_stamp,
    present_objects,
    read_attrs,
    rows,
    seed_objects,
    store_bytes,
    tree_entries,
    write_tree,
)
from .rebase_workspace_git import (
    guard_git_environment as guard_git_environment,
)

if TYPE_CHECKING:
    from .config import CommitConfig
    from .rebase_types import Plan


class WorkspaceBlocked(LgitError):
    """The private result is retained, but needs an operator or backend decision."""


_OPERATIONS = (
    "MERGE_HEAD",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
    "REBASE_HEAD",
    "rebase-merge",
    "rebase-apply",
    "sequencer",
    "BISECT_START",
    "index.lock",
    "HEAD.lock",
    "packed-refs.lock",
)


def _encode(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _decode(value: str) -> bytes:
    return base64.b64decode(value, validate=True)


def _check_case_paths(paths: Iterable[bytes], *, fold: bool) -> None:
    if not fold:
        return
    spellings: dict[str, str] = {}
    for raw in paths:
        path = os.fsdecode(raw)
        while path:
            key = unicodedata.normalize("NFC", path).casefold()
            first = spellings.get(key)
            if first is not None:
                if first != path:
                    raise WorkspaceBlocked(f"case-insensitive checkout cannot preserve both {first!r} and {path!r}")
                break  # This spelling's ancestors already passed.
            spellings[key] = path
            path = path.rpartition("/")[0]


def _entries(value: Entries) -> dict[str, list[str]]:
    return {_encode(path): [mode, oid] for path, (mode, oid) in value.items()}


def _paths(value: dict[str, list[str]]) -> Entries:
    return {_decode(path): (mode, oid) for path, (mode, oid) in value.items()}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _layout(root: Path) -> dict[str, Any]:
    keys = ("root", "git_dir", "common_dir")
    args = ("--show-toplevel", "--absolute-git-dir", "--git-common-dir")
    result = git(
        root,
        "rev-parse",
        "--is-bare-repository",
        "--show-object-format",
        "--path-format=absolute",
        *args,
        allow=(0, 128),
    )
    parts = result.stdout.removesuffix(b"\n").split(b"\n")
    if parts[0] == b"true":
        raise LgitError("rebase requires a checked-out worktree; bare repositories are not supported")
    paths: Iterable[str]
    if result.returncode == 0 and len(parts) == 5:
        algorithm = parts[1].decode("ascii")
        paths = map(os.fsdecode, parts[2:])
    else:
        # Rev-parse paths may contain newlines; preserve their exact spelling.
        algorithm = one(root, "rev-parse", "--show-object-format")
        paths = (one(root, "rev-parse", "--path-format=absolute", arg) for arg in args)
    return {
        **{key: str(Path(path).resolve()) for key, path in zip(keys, paths, strict=True)},
        "object_format": algorithm,
    }


class _Head(TypedDict):
    ref: str | None
    oid: str


def _head(root: Path) -> _Head:
    raw = git(root, "symbolic-ref", "--no-recurse", "-q", "HEAD", allow=(0, 1))
    sym = os.fsdecode(raw.stdout.removesuffix(b"\n")) if raw.returncode == 0 else None
    result = git(root, "rev-parse", "--verify", "HEAD^{commit}", allow=(0, 128))
    if result.returncode:
        raise LgitError("rebase requires a committed HEAD")
    return {"ref": sym, "oid": result.stdout.decode("ascii").strip()}


def _marker_paths(layout: dict[str, Any], ref: str | None) -> list[Path]:
    git_dir, common = Path(layout["git_dir"]), Path(layout["common_dir"])
    paths = [git_dir / name for name in _OPERATIONS]
    if common != git_dir:
        paths.append(common / "packed-refs.lock")
    if ref is not None and ref.startswith("refs/heads/"):
        paths.append(common / (ref + ".lock"))
    return paths


def _require_idle(layout: dict[str, Any], ref: str | None, ignore: frozenset[Path] = frozenset()) -> None:
    for path in _marker_paths(layout, ref):
        if path not in ignore and os.path.lexists(path):
            raise LgitError(f"rebase cannot use a workspace with an active Git operation or lock: {path}")


def _read_config(root: Path) -> tuple[dict[str, list[str]], bytes]:
    raw = git(root, "config", "--null", "--list").stdout
    config: dict[str, list[str]] = {}
    for row in rows(raw):
        raw_key, separator, value = row.partition(b"\n")
        config.setdefault(os.fsdecode(raw_key), []).append(os.fsdecode(value) if separator else "true")
    return config, raw


def _settings(root: Path, layout: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, str | None]]:
    config, raw = _read_config(root)

    def last(key: str, default: str = "") -> str:
        return config.get(key, [default])[-1]

    def active(key: str) -> bool:
        return key in config and last(key).lower() not in ("false", "no", "off", "0")

    shallow, _, shared = git(root, "rev-parse", "--is-shallow-repository", "--shared-index-path").stdout.partition(
        b"\n"
    )
    if active("core.sparsecheckout") or active("index.sparse") or shared:
        raise LgitError("rebase does not support sparse checkout or split indexes")
    for key in ("core.filemode", "core.symlinks"):
        if key in config and not active(key):
            raise LgitError(f"rebase requires {key} to preserve file types and modes")
    common = Path(layout["common_dir"])
    if (common / "info/grafts").exists() or git(root, "for-each-ref", "--count=1", "refs/replace/").stdout:
        raise LgitError("rebase does not support Git grafts or replacement refs")
    if shallow == b"true" or any(
        key == "extensions.partialclone" or (key.startswith("remote.") and key.endswith(".promisor") and active(key))
        for key in config
    ):
        raise LgitError("rebase requires a complete, non-shallow repository")
    hooks = Path(last("core.hookspath", str(common / "hooks"))).expanduser()
    if not hooks.is_absolute():
        hooks = root / hooks
    for name in ("pre-rebase", "post-rewrite"):
        if (hooks / name).is_file() and os.access(hooks / name, os.X_OK):
            raise LgitError(
                f"rebase cannot bypass the configured {name} hook; use the workspace's supported rebase workflow"
            )

    auxiliary = [common / "info/attributes", common / "info/exclude"]
    for key, filename in (("core.attributesfile", "attributes"), ("core.excludesfile", "ignore")):
        if key in config:
            # An empty value disables the file, as in Git.
            if value := last(key):
                path = Path(value).expanduser()
                auxiliary.append(path if path.is_absolute() else root / path)
        else:
            xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
            auxiliary.append(xdg / "git" / filename)
    system = git(root, "var", "GIT_ATTR_SYSTEM", allow=(0, 1, 129)).stdout.removesuffix(b"\n")
    if system:
        auxiliary.append(Path(os.fsdecode(system)))
    pins: dict[str, str | None] = {
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "GIT_ATTR_NOSYSTEM": os.environ.get("GIT_ATTR_NOSYSTEM"),
    }
    for path in dict.fromkeys(auxiliary):
        try:
            pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            pins[str(path)] = None
    return config, pins


def _index_bytes(layout: dict[str, Any]) -> bytes | None:
    try:
        return (Path(layout["git_dir"]) / "index").read_bytes()
    except FileNotFoundError:
        return None


def _untracked(root: Path) -> Entries:
    return dict.fromkeys(rows(git(root, "ls-files", "--others", "--exclude-standard", "-z").stdout), ("", ""))


def preflight_plan(root: Path) -> None:
    """Reject unsafe source layout and Git policy before planning can fetch."""
    guard_git_environment()
    layout = _layout(root)
    root = Path(layout["root"])
    _isolation(root)
    _require_idle(layout, _head(root)["ref"])
    _settings(root, layout)


def _dirty_summary(staged: int, unstaged: int, untracked: int) -> str:
    return f"{staged} staged, {unstaged} unstaged, {untracked} untracked"


def workspace_dirty_summary(state_dir: Path) -> str:
    """Report the dirty overlay sealed during workspace preparation."""
    return _dirty_summary(*_read(state_dir / "snapshot.json")["dirty_counts"])


def preflight(root: Path, *, dirty_paths: set[bytes] | None = None) -> str:
    """Read-only startup checks, without executing source filters or fetching."""
    guard_git_environment()
    root = Path(_layout(root)["root"])
    _isolation(root)
    with profile.section("rebase.workspace.preflight"):
        snapshot, _, staged, dirty, untracked = _capture(root)
    unstaged = dirty.keys() | {_decode(path) for path in snapshot["raw"]}
    if dirty_paths is not None:
        dirty_paths.update(staged.keys() | unstaged | untracked.keys())
    return _dirty_summary(len(staged), len(unstaged), len(untracked))


@contextmanager
def _shadow_index(layout: dict[str, Any]) -> Iterator[tuple[Path, bytes | None, int]]:
    path = Path(layout["git_dir"]) / "index"
    try:
        with path.open("rb") as index:
            timestamp = os.fstat(index.fileno()).st_mtime_ns
            original = index.read()
    except FileNotFoundError:
        timestamp, original = 0, None
    with tempfile.TemporaryDirectory(prefix="lgit-stat-") as scratch:
        shadow = Path(scratch) / "index"
        if original is not None:
            shadow.write_bytes(original)
        yield shadow, original, timestamp


def _possibly_dirty(
    root: Path,
    entries: Entries,
    stats: dict[bytes, IndexStat],
    timestamp: int,
    *,
    managed_dirty: set[bytes] | None = None,
    expect_missing: set[bytes] | None = None,
) -> set[bytes]:
    """Find stat suspects without hashing files or running checkout converters."""
    prefix = os.fsencode(root) + b"/"
    parents = {b"": True}

    def directory(path: bytes) -> bool:
        if path not in parents:
            present = directory(path.rpartition(b"/")[0])
            if present:
                try:
                    present = stat.S_ISDIR(os.lstat(prefix + path).st_mode)
                except FileNotFoundError, NotADirectoryError:
                    present = False
            parents[path] = present
        return parents[path]

    suspects = set(managed_dirty or ())
    mask = (1 << 32) - 1  # Stat fields in the Git index have 32-bit width.
    for name, info in stats.items():
        check_missing = expect_missing is not None and name in expect_missing
        if not check_missing and name in suspects:
            continue
        if not directory(name.rpartition(b"/")[0]) or (
            not check_missing and info.mtime_ns and info.mtime_ns >= timestamp
        ):
            suspects.add(name)
            continue
        try:
            observed = os.lstat(prefix + name)
        except FileNotFoundError, NotADirectoryError:
            suspects.add(name)
            continue
        mode = observed.st_mode
        if check_missing and not stat.S_ISDIR(mode):
            raise LgitError(f"workspace deletion was replaced during capture: {os.fsdecode(name)!r}")
        if stat.S_ISREG(mode):
            kind = "100755" if mode & stat.S_IXUSR else "100644"
        elif stat.S_ISLNK(mode):
            kind = "120000"
        else:
            suspects.add(name)
            continue
        if kind != entries[name][0] or observed.st_size & mask != info.size:
            suspects.add(name)
        elif info.synthetic and managed_dirty is not None:
            # A provider index records the base's mtime seconds and size;
            # its own delta is required to corroborate those synthetic stats.
            if observed.st_mtime_ns // 10**9 != info.mtime_ns // 10**9:
                suspects.add(name)
        elif (
            observed.st_mtime_ns != info.mtime_ns
            or observed.st_ctime_ns != info.ctime_ns
            or observed.st_dev & mask != info.dev
            or observed.st_ino & mask != info.ino
            or observed.st_uid & mask != info.uid
            or observed.st_gid & mask != info.gid
        ):
            suspects.add(name)
    return suspects


class _ManagedCheckout(NamedTuple):
    argv: list[str]
    name: str
    base: str
    source: str
    changes: set[bytes]

    def tracked_changes(self, paths: dict[bytes, IndexStat]) -> set[bytes]:
        changes = self.changes
        if not changes:
            return set()
        tracked = paths.keys() & changes
        if changes - paths.keys():
            for path in paths.keys() - tracked:
                parent = path.rpartition(b"/")[0]
                while parent:
                    if parent in changes:
                        tracked.add(path)
                        break
                    parent = parent.rpartition(b"/")[0]
        return tracked

    def identity(self) -> list[str]:
        return [*self.argv, self.name, self.base, self.source]


def _provider_argv() -> list[str]:
    cmd = shutil.which("ovnfs")
    if cmd is None:
        return []
    argv = [str(Path(cmd).resolve())]
    for flag, var in (("--state", "OVNFS_STATE"), ("--mount", "OVNFS_MOUNT")):
        if value := os.environ.get(var):
            argv.extend((flag, str(Path(value).resolve())))
    return argv


def _provider_json(root: Path, argv: list[str], command: str, name: str) -> dict[str, Any] | None:
    result = _provider(root, argv, "--json", command, name)
    if result.returncode:
        return None
    try:
        value = json.loads(result.stdout)
    except ValueError, UnicodeError:
        return None
    return value if isinstance(value, dict) else None


def _provider_mount(root: Path) -> bool:
    return root.parent.is_mount() and root.stat().st_dev == root.parent.stat().st_dev


def _managed_checkout(root: Path, config: dict[str, list[str]]) -> _ManagedCheckout | None:
    name = config.get("ovnfs.checkout", [""])[-1]
    if name != root.name or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name) or not _provider_mount(root):
        return None
    argv = _provider_argv()
    if not argv or Path(argv[0]).is_relative_to(root):
        return None
    local = git(root, "config", "--local", "--get", "ovnfs.checkout", allow=(0, 1)).stdout
    if local != name.encode("ascii") + b"\n":
        return None
    listing = _provider_json(root, argv, "ls", name)
    entries = listing.get("checkouts") if listing else None
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(record := entries[0], dict):
        return None
    base, source = record.get("base"), record.get("source")
    if (
        record.get("name") != name
        or record.get("path") != str(root)
        or record.get("git") is not True
        or not isinstance(base, str)
        or not base
        or not isinstance(source, str)
        or not Path(source).is_absolute()
    ):
        return None
    diff = _provider_json(root, argv, "diff", name)
    changes = diff.get("changes") if diff and diff.get("from") in ("base", base) else None
    if not isinstance(changes, list):
        return None
    paths: set[bytes] = set()
    for change in changes:
        if not isinstance(change, dict) or change.get("status") not in ("A", "M", "D"):
            return None
        path = change.get("path")
        if not isinstance(path, str) or "\ufffd" in path or "\0" in path:
            return None
        raw = os.fsencode(path)
        if any(part in (b"", b".", b"..") or part.lower() == b".git" for part in raw.split(b"/")):
            return None
        paths.add(raw)
    return _ManagedCheckout(argv, name, base, source, paths)


def _restricted(attrs: PathAttrs) -> bool:
    return attrs.protected() or attrs.merge not in (b"unspecified", b"unset", b"set", b"text", b"binary", b"union")


def _checkout_policy(attrs: PathAttrs) -> tuple[bytes, ...]:
    return attrs[:7]


def _conversion_error(path: bytes) -> WorkspaceBlocked:
    return WorkspaceBlocked(
        f"cannot safely restore conversion at {os.fsdecode(path)!r}; preserve or commit its local bytes and use the "
        "repository's supported checkout workflow for this path"
    )


_LFS_POINTER = re.compile(
    rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (0|[1-9][0-9]{0,19})\n"
)


def _lfs_policy(attrs: PathAttrs) -> bool:
    return (
        attrs.filter == b"lfs"
        and attrs.encoding in (b"unspecified", b"unset")
        and attrs.ident != b"set"
        and attrs.merge in (b"lfs", b"unspecified", b"unset", b"set", b"text", b"binary", b"union")
    )


def _path_stamp(root: Path, path: bytes) -> list[int]:
    info = os.lstat(os.fsencode(root) + b"/" + path)
    return path_stamp(info)


def _indexed_blob(root: Path, oid: str) -> bytes:
    return git(root, "cat-file", "blob", oid).stdout


_LITERAL_ATTRS = b"-text -crlf -eol -filter -ident !working-tree-encoding"


@contextmanager
def _conversion_checkout(
    objects: Path,
    algorithm: str,
    *,
    parent: Path | None = None,
    attrs: bytes = _LITERAL_ATTRS,
) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(dir=parent, prefix="lgit-conversion-") as directory:
        scratch = Path(directory)
        git(scratch, "init", "--quiet", "--template=", f"--object-format={algorithm}", private=True)
        admin = scratch / ".git"
        (admin / "objects/info/alternates").write_bytes(os.fsencode(objects) + b"\n")
        (admin / "info").mkdir(exist_ok=True)
        (admin / "info/attributes").write_bytes(b"* " + attrs + b"\n")
        yield scratch


def _builtin_checkout_oid(
    layout: dict[str, Any],
    attrs: PathAttrs,
    config: dict[str, list[str]],
    oid: str,
) -> str | None:
    if attrs.filter not in (b"unspecified", b"unset", b"set"):
        return None
    options = [_LITERAL_ATTRS]
    if attrs.ident == b"set":
        options.append(b"ident")
    if attrs.encoding != b"unspecified":
        if not re.fullmatch(rb"[A-Za-z0-9._:+-]+", attrs.encoding) or attrs.encoding in (b"set", b"unset"):
            return None
        options.append(b"working-tree-encoding=" + attrs.encoding)
    if len(options) == 1:
        return None
    rule = text_policy(attrs, config)
    if rule is not None:
        options.extend((b"text=auto" if rule.automatic else b"text", b"eol=crlf" if rule.crlf else b"eol=lf"))
    algorithm = layout["object_format"]
    with _conversion_checkout(Path(layout["common_dir"]) / "objects", algorithm, attrs=b" ".join(options)) as scratch:
        result = git(scratch, "cat-file", "--filters", "--path=blob", oid, allow=(0, 128), private=True)
    return store_bytes(result.stdout, algorithm, None) if result.returncode == 0 else None


def _attribute_inputs(root: Path, paths: tuple[bytes, ...], *, materializes: bool = False) -> str:
    """Hash the live attribute files; absent ones fall back to the sealed index."""
    digest = hashlib.sha256()
    prefix = os.fsencode(root) + b"/"
    for path in paths:
        name = prefix + path
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                continue
            raise
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            os.close(fd)
            if stat.S_ISDIR(before.st_mode):
                continue
            raise LgitError(f"rebase cannot use non-regular attribute file {os.fsdecode(path)!r}")
        with os.fdopen(fd, "rb") as file:
            stamp = path_stamp(before)
            for attempt in range(2 if materializes else 1):
                value = (
                    hashlib.sha256(file.read(65_537)) if stamp[3] <= 65_536 else hashlib.file_digest(file, "sha256")
                ).digest()
                closed, named = path_stamp(os.fstat(file.fileno())), path_stamp(os.lstat(name))
                if stamp == closed == named:
                    break
                if attempt == 0 and materializes and closed == named and stamp[:4] == closed[:4]:
                    stamp = named
                    file.seek(0)
                    continue
                raise LgitError(f"attributes changed during capture: {os.fsdecode(path)!r}")
        digest.update(path)
        digest.update(b"\0")
        digest.update(value)
    return digest.hexdigest()


def _attribute_files(paths: Iterable[bytes]) -> tuple[bytes, ...]:
    directories: set[bytes] = set()
    for path in paths:
        parent = path.rpartition(b"/")[0]
        while parent and parent not in directories:
            directories.add(parent)
            parent = parent.rpartition(b"/")[0]
    return (b".gitattributes", *(d + b"/.gitattributes" for d in sorted(directories)))


def _staged_paths(root: Path, head: str, index: Path) -> dict[bytes, Entry | None]:
    fields = iter(
        rows(
            git(
                root,
                "diff-index",
                "--cached",
                "--raw",
                "--no-abbrev",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                "-z",
                head,
                index=index,
            ).stdout
        )
    )
    staged: dict[bytes, Entry | None] = {}
    for meta, path in zip(fields, fields, strict=True):
        old_mode, mode, _, oid, _ = meta[1:].split()
        if old_mode == b"160000" or mode == b"160000":
            raise LgitError("rebase does not support trees containing submodules")
        staged[path] = (mode.decode("ascii"), oid.decode("ascii")) if mode != b"000000" else None
    return staged


def _layout_identity(layout: dict[str, Any]) -> dict[str, list[int]]:
    result = {}
    for key in ("root", "git_dir", "common_dir"):
        info = os.stat(layout[key])
        result[key] = [info.st_dev, info.st_ino]
    return result


def _capture(
    root: Path,
    *,
    objects: Path | None = None,
    ignore_locks: frozenset[Path] = frozenset(),
    baseline: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bytes | None, dict[bytes, Entry | None], dict[bytes, Entry | None], Entries]:
    with profile.section("rebase.workspace.source_policy"):
        layout = _layout(root)
        if root != Path(layout["root"]):
            raise LgitError("workspace root does not match the checkout identity")
        head = _head(root)
        _require_idle(layout, head["ref"], ignore_locks)
        config, pins = _settings(root, layout)
        identity = _layout_identity(layout)
        managed = _managed_checkout(root, config)
    snapshot: dict[str, Any] = {
        "layout": layout,
        "identity": identity,
        "head": head,
        "policy": pins,
        "managed_checkout": managed.identity() if managed else None,
    }

    def require_same() -> None:
        if baseline is not None and any(baseline.get(key) != value for key, value in snapshot.items()):
            raise LgitError("the workspace changed since capture")

    require_same()
    algorithm = layout["object_format"]
    with _shadow_index(layout) as (shadow, raw, timestamp):
        snapshot["index_sha256"] = hashlib.sha256(raw).hexdigest() if raw is not None else None
        require_same()
        with profile.section("rebase.workspace.source_inventory"):
            index, stats = index_stat(root, index=shadow)
            others = _untracked(root)
            managed_dirty = managed.tracked_changes(stats) if managed else None
            maybe_dirty = _possibly_dirty(root, index, stats, timestamp, managed_dirty=managed_dirty)
            staged = _staged_paths(root, head["oid"], shadow) if baseline is None else {}
        attribute_files = _attribute_files(index)
        with profile.section("rebase.workspace.source_attributes"):
            snapshot["attrs_sha256"] = _attribute_inputs(root, attribute_files, materializes=managed is not None)
            require_same()
            protected_stamps: dict[str, list[int]] = {}
            proofs: dict[str, list[int]] = {}
            captured_stamps: dict[bytes, list[int]] = {}
            focus: Iterable[bytes]
            known_protected = set()
            if baseline is None:
                focus = index.keys()
            else:
                protected_stamps = baseline["protected_stamps"]
                proofs = baseline["protected_proofs"]
                changed = maybe_dirty | set(map(_decode, baseline["dirty"])) | set(map(_decode, baseline["raw"]))
                focus = changed
                # Hydrated/encoded bytes cannot be recreated. Their exact
                # path identity, mode, size, mtime and ctime must still match.
                for name, stamp in protected_stamps.items():
                    path = _decode(name)
                    if _path_stamp(root, path) != stamp:
                        raise LgitError("protected workspace bytes changed since capture")
                    captured_stamps[path] = stamp
                for path in tuple(changed):
                    name = _encode(path)
                    if name not in baseline["protected"]:
                        continue
                    wanted = proofs.get(name) or protected_stamps.get(name)
                    if wanted is not None and (managed_dirty is None or path not in managed_dirty):
                        observed = captured_stamps.get(path) or _path_stamp(root, path)
                        if observed == wanted:
                            captured_stamps[path] = observed
                            changed.remove(path)
                            continue
                    known_protected.add(path)
            attrs = read_attrs(root, focus, index=shadow)
            cached = read_attrs(root, focus, cached=True, index=shadow)
            protected = {path for path, a in attrs.items() if _restricted(a) or _restricted(cached[path])}
            if baseline is not None and protected != known_protected:
                raise LgitError("workspace conversion policy changed since capture")
        with profile.section("rebase.workspace.source_bytes"):
            dirty, raw_overrides = {}, {}
            protected_reads = {}
            for path in protected:
                try:
                    stamp = _path_stamp(root, path)
                except (FileNotFoundError, NotADirectoryError) as exc:
                    raise _conversion_error(path) from exc
                protected_reads[path] = stamp

            rules: dict[PathAttrs, TextPolicy | None] = {}
            text = {}
            for path in focus - protected:
                if index[path][0] == "120000":
                    continue
                a = attrs[path]
                if a not in rules:
                    rules[a] = text_policy(a, config)
                if (rule := rules[a]) is not None:
                    text[path] = rule
            size_paths = (
                {path for path, rule in text.items() if path not in maybe_dirty and not rule.crlf}
                if baseline is None
                else set()
            )
            sizes = object_sizes(root, "blob", (index[path][1] for path in size_paths | protected_reads.keys()))
            pointers = {}
            pointer_oids = {
                index[path][1]
                for path in protected_reads
                if _lfs_policy(attrs[path])
                and sizes[index[path][1]] <= 1024
                and (path in maybe_dirty or _checkout_policy(attrs[path]) != _checkout_policy(cached[path]))
            }
            if pointer_oids:
                with object_reader(root, "blob") as read:
                    pointers = {oid: _LFS_POINTER.fullmatch(read(oid)) for oid in pointer_oids}
            for path, stamp in protected_reads.items():
                mode, oid = index[path]
                key = _encode(path)
                a = attrs[path]
                builtin = a.ident == b"set" or a.encoding != b"unspecified"
                needs_check = path in maybe_dirty or _checkout_policy(a) != _checkout_policy(cached[path])
                passthrough = False
                if needs_check or (a.protected() and not builtin and sizes[oid] == stamp[3]):
                    pointer = pointers.get(oid) if _lfs_policy(a) else None
                    digests: dict[bytes, bytes] = {}
                    found = capture_paths(
                        root,
                        {path: index[path]},
                        algorithm,
                        sha256=digests if pointer else None,
                        stamps=captured_stamps,
                        materializes=managed is not None,
                    ).get(path)
                    if found != (mode, oid):
                        if found is None or found[0] != mode:
                            raise _conversion_error(path)
                        stamp = captured_stamps[path]
                        if needs_check:
                            verified_lfs = (
                                pointer is not None and digests.get(path) == pointer[1] and stamp[3] == int(pointer[2])
                            )
                            verified_builtin = builtin and found[1] == _builtin_checkout_oid(layout, a, config, oid)
                            if not verified_lfs and not verified_builtin:
                                raise _conversion_error(path)
                        passthrough = a.protected() or needs_check
                    elif builtin:
                        passthrough = True
                    stamp = captured_stamps[path]
                elif a.protected():
                    passthrough = True
                if baseline is None:
                    if passthrough:
                        protected_stamps[key] = stamp
                    elif needs_check:
                        proofs[key] = stamp
                elif passthrough != (key in protected_stamps):
                    raise _conversion_error(path)

            to_read = (
                focus
                if baseline is not None
                else maybe_dirty
                | {
                    path
                    for path, rule in text.items()
                    if path not in maybe_dirty and (rule.crlf or stats[path].size != sizes[index[path][1]])
                }
            )
            plain = to_read - protected - text.keys()
            captured = capture_paths(
                root,
                {path: index[path] for path in plain},
                algorithm,
                objects,
                stamps=captured_stamps,
                materializes=managed is not None,
            )
            for path in plain:
                if (after := captured.get(path)) != index[path]:
                    if _checkout_policy(attrs[path]) != _checkout_policy(cached[path]):
                        raise _conversion_error(path)
                    dirty[path] = after
            for path in to_read & text.keys():
                before = index[path]
                data: dict[bytes, bytes] = {}
                after = capture_paths(
                    root,
                    {path: before},
                    algorithm,
                    content=data,
                    stamps=captured_stamps,
                    materializes=managed is not None,
                ).get(path)
                if after is None:
                    dirty[path] = None
                    continue
                rule, raw_bytes = text[path], data[path]
                if after[0] == "120000":
                    if objects is not None and after[1] != before[1]:
                        store_bytes(raw_bytes, algorithm, objects, known_oid=after[1])
                    if after != before:
                        dirty[path] = after
                    continue
                logical = rule.clean(raw_bytes)
                logical_entry = after
                if logical is not raw_bytes:
                    oid = store_bytes(logical, algorithm, None)
                    legacy = rule.automatic and (
                        after[1] == before[1]
                        or (
                            oid != before[1]
                            and before[0] != "120000"
                            and rule.keeps_legacy(_indexed_blob(root, before[1]))
                        )
                    )
                    if legacy:
                        logical = raw_bytes
                    else:
                        logical_entry = (after[0], oid)
                needs_raw = rule.checkout(logical) != raw_bytes
                if (logical_entry != before or needs_raw) and _checkout_policy(attrs[path]) != _checkout_policy(
                    cached[path]
                ):
                    raise _conversion_error(path)
                if logical_entry != before:
                    dirty[path] = logical_entry
                if objects is not None and logical_entry[1] != before[1]:
                    store_bytes(logical, algorithm, objects, known_oid=logical_entry[1])
                if needs_raw:
                    raw_overrides[path] = after
                    if objects is not None and after[1] not in (before[1], logical_entry[1]):
                        store_bytes(raw_bytes, algorithm, objects, known_oid=after[1])
            untracked = capture_paths(
                root,
                others,
                algorithm,
                objects,
                stamps=captured_stamps,
                materializes=managed is not None,
            )
            if untracked.keys() != others.keys():
                raise LgitError("the untracked workspace inventory changed during capture")
        if baseline is not None:
            with profile.section("rebase.workspace.source_race_check"):
                latest = _managed_checkout(root, config) if managed is not None else None
                latest_dirty = latest.tracked_changes(stats) if latest else None
                if (
                    _head(root) != head
                    or _index_bytes(layout) != raw
                    or _untracked(root) != others
                    or _settings(root, layout)[1] != pins
                    or _layout(root) != layout
                    or _layout_identity(layout) != identity
                    or _attribute_inputs(root, attribute_files, materializes=managed is not None)
                    != snapshot["attrs_sha256"]
                    or (latest.identity() if latest else None) != snapshot["managed_checkout"]
                    or latest_dirty != managed_dirty
                    or _possibly_dirty(
                        root,
                        index,
                        stats,
                        timestamp,
                        managed_dirty=latest_dirty,
                        expect_missing={path for path, entry in dirty.items() if entry is None} or None,
                    )
                    != maybe_dirty
                    or any(_path_stamp(root, path) != stamp for path, stamp in captured_stamps.items())
                ):
                    raise LgitError("the workspace changed during capture; retry with a fresh plan")
        elif _attribute_inputs(root, attribute_files, materializes=managed is not None) != snapshot["attrs_sha256"]:
            raise LgitError("the workspace attributes changed during capture; retry with a fresh plan")

    _require_idle(layout, head["ref"], ignore_locks)
    snapshot.update(
        dirty={_encode(path): list(entry) if entry is not None else None for path, entry in dirty.items()},
        raw=_entries(raw_overrides),
        protected={
            _encode(path): [*index[path], *map(os.fsdecode, _checkout_policy(attrs[path]))] for path in protected
        }
        if baseline is None
        else baseline["protected"],
        protected_stamps=protected_stamps,
        protected_proofs=proofs,
        untracked=_entries(untracked),
    )
    return snapshot, raw, staged, dirty, untracked


def _isolation(root: Path) -> str:
    setting = os.environ.get("LGIT_REBASE_ISOLATION", "auto")
    if setting not in ("auto", "ovnfs", "independent"):
        raise LgitError("LGIT_REBASE_ISOLATION must be auto, ovnfs, or independent")
    if setting == "auto":
        mount = os.environ.get("OVNFS_MOUNT")
        return "ovnfs" if mount and root.is_relative_to(Path(mount).resolve()) else "independent"
    return setting


def _provider(root: Path, argv: list[str], *args: str) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run([*argv, *args], cwd=root, env=git_env(), capture_output=True)
    except OSError as exc:
        raise LgitError(f"could not invoke workspace provider: {exc}") from exc


def workspace_path(state_dir: Path) -> Path:
    return Path(_read(state_dir / "workspace.json")["work"])


def _create_checkout(root: Path, state_dir: Path) -> Path:
    journal = state_dir / "workspace.json"
    if journal.exists():
        raise LgitError("workspace acquisition already started; abort that transaction before retrying")
    name = f"lgit-rebase-{secrets.token_hex(16)}"
    provider = _isolation(root)
    ownership: dict[str, Any] = {"version": 1, "root": str(root), "name": name, "provider": provider}
    if provider == "ovnfs":
        argv = _provider_argv()
        if not argv:
            raise LgitError("ovnfs isolation was selected, but ovnfs is not on PATH")
        ownership["argv"] = argv
        write_json(journal, ownership)
        # Clone the existing provider generation; a provider checkout of --rev
        # could run the live repo's filters before Git configuration is isolated.
        created = _provider(root, argv, "new", "--name", name, str(root))
        if created.returncode:
            raise LgitError(f"ovnfs isolation failed: {created.stderr.decode(errors='replace').strip()}")
        container = Path(os.fsdecode(created.stdout.removesuffix(b"\n")))
        if not container.is_absolute() or not container.is_dir():
            raise LgitError("ovnfs did not return an owned checkout directory")
        container = container.resolve()
        if container == root or container.name != name:
            raise LgitError("ovnfs did not return this transaction's distinct checkout directory")
        # The managed view may retain ignored builds and its own Git metadata.
        # Use an empty child for detached replay, never modify those inherited paths.
        work = container / (name + "-repo")
    else:
        data = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state").resolve()
        parent = data / "llm-git" / "rebase-workspaces"
        if parent.is_relative_to(root):
            raise LgitError("the rebase workspace store must be outside the live worktree; set XDG_STATE_HOME")
        parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        work = parent / name
    if work != work.resolve() or work.is_relative_to(root):
        raise LgitError("the transaction-owned checkout must be outside the live worktree, at a non-symlink path")
    ownership["work"] = str(work)
    write_json(journal, ownership)
    work.mkdir(mode=0o700)
    info = work.stat()
    ownership["identity"] = [info.st_dev, info.st_ino]
    write_json(journal, ownership)
    return work


def _private_config(
    root: Path, work: Path, layout: dict[str, Any], config: dict[str, list[str]], *, gpg_sign: bool
) -> None:
    local = {
        "core.worktree": str(work),
        "core.bare": "false",
        "core.autocrlf": config.get("core.autocrlf", ["false"])[-1],
        "core.eol": config.get("core.eol", ["native"])[-1],
        "core.filemode": "true",
        "core.symlinks": "true",
        "core.hookspath": os.devnull,
        "core.attributesfile": str(work / ".git" / "lgit-attributes"),
        "rebase.autostash": "false",
        "rebase.updaterefs": "false",
        "core.splitindex": "false",
        "gc.auto": "0",
        "maintenance.auto": "false",
    }
    for key, values in config.items():
        if key in ("user.name", "user.email", "user.signingkey", "commit.gpgsign") or key.startswith("gpg."):
            local[key] = values[-1]
        elif key.startswith("filter.") and key.rsplit(".", 1)[1] in ("required", "process", "smudge", "clean"):
            # Also neutralize inherited drivers in user-initiated inspection
            # of the handed-off checkout, outside our sanitized Git environment.
            name = key.rsplit(".", 1)[0]
            local.update({f"{name}.{setting}": "" for setting in ("process", "smudge", "clean")})
            local[f"{name}.required"] = "false"
    if gpg_sign:
        local["commit.gpgsign"] = "true"
    for key, value in local.items():
        git(work, "config", "--local", key, value)
    attr = work / ".git" / "lgit-attributes"
    with attr.open("wb") as file:
        for variable in ("GIT_ATTR_SYSTEM", "GIT_ATTR_GLOBAL"):
            path = os.fsdecode(git(root, "var", variable, allow=(0, 1, 129)).stdout.removesuffix(b"\n"))
            if path:
                source = Path(path)
                if not source.is_absolute():
                    source = root / source
                try:
                    data = source.read_bytes()
                except FileNotFoundError:
                    continue
                file.write(data)
                if not data.endswith(b"\n"):
                    file.write(b"\n")
    for name in ("attributes", "exclude"):
        source = Path(layout["common_dir"]) / "info" / name
        if source.is_file():
            shutil.copyfile(source, work / ".git" / "info" / name)


def _tree_id(root: Path, revision: str) -> str:
    return one(root, "rev-parse", "--verify", f"{revision}^{{tree}}")


def _tree_changes(root: Path, before: str, after: str) -> dict[bytes, bytes]:
    if before == after:
        return {}
    fields = iter(
        rows(
            git(
                root,
                "diff-tree",
                "--no-commit-id",
                "-r",
                "--raw",
                "-z",
                "--no-renames",
                "--ignore-submodules=none",
                before,
                after,
                "--",
            ).stdout
        )
    )
    result = {}
    for meta, path in zip(fields, fields, strict=True):
        old_mode, new_mode, _, _, status = meta[1:].split()
        if old_mode == b"160000" or new_mode == b"160000":
            raise LgitError("rebase does not support trees containing submodules")
        result[path] = status
    return result


def _attr_file(path: bytes) -> bool:
    return path.rsplit(b"/", 1)[-1] == b".gitattributes"


def _check_lfs_endpoints(
    work: Path,
    before: str,
    after: str,
    paths: set[bytes],
    old: dict[bytes, PathAttrs],
    new: dict[bytes, PathAttrs],
) -> None:
    left = tree_entries(work, before, paths=paths)
    right = tree_entries(work, after, paths=paths)
    sizes = object_sizes(work, "blob", (entry[1] for tree in (left, right) for entry in tree.values()))
    pointers: dict[str, bool] = {}
    with object_reader(work, "blob") as read:
        for path in sorted(paths):
            for entries, attrs in ((left, old), (right, new)):
                if path not in entries:
                    continue
                mode, oid = entries[path]
                if mode not in ("100644", "100755") or (_restricted(attrs[path]) and not _lfs_policy(attrs[path])):
                    raise _conversion_error(path)
                if oid not in pointers:
                    pointers[oid] = sizes[oid] <= 1024 and _LFS_POINTER.fullmatch(read(oid)) is not None
                if not pointers[oid]:
                    raise _conversion_error(path)


def _check_conversion_transition(
    work: Path, before: str, after: str, *, changes: dict[bytes, bytes] | None = None
) -> set[bytes]:
    if changes is None:
        changes = _tree_changes(work, before, after)
    if not changes:
        return set()
    attr_files = [p for p in changes if _attr_file(p)]
    paths = set(changes)
    if attr_files:
        parents = {path.rpartition(b"/")[0] for path in attr_files}
        scope = tuple(parent + b"/" for parent in parents if parent)
        inventory = tree_entries(work, before).keys() | tree_entries(work, after).keys()
        paths = paths | {path for path in inventory if b"" in parents or path.startswith(scope)}
    new = read_attrs(work, paths, source=after)
    old = read_attrs(work, paths, source=before) if attr_files else new
    lfs = set()
    for path in sorted(paths):
        a, b = old[path], new[path]
        if (_restricted(a) or _restricted(b)) and (path in changes or _checkout_policy(a) != _checkout_policy(b)):
            if not (_lfs_policy(a) or _lfs_policy(b)):
                raise _conversion_error(path)
            lfs.add(path)
    if lfs:
        _check_lfs_endpoints(work, before, after, lfs, old, new)
    return {path for path, status in changes.items() if status == b"A"}


def _check_added_case_paths(work: Path, tree: str, added: set[bytes]) -> None:
    def fold(component: bytes) -> str:
        return unicodedata.normalize("NFC", os.fsdecode(component)).casefold()

    interested: dict[bytes, set[str]] = {}
    for path in added:
        while path:
            parent, _, leaf = path.rpartition(b"/")
            interested.setdefault(parent, set()).add(fold(leaf))
            path = parent
    if not interested:
        return
    # Walk only affected directories, reading their immediate siblings in one
    # cat-file session. Raw trees preserve literal newline and non-UTF-8 names.
    oid_size = len(tree) // 2
    pending = [(b"", tree)]
    with object_reader(work, "tree") as read:
        while pending:
            parent, oid = pending.pop()
            prefix = parent + b"/" if parent else b""
            wanted = interested[parent]
            spellings: dict[str, bytes] = {}
            data = read(oid)
            pos = 0
            while pos < len(data):
                name_start = data.index(b" ", pos) + 1
                end = data.index(b"\0", name_start)
                name = data[name_start:end]
                pos = end + 1 + oid_size
                key = fold(name)
                if key not in wanted:
                    continue
                path = prefix + name
                if key in spellings:
                    first, second = os.fsdecode(spellings[key]), os.fsdecode(path)
                    raise WorkspaceBlocked(f"case-insensitive checkout cannot preserve both {first!r} and {second!r}")
                spellings[key] = path
                if path in interested:
                    pending.append((path, data[end + 1 : pos].hex()))


def _private_policy(work: Path) -> dict[str, str | None]:
    admin = work / ".git"
    files = (
        "lgit-private",
        "config",
        "config.worktree",
        "lgit-attributes",
        "info/attributes",
        "info/exclude",
        "info/grafts",
        "shallow",
        "objects/info/alternates",
    )
    return {
        path: hashlib.sha256(file.read_bytes()).hexdigest() if (file := admin / path).is_file() else None
        for path in files
    }


def _check_replay_transition(work: Path, before: str, after: str, *, fold: bool) -> None:
    added = _check_conversion_transition(work, before, after)
    if added and fold:
        _check_added_case_paths(work, after, added)


def check_workspace_replay(
    work: Path, state_dir: Path, *, current: bool = False, candidate_tree: str | None = None
) -> None:
    """Check the transaction's private Git policy and new candidate tree delta."""
    journal = state_dir / "workspace.json"
    if not journal.exists():
        return
    ownership = _read(journal)
    info = work.stat()
    if (
        work != Path(ownership["work"])
        or [info.st_dev, info.st_ino] != ownership["identity"]
        or (work / ".git").is_symlink()
        or _private_policy(work) != ownership.get("private_git_policy")
    ):
        raise WorkspaceBlocked("the private Git config or attributes changed during replay")
    if current:
        receipt = state_dir / "checked-conversions.json"
        before = _read(receipt)["tree"] if receipt.exists() else ownership["conversion_start_tree"]
        after = candidate_tree or _tree_id(work, "HEAD")
        if before != after:
            _check_replay_transition(work, before, after, fold=ownership["case_folding_checkout"])
            write_json(receipt, {"tree": after})


def _blank_checkout(work: Path, ownership: dict[str, Any]) -> dict[Path, list[int]]:
    """Seal the worktree and Git administration, excluding the immutable object pool."""
    changed = LgitError("the transaction-owned private checkout changed before initial checkout")
    root = work.lstat()
    if work != work.resolve() or not stat.S_ISDIR(root.st_mode) or [root.st_dev, root.st_ino] != ownership["identity"]:
        raise changed
    admin = work / ".git"
    with os.scandir(work) as children:
        if any(child.name != ".git" for child in children):
            raise changed
    if not stat.S_ISDIR(admin.lstat().st_mode) or os.path.lexists(admin / "index"):
        raise changed

    objects = admin / "objects"
    pack = objects / "pack"
    result = {work: path_stamp(root)}
    pending = [admin]
    while pending:
        path = pending.pop()
        info = path.lstat()
        if stat.S_ISREG(info.st_mode):
            result[path] = path_stamp(info)
        elif stat.S_ISDIR(info.st_mode):
            if path in (objects, pack):
                # Promotion can add packs and loose buckets; keep the store and
                # its pack directory identities, but pin all alternate files.
                result[path] = path_stamp(info)[:3]
                if path == objects:
                    pending.extend((objects / "info", pack))
            else:
                result[path] = path_stamp(info)
                pending.extend(path.iterdir())
        else:
            raise changed
    return result


def create_workspace(
    root: Path,
    state_dir: Path,
    plan: Plan,
    *,
    gpg_sign: bool = False,
    initial_checkout: Callable[[Path, Callable[[str], None], Callable[[], None]], str | None] | None = None,
) -> Path:
    guard_git_environment()
    root = root.resolve()
    layout = _layout(root)
    head = _head(root)
    if head["oid"] != plan.source:
        raise LgitError("source HEAD changed after planning; no replay was started")
    _require_idle(layout, head["ref"])
    config, pins = _settings(root, layout)
    with profile.section("rebase.workspace.acquire"):
        work = _create_checkout(root, state_dir)
        git(work, "init", "--quiet", "--template=", f"--object-format={layout['object_format']}", private=True)
        (work / ".git" / "lgit-private").touch()
        (work / ".git" / "info").mkdir(exist_ok=True)
        _private_config(root, work, layout, config, gpg_sign=gpg_sign)
    private = _layout(work)
    if private["root"] != str(work) or private["git_dir"] != str(work / ".git"):
        raise LgitError("isolated Git metadata does not match the transaction-owned checkout")
    private_config, _ = _settings(work, private)
    source_case = git(root, "config", "--bool", "--get", "core.ignorecase", allow=(0, 1)).stdout == b"true\n"
    fold = source_case or private_config.get("core.ignorecase", ["false"])[-1].lower() in ("true", "yes", "on", "1")
    objects = work / ".git" / "objects"
    source_objects = Path(layout["common_dir"]) / "objects"
    journal = state_dir / "workspace.json"
    acquisition = journal.read_bytes()
    ownership = json.loads(acquisition)
    with profile.section("rebase.workspace.seed"):
        seeded = False
        if _isolation(root) == "ovnfs":
            # The provider snapshot may already own immutable packs on the
            # child's volume without reaching across the mount.
            try:
                container = _layout(work.parent)
            except GitError:
                pass
            else:
                seeded = seed_objects(
                    Path(container["common_dir"]) / "objects", objects, pin_dir=state_dir / "pinned-objects"
                )
        if not seeded:
            seeded = seed_objects(source_objects, objects, pin_dir=state_dir / "pinned-objects")
    private_policy = _private_policy(work)
    blank = _blank_checkout(work, ownership) if initial_checkout is not None else None
    with profile.section("rebase.workspace.capture"):
        expected, raw, staged, working, untracked = _capture(root, objects=objects)
    if expected["head"] != head or expected["policy"] != pins or expected["layout"] != layout:
        raise LgitError("source HEAD or Git policy changed during workspace capture; no replay was started")
    # The source pack includes staged blobs not found in its history. No user
    # stash/ref/index is created to hold them, and SHA-256 repositories work too.
    wanted = {plan.source, plan.cut, plan.target}
    local = present_objects(root, wanted, commits=True)
    staged_oids = {entry[1] for entry in staged.values() if entry is not None}
    # A successful full seed owns the whole current namespace. If the provider's
    # revision view missed an independently fetched pin, acquire that graph.
    known = present_objects(work, local, commits=True) if seeded else set()
    missing = local - known
    missing_blobs = staged_oids - present_objects(work, staged_oids)
    if missing or missing_blobs:
        import_objects(root, work, (*sorted(missing), *sorted(missing_blobs), *(f"^{oid}" for oid in sorted(known))))
    wanted -= local
    known = set(local)
    for source_path in plan.object_sources:
        if not wanted:
            break
        source = Path(source_path)
        available = present_objects(source, wanted, commits=True)
        if available:
            common = present_objects(source, known, commits=True)
            import_objects(source, work, [*sorted(available), *(f"^{oid}" for oid in sorted(common))])
            wanted -= available
            known.update(available)
    if wanted:
        raise LgitError(f"pinned rebase object(s) not available for isolation: {', '.join(sorted(wanted))}")
    with profile.section("rebase.workspace.trees"):
        source_tree, target_tree = (_tree_id(work, commit) for commit in (plan.source, plan.target))
        cut_tree = {plan.source: source_tree, plan.target: target_tree}.get(plan.cut) or _tree_id(work, plan.cut)
        original = tree_entries(work, source_tree)
        _check_case_paths(original, fold=fold)
        for tree in dict.fromkeys((cut_tree, target_tree)):
            changes = _tree_changes(work, source_tree, tree)
            if tree == target_tree:
                _check_conversion_transition(work, source_tree, tree, changes=changes)
            if fold and (added := {path for path, status in changes.items() if status == b"A"}):
                _check_added_case_paths(work, tree, added)
        policies = read_attrs(root, original, source=plan.source)
        if read_attrs(work, original, source=plan.source) != policies:
            raise WorkspaceBlocked("the private checkout cannot reproduce the live Git attribute policy")
        index_tree = write_tree(work, staged, state_dir, base=source_tree)
        _check_conversion_transition(work, source_tree, index_tree)
        raw_files = _paths(expected["raw"])
        trees = {
            "source": plan.source,
            "cut": plan.cut,
            "target": plan.target,
            "index": index_tree,
            "tracked-worktree": write_tree(work, working, state_dir, base=index_tree),
            "raw-worktree": write_tree(work, raw_files, state_dir),
            "untracked": write_tree(work, untracked, state_dir),
        }
    if _private_policy(work) != private_policy or (blank is not None and _blank_checkout(work, ownership) != blank):
        raise LgitError("the private Git config or checkout changed during workspace capture")
    git(
        work,
        "update-ref",
        "--stdin",
        data=b"".join(f"create refs/lgit/{key} {value}\n".encode() for key, value in trees.items()),
    )
    git(work, "update-ref", "--no-deref", "HEAD", plan.source)
    backup = state_dir / "source.index"
    if raw is not None:
        with backup.open("xb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
    write_json(
        state_dir / "snapshot.json",
        {
            "version": 1,
            "expected": expected,
            "anchors": trees,
            "dirty_counts": [len(staged), len(working.keys() | raw_files.keys()), len(untracked)],
            "case_folding_checkout": fold,
            "index_backup": str(backup) if raw is not None else None,
        },
    )
    tree, tip = source_tree, plan.source
    if initial_checkout is not None:
        seal = _blank_checkout(work, ownership)
        _require_idle(private, None)
        if _head(work) != {"oid": plan.source, "ref": None}:
            raise LgitError("private HEAD is not detached at the captured source")

        def guard() -> None:
            # HEAD and any ref backend metadata are in the seal. Recheck its
            # on-disk identity instead of consulting possibly changed Git config.
            error = "the transaction-owned private checkout changed during initial replay"
            try:
                same = (
                    _blank_checkout(work, ownership) == seal
                    and _private_policy(work) == private_policy
                    and journal.read_bytes() == acquisition
                )
            except OSError as exc:
                raise LgitError(error) from exc
            if not same:
                raise LgitError(error)

        approved_tree = target_tree
        checked = False

        def policy(candidate_tree: str) -> None:
            nonlocal approved_tree, checked
            guard()
            _check_replay_transition(work, approved_tree, candidate_tree, fold=fold)
            approved_tree = candidate_tree
            checked = True

        guard()
        try:
            with profile.section("rebase.workspace.object_replay"):
                candidate = initial_checkout(work, policy, guard)
        finally:
            guard()
        if candidate is not None:
            if len(candidate) != len(plan.source) or any(c not in "0123456789abcdef" for c in candidate):
                raise LgitError("object replay did not return an immutable commit OID")
            if not checked or candidate != one(work, "rev-parse", "--verify", f"{candidate}^{{commit}}"):
                raise LgitError("object replay did not return a checked commit")
            tree = _tree_id(work, candidate)
            if tree != approved_tree:
                raise LgitError("object replay returned a commit whose tree did not pass conversion and case checks")
            tip = candidate
    with profile.section("rebase.workspace.checkout"):
        if initial_checkout is None:
            git(work, "-c", "checkout.workers=4", "read-tree", "--reset", "-u", source_tree)
        else:
            checkout_initial(work, plan.source, tip, tree)
    if initial_checkout is not None and _head(work) != {"oid": tip, "ref": None}:
        raise LgitError("the private HEAD changed during initial checkout")
    if _private_policy(work) != private_policy:
        raise LgitError("the private Git config or attributes changed during initial checkout")
    write_json(
        journal,
        {
            **ownership,
            "case_folding_checkout": fold,
            "conversion_start_tree": tree,
            "private_git_policy": private_policy,
        },
    )
    try:
        with profile.section("rebase.workspace.acquire_guard"):
            same = _capture(root, baseline=expected)[0] == expected
    except LgitError, OSError:
        same = False
    if not same:
        raise LgitError("the source workspace changed during capture; no replay was started")
    return work


def source_unchanged(root: Path, state_dir: Path) -> bool:
    try:
        guard_git_environment()
        with profile.section("rebase.workspace.source_guard"):
            expected = _read(state_dir / "snapshot.json")["expected"]
            return _capture(root.resolve(), baseline=expected)[0] == expected
    except LgitError, OSError:
        return False


def _phase_path(state_dir: Path, phase: str) -> Path:
    if phase not in ("staged", "unstaged"):
        raise LgitError(f"unexpected rebase workspace overlay phase: {phase}")
    return state_dir / f"overlay-{phase}.json"


@contextmanager
def _overlay_index(work: Path, *, install: bool = False) -> Iterator[Path]:
    """Don't leave a real private index.lock when an overlay process is killed."""
    git_dir = work / ".git"
    live = git_dir / "index"
    lock = git_dir / "index.lock"
    if os.path.lexists(lock):
        raise WorkspaceBlocked(f"private index is locked: {lock}")
    before = _index_bytes({"git_dir": str(git_dir)})
    with tempfile.TemporaryDirectory(dir=git_dir, prefix="lgit-overlay-") as directory:
        index = Path(directory) / "index"
        if before is not None:
            index.write_bytes(before)
        yield index
        if install:
            if os.path.lexists(lock) or _index_bytes({"git_dir": str(git_dir)}) != before:
                raise WorkspaceBlocked("private index was changed while restoring the overlay")
            with index.open("rb") as file:
                os.fsync(file.fileno())
            index.replace(live)


def _overlay_tree(work: Path) -> str:
    with _overlay_index(work) as index:
        return one(work, "write-tree", index=index)


def _materialize(work: Path, tree: str, *, repair: bool = False) -> None:
    with _overlay_index(work, install=True) as index:
        git(work, "read-tree", "--reset", "-u", tree, index=index)
        if repair:
            git(work, "checkout-index", "--all", "--force", index=index)


def _untracked_collision(path: bytes, occupied: list[bytes], exact: set[bytes]) -> bool:
    if path in exact:
        return True
    parent, _, _ = path.rpartition(b"/")
    while parent:
        if parent in exact:
            return True
        parent, _, _ = parent.rpartition(b"/")
    prefix = path + b"/"
    pos = bisect_left(occupied, prefix)
    return pos < len(occupied) and occupied[pos].startswith(prefix)


def _checkout_extra(work: Path, state_dir: Path, output: Path, entries: Entries) -> None:
    """Write literal blobs, never converting raw overlays or untracked data."""
    if not entries:
        return
    tree = write_tree(work, entries, state_dir)
    algorithm = one(work, "rev-parse", "--show-object-format")
    with _conversion_checkout(work / ".git" / "objects", algorithm, parent=state_dir) as scratch:
        git(scratch, "read-tree", tree, private=True)
        git(scratch, "checkout-index", "--all", "--force", f"--prefix={output}/", private=True)


def _recovery_paths(root: Path) -> Entries:
    entries: Entries = {}
    raw = os.fsencode(root)
    for directory, dirs, files in os.walk(raw):
        for name in dirs[:]:
            if os.path.islink(os.path.join(directory, name)):
                dirs.remove(name)
                files.append(name)
        for name in files:
            entries[os.path.relpath(os.path.join(directory, name), raw)] = ("", "")
    return entries


def _relocate_untracked(
    work: Path,
    state_dir: Path,
    expected: dict[str, Any],
    staged: str,
    tracked: Entries,
    *,
    fold: bool,
) -> Entries:
    untracked = _paths(expected["untracked"])
    if not untracked:
        return untracked

    def spelling(path: bytes) -> bytes:
        # A case-folding checkout stores every spelling of a path at one location.
        return os.fsencode(unicodedata.normalize("NFC", os.fsdecode(path)).casefold()) if fold else path

    staged_paths = {spelling(path) for path in tree_entries(work, staged)}
    exact = {spelling(path) for path in tracked}
    occupied = sorted(exact)

    def collides(path: bytes) -> bool:
        key = spelling(path)
        return key in staged_paths or _untracked_collision(key, occupied, exact)

    collisions = {path: entry for path, entry in untracked.items() if collides(path)}
    if not collisions:
        return untracked
    preserved = {path: entry for path, entry in untracked.items() if path not in collisions}
    recovery = state_dir / "untracked-recovery"
    marker = state_dir / "untracked-recovery-ready.json"
    if not marker.exists():
        recovery.mkdir(mode=0o700, exist_ok=True)
        _checkout_extra(work, state_dir, recovery, collisions)
        write_json(marker, _entries(collisions))
    paths = _recovery_paths(recovery)
    replacements = capture_paths(recovery, paths, expected["layout"]["object_format"])
    exact.update(map(spelling, preserved))
    occupied = sorted(exact)
    if Counter(replacements.values()) != Counter(collisions.values()) or any(map(collides, replacements)):
        names = ", ".join(repr(os.fsdecode(p)) for p in collisions)
        raise WorkspaceBlocked(
            f"untracked file collision: {names}. Rename the recovery file(s) within {shlex.quote(str(recovery))} "
            "to unused paths relative to the checkout, preserving their bytes and modes, then continue."
        )
    return preserved | replacements


def _verify_prepared_files(
    work: Path,
    algorithm: str,
    tracked: Entries,
    staged: Entries,
    untracked: Entries,
    raw: Entries,
    *,
    proof: tuple[bytes, str] | None = None,
) -> bool:
    with profile.section("rebase.workspace.prepared_files"):
        return _matches_files(
            work, work, algorithm, tracked, staged, untracked, raw, strict_untracked=True, proof=proof
        )


def _matches_files(
    checkout: Path,
    objects: Path,
    algorithm: str,
    tracked: Entries,
    staged: Entries,
    untracked: Entries,
    raw: Entries,
    *,
    strict_untracked: bool,
    passthrough: dict[str, list[int]] | None = None,
    proof: tuple[bytes, str] | None = None,
) -> bool:
    layout = {"git_dir": one(checkout, "rev-parse", "--absolute-git-dir")}
    with _shadow_index(layout) as (shadow, original, timestamp):
        index, stats = index_stat(checkout, index=shadow)
    if index != staged:
        return False
    candidates = (
        _possibly_dirty(checkout, index, stats, timestamp)
        | untracked.keys()
        | raw.keys()
        | (tracked.keys() - index.keys())
        | {path for path, entry in index.items() if tracked.get(path) != entry}
    )
    attribute_files: tuple[bytes, ...] = ()
    sealed_attributes = None
    if proof is not None and original == proof[0]:
        attribute_files = _attribute_files(tracked)
        sealed_attributes = proof[1]
    same_attributes = (
        sealed_attributes is not None and _attribute_inputs(checkout, attribute_files) == sealed_attributes
    )
    attrs = read_attrs(checkout, tracked.keys() & candidates if same_attributes else tracked)
    config, _ = _read_config(checkout) if attrs else ({}, b"")
    profiles: dict[PathAttrs, TextPolicy | None] = {}
    rules = {}
    for path, a in attrs.items():
        if a.encoding not in (b"unspecified", b"unset") or tracked[path][0] == "120000":
            continue
        if a not in profiles:
            profiles[a] = text_policy(a, config)
        if (rule := profiles[a]) is not None:
            rules[path] = rule
    sizes = object_sizes(objects, "blob", (tracked[path][1] for path in rules.keys() - candidates))
    candidates.update(
        path
        for path, rule in rules.items()
        if path not in candidates and (rule.crlf or stats[path].size != sizes[tracked[path][1]])
    )
    for name, stamp in (passthrough or {}).items():
        path = _decode(name)
        if _path_stamp(checkout, path) != stamp:
            return False
        candidates.discard(path)
    pins = {
        path: entry
        for path in candidates
        if (entry := raw.get(path) or untracked.get(path) or tracked.get(path)) is not None
    }
    crlf = {}
    for path in (candidates & tracked.keys()) - untracked.keys() - raw.keys():
        mode, oid = tracked[path]
        a, rule = attrs[path], rules.get(path)
        if mode == "120000":
            continue
        if a.ident == b"set" or a.encoding not in (b"unspecified", b"unset", b"set"):
            data = git(objects, "cat-file", "--filters", f"--path={os.fsdecode(path)}", oid).stdout
            pins[path] = (mode, store_bytes(data, algorithm, None))
        elif rule is not None and rule.crlf:
            crlf[path] = rule
    if crlf:
        with object_reader(objects, "blob") as read:
            for path, rule in crlf.items():
                mode, oid = tracked[path]
                data = rule.checkout(read(oid))
                pins[path] = (mode, store_bytes(data, algorithm, None))
    to_read = {path: pins.get(path, ("", "")) for path in candidates}
    if (
        capture_paths(checkout, to_read, algorithm) != pins
        or _index_bytes(layout) != original
        or (same_attributes and _attribute_inputs(checkout, attribute_files) != sealed_attributes)
    ):
        return False
    if not strict_untracked:
        return True
    # Every expected path was read above. Ignored files a check left are build output, not inventory.
    actual = rows(git(checkout, "ls-files", "--others", "--exclude-standard", "-z").stdout)
    return set(actual) <= untracked.keys() | (tracked.keys() - index.keys())


def _live_private_index(work: Path) -> Entries:
    return index_entries(git(work, "ls-files", "--stage", "-v", "-z").stdout)


def _require_overlay_rulings(work: Path, state_dir: Path) -> None:
    if not (state_dir / "model-ledger").is_dir():
        return
    from .rebase_oracle import check_ruling_index

    if failures := check_ruling_index(work, state_dir):
        raise WorkspaceBlocked("dirty overlay violates an accepted ruling: " + "; ".join(failures))


def _retained_raw(work: Path, snapshot: dict[str, Any], result: str, tracked: Entries) -> Entries:
    raw = _paths(snapshot["expected"]["raw"])
    if not raw:
        return raw
    anchors = snapshot["anchors"]
    original = anchors["tracked-worktree"]
    changed = _tree_changes(work, original, result)
    before = read_attrs(work, raw, source=original)
    after = read_attrs(work, raw)
    for path in raw:
        if path in changed or path not in tracked or _checkout_policy(before[path]) != _checkout_policy(after[path]):
            raise _conversion_error(path)
    return raw


def overlay(work: Path, state_dir: Path, phase: str, *, resume: bool) -> bool:
    """Apply one three-way layer; recover interrupted work and keep index stages on conflicts."""
    check_workspace_replay(work, state_dir)
    record = _phase_path(state_dir, phase)
    snapshot = _read(state_dir / "snapshot.json")
    expected = snapshot["expected"]
    anchors = snapshot["anchors"]
    algorithm = expected["layout"]["object_format"]
    fold = snapshot["case_folding_checkout"]
    existing = record.exists()
    if existing:
        progress = _read(record)
    else:
        head = one(work, "rev-parse", "HEAD")
        current = one(work, "rev-parse", "HEAD^{tree}")
        if phase == "staged":
            base, incoming = one(work, "rev-parse", f"{anchors['source']}^{{tree}}"), anchors["index"]
        else:
            staged = _read(_phase_path(state_dir, "staged"))
            if staged["state"] != "done" or staged["head"] != head:
                raise LgitError("staged overlay was not completed for this candidate")
            current, base, incoming = staged["result"], anchors["index"], anchors["tracked-worktree"]
        if _overlay_tree(work) != current or git(work, "ls-files", "--others", "--exclude-standard", "-z").stdout:
            raise WorkspaceBlocked("private checkout changed outside the overlay stop")
        if git(work, "diff", "--quiet", "--no-ext-diff", "--no-textconv", allow=(0, 1)).returncode:
            raise WorkspaceBlocked("private checkout has out-of-scope worktree changes before the overlay")
        result, conflicts = merge_trees(work, base, current, incoming)
        if fold:
            _check_case_paths(tree_entries(work, result), fold=True)
        _check_conversion_transition(work, current, result)
        progress = {
            "state": "installing",
            "head": head,
            "current": current,
            "result": result,
            "conflicts": [_encode(row) for row in conflicts],
        }
        # Pin trees written by merge-tree or index resolutions against maintenance.
        git(work, "update-ref", f"refs/lgit/overlay-{phase}", result)
        write_json(record, progress)
    if one(work, "rev-parse", "HEAD") != progress["head"]:
        raise WorkspaceBlocked("private candidate HEAD changed since overlay preparation")
    if progress["state"] == "done":
        return True
    if progress["state"] == "installing":
        if existing or progress["result"] != progress["current"]:
            _materialize(work, progress["result"], repair=existing)
        if progress["conflicts"]:
            zero = "0" * (64 if algorithm == "sha256" else 40)
            with _overlay_index(work, install=True) as index:
                install_stages(work, map(_decode, progress["conflicts"]), zero, index=index)
            progress["state"] = "conflict"
            write_json(record, progress)
            return False
        _require_overlay_rulings(work, state_dir)
        progress["state"] = "finalizing"
        write_json(record, progress)
        existing = False
    elif progress["state"] == "conflict":
        if not resume or git(work, "ls-files", "-u", "-z").stdout:
            return False
        if (
            git(work, "diff", "--quiet", "--no-ext-diff", "--no-textconv", allow=(0, 1)).returncode
            or git(work, "ls-files", "--others", "--exclude-standard", "-z").stdout
        ):
            raise WorkspaceBlocked(
                "stage the resolved overlay paths and remove any out-of-scope private changes before continuing"
            )
        resolved = _overlay_tree(work)
        changed = rows(
            git(
                work,
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "--no-renames",
                "-r",
                "-z",
                progress["result"],
                resolved,
            ).stdout
        )
        allowed = {_decode(row).split(b"\t", 1)[1] for row in progress["conflicts"]}
        if extra := set(changed) - allowed:
            # The controller may approve specific clean producer outputs at this
            # stop. Recheck those receipts against the resolved stage-zero blobs.
            receipts = state_dir / "resolutions" / f"{phase}.json"
            approved = _read(receipts) if receipts.exists() else {}
            entries = _live_private_index(work)
            for path in extra:
                receipt = approved.get(path.hex())
                if not receipt or (receipt["mode"], receipt["oid"]) != entries.get(path, (None, None)):
                    raise WorkspaceBlocked("private overlay resolution changed paths outside the recorded conflict")
        progress["result"] = resolved
        if fold:
            _check_case_paths(tree_entries(work, resolved), fold=True)
        _check_conversion_transition(work, progress["current"], resolved)
        _require_overlay_rulings(work, state_dir)
        git(work, "update-ref", f"refs/lgit/overlay-{phase}", progress["result"])
        progress["state"] = "finalizing"
        write_json(record, progress)
        existing = False
    # The journaled result consumed any resolved conflict index. Until then a failed
    # attempt keeps the stop receipt, so the next continue validates the index again.
    (state_dir / "stop.json").unlink(missing_ok=True)
    if phase == "unstaged":
        prepared_path = state_dir / "prepared.json"
        staged = _read(_phase_path(state_dir, "staged"))["result"]
        tracked = tree_entries(work, progress["result"])
        if "untracked" not in progress:
            untracked = _relocate_untracked(work, state_dir, expected, staged, tracked, fold=fold)
            # Recovery files can still be renamed only until this inventory is journaled.
            _check_case_paths(tracked.keys() | untracked.keys(), fold=fold)
            if existing:
                _materialize(work, progress["result"], repair=True)
            progress["untracked"] = _entries(untracked)
            write_json(record, progress)
        else:
            untracked = _paths(progress["untracked"])
        raw = _retained_raw(work, snapshot, progress["result"], tracked)
        # Once the tracked result is installed, switching the index without -u
        # preserves the second overlay on disk independently of its stage state.
        if existing or staged != progress["result"]:
            with _overlay_index(work, install=True) as index:
                git(work, "read-tree", "--reset", staged, index=index)
        _checkout_extra(work, state_dir, work, untracked | raw)
        staged_entries = tracked if staged == progress["result"] else tree_entries(work, staged)
        prepared_index = state_dir / "prepared.index"
        index_path = work / ".git" / "index"
        raw_index = index_path.read_bytes()
        attribute_files = _attribute_files(tracked)
        attributes = _attribute_inputs(work, attribute_files)
        if (
            not _verify_prepared_files(work, algorithm, tracked, staged_entries, untracked, raw)
            or index_path.read_bytes() != raw_index
            or _attribute_inputs(work, attribute_files) != attributes
        ):
            raise WorkspaceBlocked(
                "private overlay bytes, modes, or untracked inventory changed; no candidate was sealed"
            )
        check_workspace_replay(work, state_dir)
        with prepared_index.open("wb") as file:
            file.write(raw_index)
            file.flush()
            os.fsync(file.fileno())
        write_json(
            prepared_path,
            {
                "version": 1,
                "head": progress["head"],
                "head_tree": one(work, "rev-parse", "HEAD^{tree}"),
                "index_tree": staged,
                "worktree_tree": progress["result"],
                "raw": _entries(raw),
                "untracked": _entries(untracked),
                "index_sha256": hashlib.sha256(raw_index).hexdigest(),
                "attrs_sha256": attributes,
            },
        )
    progress["state"] = "done"
    write_json(record, progress)
    return True


def _prepared_current(work: Path, state_dir: Path, snapshot: dict[str, Any], prepared: dict[str, Any]) -> bool:
    try:
        if work != workspace_path(state_dir) or work.is_symlink() or not (work / ".git").is_dir():
            return False
        check_workspace_replay(work, state_dir)
        layout = _layout(work)
        if layout["root"] != str(work) or layout["git_dir"] != str(work / ".git"):
            return False
        _require_idle(layout, None)
        if _head(work) != {"oid": prepared["head"], "ref": None}:
            return False
        sealed_index = (state_dir / "prepared.index").read_bytes()
        if hashlib.sha256(sealed_index).hexdigest() != prepared["index_sha256"]:
            return False
        tracked = tree_entries(work, prepared["worktree_tree"])
        staged = (
            tracked
            if prepared["index_tree"] == prepared["worktree_tree"]
            else tree_entries(work, prepared["index_tree"])
        )
        if not _verify_prepared_files(
            work,
            snapshot["expected"]["layout"]["object_format"],
            tracked,
            staged,
            _paths(prepared["untracked"]),
            _paths(prepared["raw"]),
            proof=(sealed_index, prepared["attrs_sha256"]) if "attrs_sha256" in prepared else None,
        ):
            return False
        check_workspace_replay(work, state_dir)
        _require_idle(layout, None)
        return _head(work) == {"oid": prepared["head"], "ref": None}
    except LgitError, OSError:
        return False


def _ambient_collision(
    root: Path,
    work: Path,
    snapshot: dict[str, Any],
    prepared: dict[str, Any],
) -> bytes | None:
    """Find ignored paths a generation would overwrite without inventorying all builds.

    On a case-folding checkout a known path is found under any spelling, so a case-only
    rename is not mistaken for ignored data.
    """
    old = (
        tree_entries(work, snapshot["anchors"]["tracked-worktree"]).keys()
        | _paths(snapshot["expected"]["untracked"]).keys()
    )
    new = tree_entries(work, prepared["worktree_tree"]).keys() | _paths(prepared["untracked"]).keys()

    def spelling(path: bytes) -> bytes | str:
        return unicodedata.normalize("NFC", os.fsdecode(path)).casefold() if snapshot["case_folding_checkout"] else path

    known = {spelling(path) for path in old}
    for path in sorted(new - old):
        parts = path.split(b"/")
        full = root
        for i, part in enumerate(parts, 1):
            full /= os.fsdecode(part)
            try:
                mode = full.lstat().st_mode
            except FileNotFoundError, NotADirectoryError:
                break
            relative = b"/".join(parts[:i])
            if not stat.S_ISDIR(mode):
                if spelling(relative) not in known:
                    return relative
                break
            if i == len(parts):
                if any(spelling(path + b"/" + child) not in known for child in _recovery_paths(full)):
                    return path
    return None


def _ambient_conversion_overlap(
    root: Path,
    work: Path,
    snapshot: dict[str, Any],
    prepared: dict[str, Any],
) -> bytes | None:
    anchors = snapshot["anchors"]
    result = prepared["worktree_tree"]
    paths = _tree_changes(work, anchors["tracked-worktree"], result).keys()
    live = read_attrs(root, paths)
    old = read_attrs(root, paths, source=anchors["source"])
    new = read_attrs(work, paths, source=result)
    return next(
        (
            path
            for path in paths
            if _checkout_policy(live[path]) not in (_checkout_policy(old[path]), _checkout_policy(new[path]))
        ),
        None,
    )


def _external_installed(
    root: Path,
    work: Path,
    expected: dict[str, Any],
    prepared: dict[str, Any],
) -> bool:
    try:
        if _head(root) != {"oid": prepared["head"], "ref": expected["head"]["ref"]}:
            return False
        layout = _layout(root)
        if _settings(root, layout)[1] != expected["policy"]:
            return False
        tracked = tree_entries(work, prepared["worktree_tree"])
        staged = (
            tracked
            if prepared["index_tree"] == prepared["worktree_tree"]
            else tree_entries(work, prepared["index_tree"])
        )
        return _matches_files(
            root,
            work,
            layout["object_format"],
            tracked,
            staged,
            _paths(prepared["untracked"]),
            _paths(prepared["raw"]),
            strict_untracked=False,
            passthrough=expected["protected_stamps"],
        )
    except LgitError, OSError:
        return False


def _receipt(root: Path, ref: str, candidate: str, message: str) -> bool:
    result = git(root, "reflog", "show", "-1", "--format=%H%x00%gs", ref, allow=(0, 128))
    return result.stdout.removesuffix(b"\n") == f"{candidate}\0{message}".encode()


def _checked_publish(
    root: Path,
    work: Path,
    state_dir: Path,
    snapshot: dict[str, Any],
    prepared: dict[str, Any],
    journal: dict[str, Any],
) -> tuple[str, str]:
    """Move the branch under Git's ref locks after a final source check.

    A ``builtin`` journal moves history only: no index or file is installed, even transiently,
    so concurrent file writers commute with it. A ``checkout`` journal also checks the candidate
    tree out into the live index and files while the locks are held, before the ref commits; a
    failed commit rolls the files back. That checkout is Git's own, not atomic: an interruption
    can leave the delta partly written, which publication recovery rolls forward when the index
    was already installed.
    """
    expected = snapshot["expected"]
    candidate, ref = prepared["head"], expected["head"]["ref"]
    old = expected["head"]["oid"]
    message = journal["message"]
    checkout = journal["kind"] == "checkout"
    done = (
        f"checked out {candidate} on {ref}"
        if checkout
        else f"updated {ref} to {candidate}; index and worktree unchanged"
    )
    installed = False
    if candidate == old:
        return "published", f"branch already at verified tip {candidate}; index and files unchanged"
    if not has_commit(root, candidate):
        # Import only the objects beyond known history. No live branch or index
        # is used to transport an object; a failed guard may leave unreachable objects.
        parents = [
            f"^{v}"
            for v in dict.fromkeys((old, snapshot["anchors"]["cut"], snapshot["anchors"]["target"]))
            if has_commit(root, v)
        ]
        import_objects(work, root, [candidate, *parents])
    one(root, "rev-parse", f"{candidate}^{{tree}}")
    layout = expected["layout"]
    # Both the branch OID and the worktree's symbolic HEAD are checked by the
    # same Git ref transaction. Its prepared ref locks protect these identities
    # while the expected source files and index are checked a final time.
    args = git_argv(["update-ref", "--create-reflog", "-m", message, "--stdin"])
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            args,
            cwd=root,
            env=git_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as transaction,
    ):
        assert transaction.stdin is not None and transaction.stdout is not None
        try:
            # Updating HEAD (dereferenced) prepares locks on both HEAD and its referent.
            # A second symref-verify on HEAD would be a duplicate update, rejected by Git.
            protocol = f"start\nupdate HEAD {candidate} {old}\nprepare\n".encode()
            transaction.stdin.write(protocol)
            transaction.stdin.flush()
            started = transaction.stdout.readline()
            ready = started == b"start: ok\n" and transaction.stdout.readline() == b"prepare: ok\n"
            if ready:
                own_locks = frozenset(
                    (
                        Path(layout["git_dir"]) / "HEAD.lock",
                        Path(layout["common_dir"]) / (ref + ".lock"),
                        Path(layout["common_dir"]) / "packed-refs.lock",
                    )
                )
                try:
                    with profile.section("rebase.workspace.ref_guard"):
                        same = _capture(root, ignore_locks=own_locks, baseline=expected)[0] == expected
                    locked = (Path(layout["git_dir"]) / "HEAD.lock").exists() and (
                        Path(layout["common_dir"]) / (ref + ".lock")
                    ).exists()
                except LgitError, OSError:
                    same = locked = False
                declined = None
                if same and locked and checkout:
                    with profile.section("rebase.workspace.live_checkout"):
                        declined = _checkout_trees(root, journal["from"], journal["to"])
                    installed = declined is None
                transaction.stdin.write(b"commit\n" if same and locked and declined is None else b"abort\n")
                transaction.stdin.flush()
                response = transaction.stdout.readline()
                transaction.stdin.close()
                if not same:
                    return "stale", "source changed before the checked branch update; live workspace not replaced"
                if not locked:
                    return "handoff", "the ref backend did not lock the expected symbolic HEAD and branch together"
                if declined is not None:
                    return "handoff", f"Git declined the live checkout: {declined}"
                if response == b"commit: ok\n" and transaction.wait() == 0:
                    return "published", done
        except BrokenPipeError:
            pass
        finally:
            try:
                transaction.stdin.close()
            except BrokenPipeError:
                pass
        transaction.wait()
        errors.seek(0)
        error = errors.read().decode(errors="replace").strip()
    if _receipt(root, ref, candidate, message):
        return "published", done
    if installed:
        # The ref did not move, so the files must not stay moved either.
        if failed := _checkout_trees(root, journal["to"], journal["from"]):
            raise WorkspaceBlocked(
                f"the branch update failed after the live checkout of {candidate}, and restoring the previous "
                f"files failed too ({failed}); {ref} still names {old}"
            )
        return "handoff", f"checked symbolic Git publication unavailable: {error or 'ref transaction declined'}"
    if not source_unchanged(root, state_dir):
        return "stale", "source changed before the checked branch update; live workspace not replaced"
    return "handoff", f"checked symbolic Git publication unavailable: {error or 'ref transaction declined'}"


def _checkout_trees(root: Path, before: str, after: str) -> str | None:
    """Two-way merge the live index and files from tree ``before`` to ``after``; return Git's refusal, if any.

    Only paths that differ are written. Git refuses to overwrite local modifications and untracked
    files, but it does overwrite ignored files: callers check those first (``_ambient_collision``).
    """
    try:
        git(root, "read-tree", "-m", "-u", before, after)
    except GitError as exc:
        return str(exc)
    return None


def _interrupted_checkout(root: Path, journal: dict[str, Any]) -> bool:
    """Whether Git installed a ``checkout`` journal's candidate index while the branch still names the old tip."""
    if not has_commit(root, journal["candidate"]) or _head(root) != {"ref": journal["ref"], "oid": journal["old"]}:
        return False
    return git(root, "diff-index", "--cached", "--quiet", journal["to"], "--", allow=(0, 1)).returncode == 0


def _settle_checkout(root: Path, journal: dict[str, Any], *, finish: bool) -> tuple[str, str]:
    """Resolve an interrupted checkout: move the branch onto its files, or restore the old files.

    Raises ``WorkspaceBlocked`` when Git refuses, so the journal stays pending for a retry.
    """
    if finish:
        message, candidate, old = journal["message"], journal["candidate"], journal["old"]
        result = git(root, "update-ref", "--create-reflog", "-m", message, "HEAD", candidate, old, allow=(0, 1, 128))
        if result.returncode:
            raise WorkspaceBlocked(
                f"could not move {journal['ref']} onto the interrupted checkout of {journal['candidate']}: "
                f"{result.stderr.decode(errors='replace').strip()}; retry lgit rebase --continue"
            )
        return "published", f"finished the interrupted checkout of {journal['candidate']}"
    if failed := _checkout_trees(root, journal["to"], journal["from"]):
        raise WorkspaceBlocked(
            f"could not restore the files of the interrupted checkout of {journal['candidate']} ({failed}); "
            "run lgit rebase --continue to finish it instead"
        )
    return "not_applied", f"restored the files of the interrupted checkout of {journal['candidate']}"


def _native_checkout_blocker(
    root: Path,
    work: Path,
    snapshot: dict[str, Any],
    prepared: dict[str, Any],
    source_tree: str,
) -> str | None:
    """Explain why Git cannot check the candidate out into the live checkout itself, or return ``None``.

    Git's two-way checkout writes only the tree delta, so the live checkout must hold no staged,
    unstaged, or filter-protected changes; untracked files stay where they are. No tracked path
    may carry a conversion lgit never runs (filter drivers, encodings, ident): writing the index
    rehashes racily clean entries through their filters, changed or not. Live-only attributes
    must not change a changed path's checkout policy, and no ignored live file may sit where the
    candidate adds one.
    """
    anchors, expected = snapshot["anchors"], snapshot["expected"]
    tip = prepared["head_tree"]
    if (
        anchors["index"] != source_tree
        or anchors["tracked-worktree"] != source_tree
        or expected["raw"]
        or expected["protected_stamps"]
    ):
        return "the live checkout has staged, unstaged, or filter-protected changes"
    if expected["protected"]:
        return "the live checkout tracks filter, encoding, or ident paths that Git would convert while checking out"
    if (
        prepared["index_tree"] != tip
        or prepared["worktree_tree"] != tip
        or prepared["raw"]
        or prepared["untracked"] != expected["untracked"]
    ):
        return "the verified candidate carries changes beyond its commit"
    delta = _tree_changes(work, source_tree, tip).keys()
    # A changed attribute file can give unchanged tracked paths a conversion Git then runs on them.
    attributes_changed = any(path.rpartition(b"/")[2] == b".gitattributes" for path in delta)
    sides = (
        read_attrs(root, delta, source=anchors["source"]),
        read_attrs(work, tree_entries(work, tip) if attributes_changed else delta, source=prepared["head"]),
    )
    if converted := next((path for side in sides for path, attrs in side.items() if attrs.protected()), None):
        return f"checking out {os.fsdecode(converted)!r} needs a filter, encoding, or ident conversion"
    if overlap := _ambient_conversion_overlap(root, work, snapshot, prepared):
        return f"live-only attributes change checkout policy at {os.fsdecode(overlap)!r}"
    if collision := _ambient_collision(root, work, snapshot, prepared):
        return f"activation would overwrite ignored live data at {os.fsdecode(collision)!r}"
    return None


def _publisher_result(
    state_dir: Path,
    journal: dict[str, Any],
    operation: str,
) -> tuple[str, str]:
    result = _provider(state_dir, journal["argv"], operation, journal["request"])
    prefix = f"workspace publisher {operation}"
    if result.returncode:
        raise WorkspaceBlocked(
            f"{prefix} failed (exit {result.returncode}); keep this transaction for journal recovery: "
            f"{result.stderr.decode(errors='replace').strip()}"
        )
    try:
        response = json.loads(result.stdout)
        if not isinstance(response, dict) or set(response) - {"status", "detail"}:
            raise ValueError
        status, detail = response.get("status"), response.get("detail", "")
        allowed = (
            ("published", "stale", "unsupported")
            if operation == "publish"
            else (
                "published",
                "stale",
                "not_applied",
            )
        )
        if status not in allowed or not isinstance(detail, str):
            raise ValueError
    except (ValueError, UnicodeError) as exc:
        raise WorkspaceBlocked(
            f"{prefix} returned an invalid receipt; keep this transaction for journal recovery"
        ) from exc
    return status, detail


def _journal_result(path: Path, journal: dict[str, Any], status: str, detail: str) -> tuple[str, str]:
    write_json(path, {**journal, "state": status, "detail": detail})
    return status, detail


def _recover_publication(root: Path, path: Path, *, finish: bool) -> dict[str, Any] | None:
    """Settle a pending publication journal; ``finish`` completes an interrupted checkout, else undoes it."""
    if not path.exists():
        return None
    journal = _read(path)
    if journal["state"] != "pending":
        return journal
    if journal["kind"] == "external":
        status, detail = _publisher_result(path.parent, journal, "recover")
    elif _receipt(root, journal["ref"], journal["candidate"], journal["message"]):
        status, detail = "published", f"recovered checked branch update to {journal['candidate']}"
    elif journal["kind"] == "checkout" and _interrupted_checkout(root, journal):
        status, detail = _settle_checkout(root, journal, finish=finish)
    else:
        status, detail = "not_applied", ""
    _journal_result(path, journal, status, detail)
    return {**journal, "state": status, "detail": detail}


def _handoff(work: Path, candidate: str, reason: str, *, protected: dict[str, list[int]] | None = None) -> str:
    detail = (
        f"{reason}. Verified candidate {candidate} is checked out detached at {shlex.quote(str(work))}, "
        "with restored staged, unstaged, and untracked changes. Inspect it there or use an approved atomic "
        "workspace publisher to activate it; the live checkout was not replaced."
    )
    if protected:
        first = os.fsdecode(_decode(next(iter(protected))))
        detail += (
            f" {len(protected)} protected filtered or encoded path(s), including {first!r}, "
            "retain their original bytes in the live checkout; the private checkout did not run their external filters."
        )
    return detail


def _requires_native_checkout(work: Path, prepared: dict[str, Any], source: str) -> bool:
    """The version 1 publisher's worktree tree represents literal file bytes."""
    config, _ = _read_config(work)
    result = prepared["worktree_tree"]
    delta = _tree_changes(work, _tree_id(work, source), result)
    old_attrs = read_attrs(work, delta, source=source)
    if any(_lfs_policy(a) for a in old_attrs.values()):
        return True
    tracked = tree_entries(work, result)
    for path, attrs in read_attrs(work, tracked).items():
        if path in delta and _lfs_policy(attrs):
            return True
        if tracked[path][0] == "120000":
            continue
        if attrs.ident == b"set" or attrs.encoding not in (b"unspecified", b"unset", b"set"):
            return True
        rule = text_policy(attrs, config)
        if rule is not None and rule.crlf:
            return True
    return False


def describe_publication(root: Path, config: CommitConfig) -> str:
    """Describe how ``publish_workspace`` would activate a result in this checkout; ``--dry-run`` prints it."""
    if config.rebase_publisher:
        return "configured atomic workspace backend"
    root = root.resolve()
    ref = _head(root)["ref"]
    if _isolation(root) != "independent" or ref is None or not ref.startswith("refs/heads/"):
        return "private handoff (Git publishes only an attached branch under independent isolation)"
    return "Git: branch update when the live trees stay, checkout when the live checkout is clean, else private handoff"


def publish_workspace(
    root: Path,
    work: Path,
    state_dir: Path,
    plan: Plan,
    config: CommitConfig,
) -> tuple[str, str]:
    """Activate with a trusted generation publisher, or with Git under the branch's ref locks.

    Git moves the ref alone when the candidate keeps the live trees, and otherwise checks the
    candidate out natively, but only into a clean live checkout (``_native_checkout_blocker``).
    """
    guard_git_environment()
    root, state_dir = root.resolve(), state_dir.resolve()
    path = state_dir / "publication.json"
    journal = _recover_publication(root, path, finish=True)
    if journal is not None and journal["state"] == "stale":
        return "stale", journal["detail"] or "the workspace publisher found that the source changed"
    snapshot = _read(state_dir / "snapshot.json")
    prepared = _read(state_dir / "prepared.json")
    expected, candidate = snapshot["expected"], prepared["head"]
    if journal is not None and journal["state"] == "published":
        # Git's reflog receipt proves a built-in activation; files edited since are the user's.
        if journal["kind"] == "external" and not _external_installed(root, work, expected, prepared):
            return "stale", f"activation of {candidate} was recorded, but the live workspace no longer matches it"
        return "published", journal["detail"] or f"recovered activation of {candidate}"
    ownership = _read(state_dir / "workspace.json")
    if snapshot["anchors"]["source"] != plan.source or snapshot["anchors"]["target"] != plan.target:
        return "stale", "plan no longer matches the pinned workspace"
    ref = expected["head"]["ref"]
    source_tree = _tree_id(work, plan.source)
    # Without a publisher, Git itself publishes onto an attached branch: a ref-only
    # update when the candidate keeps the live trees, else a checked native checkout.
    native = (
        not config.rebase_publisher
        and ownership["provider"] == "independent"
        and ref is not None
        and ref.startswith("refs/heads/")
    )
    builtin = (
        native
        and prepared["head_tree"] == source_tree
        and prepared["index_tree"] == snapshot["anchors"]["index"]
        and prepared["worktree_tree"] == snapshot["anchors"]["tracked-worktree"]
        and prepared["raw"] == expected["raw"]
        and prepared["untracked"] == expected["untracked"]
    )
    # A ref-only update does the authoritative source check under both ref
    # locks. With no ref update (or on handoff) there is no later guard.
    if (not builtin or candidate == plan.source) and not source_unchanged(root, state_dir):
        return "stale", "source branch, Git operation state, index, or files changed; live checkout was not replaced"
    if not _prepared_current(work, state_dir, snapshot, prepared):
        return "stale", "the private prepared candidate or its staged/unstaged files changed; cannot publish it"
    if config.rebase_publisher:
        if expected["protected_stamps"] or prepared["raw"] or _requires_native_checkout(work, prepared, plan.source):
            return "handoff", _handoff(
                work,
                candidate,
                "the atomic publisher protocol cannot guarantee preservation of nonliteral worktree bytes",
                protected=expected["protected_stamps"],
            )
        if attr_overlap := _ambient_conversion_overlap(root, work, snapshot, prepared):
            return "handoff", _handoff(
                work, candidate, f"live-only attributes change checkout policy at {os.fsdecode(attr_overlap)!r}"
            )
        if collision := _ambient_collision(root, work, snapshot, prepared):
            return "handoff", _handoff(
                work, candidate, f"activation would overwrite ignored live data at {os.fsdecode(collision)!r}"
            )
        request = state_dir / "publish-request.json"
        program = Path(config.rebase_publisher[0])
        if (
            not program.is_absolute()
            or program.resolve().is_relative_to(root)
            or program.resolve().is_relative_to(work)
        ):
            raise WorkspaceBlocked(
                "the atomic workspace publisher must be an absolute trusted executable outside both checkouts"
            )
        executable = shutil.which(str(program))
        if executable is None:
            return "handoff", _handoff(work, candidate, "configured workspace publisher executable was not found")
        argv = [str(Path(executable).resolve()), *config.rebase_publisher[1:]]
        write_json(
            request,
            {
                "version": 1,
                "transaction_id": ownership["name"],
                "source_root": str(root),
                "checkout": str(work),
                "expected_snapshot": str(state_dir / "snapshot.json"),
                "prepared_manifest": str(state_dir / "prepared.json"),
                "prepared_index": str(state_dir / "prepared.index"),
                "candidate": {
                    "oid": candidate,
                    "tree": prepared["head_tree"],
                    "index_tree": prepared["index_tree"],
                    "worktree_tree": prepared["worktree_tree"],
                },
                "must_preserve_ambient_paths": True,
                "must_retain_transaction_journal": True,
            },
        )
        journal = {"version": 1, "kind": "external", "state": "pending", "argv": argv, "request": str(request)}
        write_json(path, journal)
        status, detail = _publisher_result(state_dir, journal, "publish")
        if status == "published" and not _external_installed(root, work, expected, prepared):
            raise WorkspaceBlocked(
                "publisher claimed activation, but the installed ref, index, or files do not match; journal recovery is required"
            )
        _journal_result(path, journal, status, detail)
        if status == "unsupported":
            return "handoff", _handoff(work, candidate, detail or "workspace publisher cannot activate this checkout")
        return status, detail or f"workspace publisher reported {status} for {candidate}"

    if not builtin:
        reason = (
            _native_checkout_blocker(root, work, snapshot, prepared, source_tree)
            if native
            else "no authorized atomic ref/index/worktree publisher is available"
        )
        if reason is not None:
            return "handoff", _handoff(work, candidate, reason, protected=expected["protected_stamps"])
    journal = {
        "version": 1,
        "kind": "builtin" if builtin else "checkout",
        "state": "pending",
        "ref": ref,
        "candidate": candidate,
        "old": expected["head"]["oid"],
        "from": source_tree,
        "to": prepared["head_tree"],
        "message": f"lgit rebase {ownership['name']}",
    }
    write_json(path, journal)
    status, detail = _checked_publish(root, work, state_dir, snapshot, prepared, journal)
    _journal_result(path, journal, status, detail)
    if status == "handoff":
        return status, _handoff(work, candidate, detail)
    return status, detail


def remove_workspace(root: Path, state_dir: Path) -> bool:
    """Settle pending activation, then release only this transaction's own checkout.

    An interrupted checkout is undone rather than finished. Returns whether the result had
    already been published.
    """
    root = root.resolve()
    path = state_dir / "workspace.json"
    if not path.exists():
        return False
    ownership = _read(path)
    if ownership["root"] != str(root):
        raise LgitError("workspace ownership does not match this source checkout")
    journal = _recover_publication(root, state_dir / "publication.json", finish=False)
    name = ownership["name"]
    token = name.removeprefix("lgit-rebase-")
    if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise LgitError("could not identify the transaction-owned workspace")
    if ownership["provider"] == "ovnfs":
        result = _provider(root, ownership["argv"], "rm", "--force", name)
        if result.returncode:
            error = (result.stderr + result.stdout).decode(errors="replace").strip()
            if not any(text in error.lower() for text in ("not found", "no such checkout", "unknown checkout")):
                raise LgitError(f"could not release owned ovnfs checkout: {error}")
    else:
        work = Path(ownership["work"])
        if work.name != name or work != work.resolve() or work.is_relative_to(root):
            raise LgitError("refusing to release a path outside the transaction-owned workspace")
        if os.path.lexists(work):
            info = work.lstat()
            if not stat.S_ISDIR(info.st_mode) or (
                "identity" in ownership and ownership["identity"] != [info.st_dev, info.st_ino]
            ):
                raise LgitError("transaction-owned workspace directory was replaced")
            _release(work)
    path.unlink(missing_ok=True)
    return journal is not None and journal["state"] == "published"


def _release(work: Path) -> None:
    """Free a released private checkout without holding the command for every unlink.

    Renaming makes the checkout unreachable at once; a detached `rm` then deletes it and any
    earlier released checkout an interrupted deletion left behind.
    """
    trash = work.with_name(f".{work.name}.released")
    os.rename(work, trash)
    released = sorted({os.fspath(trash), *map(os.fspath, work.parent.glob(".lgit-rebase-*.released"))})
    try:
        # `sh` returns immediately; its background `rm` outlives lgit in a new session.
        subprocess.run(
            ["sh", "-c", 'rm -rf -- "$@" &', "sh", *released],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            check=True,
        )
    except OSError, subprocess.CalledProcessError:
        shutil.rmtree(trash)
