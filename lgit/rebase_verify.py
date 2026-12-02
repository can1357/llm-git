"""Prove replayed commit identity and scoped content before dependent Git actions."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import tomllib
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .errors import GitError, LgitError
from .git import GitBytesResult
from .rebase_plan import NativeReceipt, native_action, native_candidates, native_git_env, ordinary_index_entries
from .rebase_types import Resolution, Stage, Stop, write_json
from .rebase_workspace_git import blob_sizes, read_attrs

if TYPE_CHECKING:
    from .config import CommitConfig, RebaseCheck
    from .rebase_objects import ObjectPick
    from .rebase_plan import NativeAction
    from .rebase_types import Conflict, Plan
    from .rebase_workspace_git import PathAttrs


_REGULAR = frozenset({"100644", "100755"})
_MANIFESTS = frozenset({b"package.json", b"package-lock.json", b"pyproject.toml", b"Cargo.toml"})
_DEPENDENCIES = _MANIFESTS | {b".gitattributes", b".gitmodules", b"Cargo.lock", b"bun.lock", b"uv.lock"}
_GRAMMARS = {
    b".c": "c",
    b".cs": "c_sharp",
    b".cpp": "cpp",
    b".go": "go",
    b".html": "html",
    b".java": "java",
    b".js": "javascript",
    b".jsx": "javascript",
    b".kdl": "kdl",
    b".kt": "kotlin",
    b".mjs": "javascript",
    b".rs": "rust",
    b".swift": "swift",
    b".ts": "typescript",
    b".tsx": "tsx",
}
_Delta = dict[bytes, tuple[Stage | None, Stage | None]]
_TreePair = tuple[str, str]
# Large/opaque overlaps can use the native verifier without inflating a speculative
# checkpoint's memory. The batch temporarily holds both raw Git output and blob slices.
_MAX_OBJECT_PROOF_BLOB = 4 << 20
_MAX_OBJECT_PROOF_BYTES = 16 << 20
_RAW_DIFF = ("--no-abbrev", "--no-renames", "--no-ext-diff", "--no-textconv", "-r", "-z")
_NO_TESTS = re.compile(
    rb"\b(?:no tests? (?:ran|found|collected|to run)|collected 0 items?|0 tests? (?:passed|ran|found|collected|executed))\b"
    rb"|^\s*tests?:\s+0\s+(?:passed|total)\b",
    re.IGNORECASE | re.MULTILINE,
)
_SHELLS = frozenset({"ash", "bash", "csh", "dash", "fish", "ksh", "sh", "tcsh", "zsh", "cmd.exe", "powershell", "pwsh"})


def _git(
    work: Path,
    *args: str,
    input_bytes: bytes | None = None,
    index_file: Path | None = None,
    check: bool = True,
    allow_exit_codes: tuple[int, ...] = (),
) -> GitBytesResult:
    argv = ("git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "--no-replace-objects", *args)
    # Used only against a private replay candidate or the audit's temporary object store.
    # A status/read-tree during verification must not activate a host smudge or clean command.
    env = native_git_env(private=True)
    if index_file is not None:
        env["GIT_INDEX_FILE"] = str(index_file)
    cmd = subprocess.run(argv, cwd=work, env=env, input=input_bytes, capture_output=True, check=False)
    if check and cmd.returncode != 0 and cmd.returncode not in allow_exit_codes:
        detail = (cmd.stderr or cmd.stdout).decode("utf-8", "replace").strip()
        raise GitError(f"git {' '.join(args)} failed: {detail or cmd.returncode}")
    return GitBytesResult(argv, cmd.returncode, cmd.stdout, cmd.stderr)


def _head(work: Path) -> tuple[str, str, tuple[str, ...]]:
    oid, tree, *parents = _git(work, "show", "-s", "--format=%H %T %P", "HEAD").stdout.decode().split()
    return oid, tree, tuple(parents)


def _checkpoint_clean(work: Path, candidate: str) -> bool:
    """Check live HEAD, index and untracked working state in one read."""
    status = _git(
        work,
        "-c",
        "core.untrackedCache=false",
        "status",
        "--porcelain=v2",
        "--branch",
        "--no-ahead-behind",
        "-z",
        "--untracked-files=all",
        "--ignore-submodules=none",
    ).stdout
    if not status.startswith(f"# branch.oid {candidate}\0".encode("ascii")):
        return False
    return all(field.startswith(b"# ") for field in status.removesuffix(b"\0").split(b"\0"))


def _checkpoint_guard(work: Path, candidate: str, policy: Callable[[], None] | None = None) -> Callable[[], bool]:
    """Guard executable checks without trusting a status hidden by special index flags."""
    index = work / ".git" / "index"
    if not index.parent.is_dir():
        raw = _git(work, "rev-parse", "--path-format=absolute", "--git-path", "index").stdout.rstrip(b"\n")
        index = Path(os.fsdecode(raw))
    checked: tuple[int, int, int, int, int] | None = None

    def stamp() -> tuple[int, int, int, int, int] | None:
        try:
            info = index.lstat()
        except FileNotFoundError:
            return None
        return info.st_mode, info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns

    def clean() -> bool:
        nonlocal checked
        if policy is not None:
            policy()
        before = stamp()
        if before is not None and not stat.S_ISREG(before[0]):
            return False
        if before != checked and not ordinary_index_entries(_git(work, "ls-files", "-v", "-z").stdout):
            return False
        if not _checkpoint_clean(work, candidate) or stamp() != before:
            return False
        checked = before
        return True

    return clean


def _name(path: bytes) -> str:
    return os.fsdecode(path).encode("utf-8", "backslashreplace").decode()


def _tree_entry(mode: bytes, oid: bytes) -> Stage | None:
    return Stage(mode.decode(), oid.decode()) if mode != b"000000" else None


def _diff(work: Path, old: str | None, new: str) -> _Delta:
    if old == new:
        return {}
    args = (old, new) if old else ("--root", new)
    raw = _git(work, "diff-tree", "--no-commit-id", *_RAW_DIFF, *args).stdout
    result: _Delta = {}
    if raw and _read_delta(raw, 0, result) != len(raw):
        raise GitError("Unexpected output while reading a pinned tree delta")
    return result


def _read_delta(raw: bytes, start: int, changed: _Delta) -> int:
    # Raw status and literal paths alternate. A path can start with ':' or
    # contain newlines; only status positions and pair headers are structural.
    while raw[start : start + 1] == b":":
        end = raw.index(b"\0", start)
        old_mode, new_mode, old_oid, new_oid, _status = raw[start + 1 : end].split()
        start = raw.index(b"\0", end + 1)
        path = raw[end + 1 : start]
        if not path or path in changed:
            raise GitError("Invalid path in raw verification delta")
        changed[path] = _tree_entry(old_mode, old_oid), _tree_entry(new_mode, new_oid)
        start += 1
    return start


def _diff_pairs(work: Path, pairs: tuple[_TreePair, ...]) -> dict[_TreePair, _Delta]:
    if not pairs:
        return {}
    headers = tuple(f"{old} {new}\n".encode("ascii") for old, new in pairs)
    result = _git(work, "diff-tree", "--stdin", *_RAW_DIFF, input_bytes=b"".join(headers))
    offset = 0
    deltas: dict[_TreePair, _Delta] = {}
    for pair, header in zip(pairs, headers, strict=True):
        if not result.stdout.startswith(header, offset):
            raise GitError("Git did not return the requested pinned tree delta")
        changed: _Delta = {}
        offset = _read_delta(result.stdout, offset + len(header), changed)
        deltas[pair] = changed
    if offset != len(result.stdout) or result.stderr:
        raise GitError("Unexpected output while reading pinned tree deltas")
    return deltas


def _entries(work: Path, tree: str | None, paths: Iterable[bytes]) -> dict[bytes, Stage]:
    if tree is None:
        return {}
    entries: dict[bytes, Stage] = {}
    batch: list[str] = []
    size = 0

    # Exact paths with byte lengths bounded for execve; never pass pathspec magic.
    def load() -> None:
        raw = _git(work, "--literal-pathspecs", "ls-tree", "-z", "--full-tree", tree, "--", *batch).stdout
        for row in raw.split(b"\0")[:-1]:
            meta, path = row.split(b"\t", 1)
            mode, _kind, oid = meta.split()
            entries[path] = Stage(mode.decode(), oid.decode())

    for path in sorted(set(paths)):
        if size + len(path) > 24_000 and batch:
            load()
            batch.clear()
            size = 0
        batch.append(os.fsdecode(path))
        size += len(path) + 16
    if batch:
        load()
    return entries


def _blobs(work: Path, oids: Iterable[str]) -> dict[str, bytes]:
    wanted = tuple(dict.fromkeys(oids))
    if not wanted:
        return {}
    output = _git(work, "cat-file", "--batch", input_bytes=("\n".join(wanted) + "\n").encode()).stdout
    cursor = 0
    result = {}
    for oid in wanted:
        end = output.find(b"\n", cursor)
        fields = output[cursor:end].split()
        if end < 0 or len(fields) != 3 or fields[:2] != [oid.encode(), b"blob"] or not fields[2].isdigit():
            raise GitError(f"Cannot read pinned verification blob {oid}")
        cursor = end + 1
        end = cursor + int(fields[2])
        if output[end : end + 1] != b"\n":
            raise GitError(f"Incomplete pinned verification blob {oid}")
        result[oid] = output[cursor:end]
        cursor = end + 1
    if cursor != len(output):
        raise GitError("Unexpected trailing data while reading pinned verification blobs")
    return result


def _ancestors(path: bytes, names: Iterable[bytes]) -> Iterable[bytes]:
    yield from names
    for match in re.finditer(b"/", path):
        prefix = path[: match.end()]
        yield from (prefix + name for name in names)


def _bases(work: Path, parents: tuple[str, ...]) -> tuple[str, ...]:
    result = _git(work, "merge-base", "--all", *parents, allow_exit_codes=(1,))
    return tuple(result.stdout.decode().split())


def _non_tree_attributes(work: Path) -> bool:
    info = Path(os.fsdecode(_git(work, "rev-parse", "--git-path", "info/attributes").stdout.rstrip(b"\n")))
    if not info.is_absolute():
        info = work / info
    configured = _git(work, "config", "--path", "--get", "core.attributesFile", allow_exit_codes=(1,)).stdout
    default = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "git" / "attributes"
    for file in (info, Path(os.fsdecode(configured.rstrip(b"\n"))) if configured else default):
        if not file.is_absolute():
            file = work / file
        if file.is_file() and any(
            line.strip() and not line.lstrip().startswith(b"#") for line in file.read_bytes().splitlines()
        ):
            return True
    return False


@dataclass(frozen=True, slots=True)
class _MergeContext:
    old_base: str
    new_base: str
    footprint: frozenset[bytes]
    equal_inputs: bool
    changed_inputs: frozenset[bytes]


@lru_cache(maxsize=24)
def _merge_context(
    work: Path,
    original: str,
    old: tuple[str, ...],
    new: tuple[str, ...],
) -> _MergeContext | None:
    if len(old) != 2 or len(new) != 2:
        return None
    old_bases = _bases(work, old)
    new_bases = old_bases if old == new else _bases(work, new)
    if len(old_bases) != 1 or len(new_bases) != 1:
        return None  # A recursive/virtual or absent base is not a single path preimage.
    (old_base,) = old_bases
    (new_base,) = new_bases
    footprint: set[bytes] = set()
    changes: set[bytes] = set()
    for old_tree, new_tree in dict.fromkeys(zip((*old, old_base), (*new, new_base), strict=True)):
        changes.update(_diff(work, old_tree, new_tree))
    for parent in old:
        footprint.update(_diff(work, old_base, parent))
        footprint.update(_diff(work, parent, original))
    same = changes.isdisjoint(footprint) and all(
        changes.isdisjoint(_ancestors(sibling, _DEPENDENCIES)) for sibling in footprint
    )
    return _MergeContext(old_base, new_base, frozenset(footprint), same, frozenset(changes))


def _exact_merge(work: Path, ctx: _MergeContext, path: bytes) -> bool:
    # Both sides and the actual merge base agreed over the entire action
    # footprint and its path-specific policy, not just this blob.
    return path in ctx.footprint and ctx.equal_inputs and not _non_tree_attributes(work)


def original_resolution(stop: Stop, c: Conflict) -> Resolution | None:
    """Transfer an old merge's exact committed outcome, including absence."""
    if stop.phase != "replay" or stop.original is None or stop.original not in stop.plan.merges:
        return None
    if not stop.plan.preserve_merges:
        return None
    action = native_action(stop.work, stop.state_dir, stop.plan, stop.original)
    if action.kind != "merge" or action.current_parents != action.expected_parents:
        return None
    ctx = _merge_context(stop.work, stop.original, action.original_parents, action.current_parents)
    if ctx is None or not _exact_merge(stop.work, ctx, c.path):
        return None
    old = tuple(_entries(stop.work, tree, (c.path,)).get(c.path) for tree in (ctx.old_base, *action.original_parents))
    if old != (c.base, c.current, c.incoming):
        return None  # A rename, type conflict or Git virtual stage is not this projection.
    result = _entries(stop.work, stop.original, (c.path,)).get(c.path)
    if result and result.mode not in _REGULAR | {"120000", "160000"}:
        return None
    return Resolution(
        c.path, result.mode if result else None, oid=result.oid if result else None, driver="original-merge"
    )


def _unambiguous_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _not_json(value: str) -> Any:
    raise ValueError(f"{value} is not a JSON value")


def validate_scoped_syntax(path: bytes, data: bytes) -> str | None:
    """Return a diagnostic for invalid supported syntax; unknown files aren't attested."""
    name = path.rsplit(b"/", 1)[-1]
    ext = os.path.splitext(name)[1].lower()
    try:
        if ext == b".json":
            parsed = json.loads(data, object_pairs_hook=_unambiguous_object, parse_constant=_not_json)
            if name in _MANIFESTS and not isinstance(parsed, dict):
                return "package manifest is not a JSON object"
            if name == b"package.json":
                for key in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies", "scripts"):
                    if key in parsed and (
                        not isinstance(parsed[key], dict) or any(not isinstance(v, str) for v in parsed[key].values())
                    ):
                        return f"package.json {key} must map names to strings"
        elif ext == b".toml":
            parsed = tomllib.loads(data.decode("utf-8"))
            tables = (
                ("package", "workspace", "dependencies")
                if name == b"Cargo.toml"
                else ("project", "build-system", "tool")
            )
            if name in _MANIFESTS and any(key in parsed and not isinstance(parsed[key], dict) for key in tables):
                return "invalid manifest table"
        elif ext == b".py":
            ast.parse(data, filename=_name(path))
        elif grammar := _GRAMMARS.get(ext):
            from .syntax_tree import parse

            if parse(data, grammar) is None:
                return f"invalid {grammar} syntax"
    except (SyntaxError, ValueError) as exc:
        return str(exc)
    return None


def _manifests(
    work: Path,
    tree: str,
    changed: Iterable[bytes],
    proofs: dict[tuple[bytes, str], str | None],
) -> str | None:
    paths = {manifest for path in changed for manifest in _ancestors(path, _MANIFESTS)}
    manifests: dict[bytes, tuple[bytes, str]] = {}
    for path, stage in _entries(work, tree, paths).items():
        if path not in paths:
            continue
        if stage.mode not in _REGULAR:
            return f"Affected manifest {_name(path)} is not an ordinary file"
        manifests[path] = (path.rsplit(b"/", 1)[-1], stage.oid)
    missing = {key for key in manifests.values() if key not in proofs}
    blobs = _blobs(work, (oid for _, oid in missing))
    for name, oid in missing:
        proofs[name, oid] = validate_scoped_syntax(name, blobs[oid])
    for path, key in manifests.items():
        if error := proofs[key]:
            return f"Affected manifest {_name(path)}: {error}"
    return None


class _NoProof:
    """The inputs cannot be merged mechanically; distinct from a proven deletion."""


_NO_PROOF = _NoProof()


def _trivial(base: Stage | None, left: Stage | None, right: Stage | None) -> Stage | None | _NoProof:
    if left == right or right == base:
        return left
    if left == base:
        return right
    return _NO_PROOF


def _regular_merge(
    work: Path,
    path: bytes,
    base: Stage | None,
    left: Stage | None,
    right: Stage | None,
    *,
    attrs_changed: bool,
    scratch: Path | None = None,
    proven_blobs: dict[str, bytes] | None = None,
) -> Resolution | Stage | None | _NoProof:
    changelog = path.rsplit(b"/", 1)[-1].lower() == b"changelog.md"
    simple = _trivial(base, left, right)
    if simple is not _NO_PROOF:
        return simple
    if attrs_changed or base is None or left is None or right is None:
        return _NO_PROOF
    if len({base.mode, left.mode, right.mode}) != 1 or base.mode not in _REGULAR:
        return _NO_PROOF
    blobs = proven_blobs if proven_blobs is not None else _blobs(work, (base.oid, left.oid, right.oid))
    ancestor, current, incoming = (blobs[entry.oid] for entry in (base, left, right))
    if changelog:
        from .rebase_drivers import merge_changelog

        data = merge_changelog(path, ancestor, current, incoming)
        return _NO_PROOF if data is None else Resolution(path, left.mode, data=data, driver="changelog-checkpoint")
    if any(b"\0" in data for data in (ancestor, current, incoming)):
        return _NO_PROOF
    with tempfile.TemporaryDirectory(prefix="lgit-verify-", dir=scratch) as directory:
        paths = [Path(directory) / name for name in ("left", "base", "right")]
        for dest, data in zip(paths, (current, ancestor, incoming), strict=True):
            dest.write_bytes(data)
        result = _git(work, "merge-file", "-p", "--", *map(str, paths), check=False)
    if result.returncode != 0:
        return _NO_PROOF
    return Resolution(path, left.mode, data=result.stdout, driver="text-checkpoint")


def _matches(
    work: Path,
    actual: Stage | None,
    expected: Resolution | Stage | None | object,
    blobs: dict[str, bytes] | None = None,
) -> bool:
    if isinstance(expected, Resolution):
        return (
            actual is not None
            and actual.mode == expected.mode
            and (
                actual.oid == expected.oid
                if expected.data is None
                else (blobs if blobs is not None else _blobs(work, (actual.oid,)))[actual.oid] == expected.data
            )
        )
    return actual == expected


def _edit(path: bytes, entry: Resolution | Stage | None, driver: str) -> Resolution:
    if isinstance(entry, Resolution):
        return entry
    return Resolution(path, entry.mode if entry else None, oid=entry.oid if entry else None, driver=driver)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _approved(state_dir: Path, original: str) -> dict[bytes, Stage | None]:
    raw = _read_json(state_dir / "resolutions" / f"{original}.json") or {}
    return {
        bytes.fromhex(path): Stage(entry["mode"], entry["oid"]) if entry["mode"] is not None else None
        for path, entry in raw.items()
    }


def _active_path_attributes(work: Path, tree: str, paths: set[bytes]) -> set[bytes]:
    names = ("merge", "filter", "working-tree-encoding", "text")
    attributes = tuple(name.encode("ascii") for name in names)
    requested = tuple(paths)
    attrs = _git(
        work,
        "check-attr",
        f"--source={tree}",
        "-z",
        "--stdin",
        *names,
        input_bytes=b"\0".join(requested) + b"\0",
        check=False,
    )
    if attrs.returncode != 0 or attrs.stderr:
        # An attribute policy Git could not read completely cannot prove a text merge.
        return paths
    fields = attrs.stdout.split(b"\0")
    if len(fields) != 3 * len(attributes) * len(paths) + 1 or fields[-1]:
        raise GitError("Unexpected output while reading pinned verification attributes")
    active = set()
    triples = iter(fields)
    for path in requested:
        for attr in attributes:
            if next(triples) != path or next(triples) != attr:
                raise GitError("Unexpected field while reading pinned verification attributes")
            value = next(triples)
            if attr == b"text":
                if value == b"unset":
                    active.add(path)
            elif value not in (b"unspecified", b"unset") or (attr == b"merge" and value == b"unset"):
                active.add(path)
    return active


def _attribs_active(work: Path, candidate: str, path: bytes) -> bool:
    # Object equality permits exact transfer under the same committed attrs.
    # A default text merge is not proof under a custom merge/filter driver.
    return _non_tree_attributes(work) or (
        bool(_entries(work, candidate, _ancestors(path, (b".gitattributes",))))
        and bool(_active_path_attributes(work, candidate, {path}))
    )


def _audit_merge(
    work: Path,
    original: str,
    candidate: str,
    action: NativeAction,
    scope: set[bytes],
    approved: set[bytes],
    semantic_paths: set[bytes],
) -> tuple[list[Resolution], str | None]:
    drift = _diff(work, original, candidate)
    changed = (drift.keys() & scope) - approved
    ctx = _merge_context(work, original, action.original_parents, action.expected_parents)
    if ctx is None:
        if changed or (scope - approved and action.original_parents != action.expected_parents):
            return [], "Cannot prove the replayed merge against a unique pair of parent merge bases"
        return [], None
    # Matching the old output is insufficient when an input changed: a clean replay can
    # exactly reproduce the old changelog while silently discarding an upstream removal.
    changed_inputs = ctx.changed_inputs - approved
    if not changed_inputs <= scope:
        # A replay that drops a rebased second parent's change still matches the first
        # parent there, so neither the old merge's scope nor the replay's delta names it.
        scope = scope | (_diff(work, action.expected_parents[1], candidate).keys() & changed_inputs)
    relevant = sorted(changed | (changed_inputs & scope))
    if not relevant:
        return [], None
    unchanged_outputs = _entries(work, original, (path for path in relevant if path not in drift))
    unknown: list[bytes] = []
    exact = ctx.equal_inputs and not _non_tree_attributes(work)
    edits = []
    other = [path for path in relevant if not exact or path not in ctx.footprint]
    inputs = (
        {
            tree: _entries(work, tree, other)
            for tree in dict.fromkeys((ctx.old_base, *action.original_parents, ctx.new_base, *action.expected_parents))
        }
        if other
        else {}
    )
    for path in relevant:
        old, actual = drift.get(path, (unchanged_outputs.get(path), unchanged_outputs.get(path)))
        if exact and path in ctx.footprint:
            edits.append(_edit(path, old, "merge-sibling"))
            continue
        attrs = _attribs_active(work, candidate, path) or _attribs_active(work, original, path)
        old_merge = _regular_merge(
            work,
            path,
            *(inputs[tree].get(path) for tree in (ctx.old_base, *action.original_parents)),
            attrs_changed=attrs,
        )
        new_merge = _regular_merge(
            work,
            path,
            *(inputs[tree].get(path) for tree in (ctx.new_base, *action.expected_parents)),
            attrs_changed=attrs,
        )
        if _matches(work, old, old_merge) and not isinstance(new_merge, _NoProof):
            if not _matches(work, actual, new_merge):
                edits.append(_edit(path, new_merge, "merge-sibling"))
        else:
            unknown.append(path)
    if unknown:
        semantic_paths.update(unknown)
        return [], "Unproven clean merge sibling " + ", ".join(map(_name, unknown))
    return edits, None


def _rename_projection(work: Path, previous: str, before: str) -> dict[bytes, bytes]:
    if previous == before:
        return {}
    raw = _git(
        work,
        "diff-tree",
        "--no-commit-id",
        "-r",
        "-M",
        "--diff-filter=R",
        "--name-status",
        "-z",
        previous,
        before,
    ).stdout
    return {old: new for _, old, new in zip(*[iter(raw[:-1].split(b"\0"))] * 3, strict=True)} if raw else {}


_PathDelta = tuple[bytes, bytes, Stage | None, Stage | None, Stage | None, Stage | None]


def _object_pick_inputs(
    work: Path,
    previous: str,
    before: str,
    candidate: str,
    pending: list[_PathDelta],
    external_attributes: Callable[[], bool],
    blob_proofs: dict[str, bytes],
) -> tuple[str | None, set[bytes], dict[str, bytes]]:
    """Batch the exact same path preimages needed by each ordinary text/path proof."""
    repairs = {
        path: tuple(_ancestors(path, _DEPENDENCIES)) for _, path, base, current, _, _ in pending if base == current
    }
    if repairs:
        dependencies = {name for names in repairs.values() for name in names}
        old, new = (_entries(work, tree, dependencies) for tree in (previous, before))
        changed = {name for name in dependencies if old.get(name) != new.get(name)}
        if blocked := next((path for path, names in repairs.items() if not changed.isdisjoint(names)), None):
            return f"Cannot transfer {_name(blocked)} across changed attributes or package inputs", set(), {}
    overlaps = [
        (old, path, base, current, incoming, actual)
        for old, path, base, current, incoming, actual in pending
        if base is not None
        and current is not None
        and incoming is not None
        and base.mode == current.mode == incoming.mode
        and base.mode in _REGULAR
        and _trivial(base, current, incoming) is _NO_PROOF
    ]
    if not overlaps:
        return None, set(), {}
    paths = {path for _, path, *_ in overlaps}
    if external_attributes():
        return None, paths, {}
    active = _active_path_attributes(work, candidate, paths)
    translated = {old: path for old, path, *_ in overlaps if path not in active}
    if translated:
        active.update(translated[old] for old in _active_path_attributes(work, previous, set(translated)))
    wanted = {
        entry.oid
        for _, path, base, current, incoming, actual in overlaps
        if path not in active
        for entry in (base, current, incoming, actual if actual is not None and actual.mode == base.mode else None)
        if entry is not None
    }
    missing = wanted - blob_proofs.keys()
    if missing:
        sizes = blob_sizes(work, missing)
        if sizes.keys() != missing:
            raise GitError("Cannot stat all pinned object replay blobs")
        if max(sizes.values()) > _MAX_OBJECT_PROOF_BLOB or (
            sum(sizes.values()) + sum(map(len, blob_proofs.values())) > _MAX_OBJECT_PROOF_BYTES
        ):
            return "Object replay text proof exceeds the blob budget", set(), {}
        contents = _blobs(work, missing)
        if any(len(data) != sizes[oid] for oid, data in contents.items()):
            raise GitError("Pinned object replay blob size changed during verification")
        blob_proofs.update(contents)
    return None, active, blob_proofs


def _audit_pick(
    work: Path,
    previous: str | None,
    before: str,
    candidate: str,
    old_diff: dict[bytes, tuple[Stage | None, Stage | None]],
    new_diff: dict[bytes, tuple[Stage | None, Stage | None]],
    approved: set[bytes],
    semantic_paths: set[bytes],
    *,
    scratch: Path | None = None,
    external_attributes: Callable[[], bool] | None = None,
    blob_proofs: dict[str, bytes] | None = None,
) -> tuple[list[Resolution], str | None]:
    renames = (
        _rename_projection(work, previous, before) if previous and new_diff.keys() - old_diff.keys() - approved else {}
    )
    projection = {path: renames.get(path, path) for path in old_diff}
    targets = Counter(projection.values())
    if extra := new_diff.keys() - set(projection.values()) - approved:
        return (
            [],
            f"Replay introduced unaccounted path {_name(min(extra))} outside the original change and resolved scope",
        )
    paths = [(old, new) for old, new in projection.items() if new not in approved]
    if not paths:
        return [], None
    prior = _entries(work, before, (new for _, new in paths if new not in new_diff))
    edits = []
    unknown: list[bytes] = []
    pending: list[_PathDelta] = []
    for old_path, path in paths:
        if targets[path] > 1:
            # Two original paths project onto one replayed path; separate proofs would compete.
            unknown.append(path)
            continue
        base, incoming = old_diff[old_path]
        current, actual = new_diff.get(path, (prior.get(path), prior.get(path)))
        if base != current or incoming != actual:
            pending.append((old_path, path, base, current, incoming, actual))
    blobs: dict[str, bytes] | None = None
    active: set[bytes] = set()
    if pending and previous and external_attributes is not None:
        reason, active, blobs = _object_pick_inputs(
            work, previous, before, candidate, pending, external_attributes, {} if blob_proofs is None else blob_proofs
        )
        if reason:
            return [], reason
    for old_path, path, base, current, incoming, actual in pending:
        if blobs is None and base == current and previous:
            dependencies = tuple(_ancestors(path, _DEPENDENCIES))
            if _entries(work, previous, dependencies) != _entries(work, before, dependencies):
                return [], f"Cannot transfer {_name(path)} across changed attributes or package inputs"
        blocked = path in active
        if blobs is None and _trivial(base, current, incoming) is _NO_PROOF:
            blocked = _attribs_active(work, candidate, path) or bool(
                previous and _attribs_active(work, previous, old_path)
            )
        expected = _regular_merge(
            work,
            path,
            base,
            current,
            incoming,
            attrs_changed=blocked,
            scratch=scratch,
            proven_blobs=blobs,
        )
        if isinstance(expected, _NoProof):
            unknown.append(path)
        elif not _matches(work, actual, expected, blobs):
            edits.append(_edit(path, expected, "pick-sibling"))
    if unknown:
        unknown = list(dict.fromkeys(unknown))
        semantic_paths.update(unknown)
        return [], "Unproven replay result at " + ", ".join(map(_name, unknown))
    return edits, None


@lru_cache(maxsize=4)
def _writer_index(work: Path, plan: Plan) -> tuple[dict[bytes, str], set[bytes]]:
    """Map each path to its last replayed writer, flagging paths whose writers crossed."""
    if not plan.pure_reorder or not plan.order or plan.merges:
        return {}, set()
    rows = _git(
        work,
        "log",
        "--no-walk=unsorted",
        "--stdin",
        "--format=%H",
        "--no-notes",
        "--no-show-signature",
        "--no-decorate",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--root",
        "--raw",
        "-r",
        "-z",
        input_bytes=("\n".join(plan.order) + "\n").encode("ascii"),
    ).stdout
    paths: dict[str, list[bytes]] = {}
    tokens = iter(rows.split(b"\0"))
    commit = ""
    for token in tokens:
        token = token.lstrip(b"\n")
        if not token:
            continue
        if token.startswith(b":"):
            paths[commit].append(next(tokens))  # Path position, not text: leading newlines and colons are literal.
        else:
            commit = token.decode("ascii")
            paths[commit] = []
    if paths.keys() != set(plan.order):
        raise GitError("Path history does not match the pinned reorder plan")
    old_order = {oid: i for i, oid in enumerate(plan.commits)}
    writers: dict[bytes, str] = {}
    crossed: set[bytes] = set()
    for oid in plan.order:
        for path in paths[oid]:
            if (previous := writers.get(path)) is not None and old_order[previous] > old_order[oid]:
                crossed.add(path)
            writers[path] = oid
    return writers, crossed


def reorder_final_writers(work: Path, plan: Plan, paths: Iterable[bytes]) -> dict[bytes, str]:
    """Return the last commit that actually writes each requested path in a linear pure reorder."""
    writers, _ = _writer_index(work, plan)
    return {path: writers[path] for path in paths if path in writers}


def reorder_tip_paths(work: Path, plan: Plan, original: str, paths: Iterable[bytes]) -> set[bytes]:
    """Limit source-tip projection authority to interacting reordered paths at their last writer."""
    writers, crossed = _writer_index(work, plan)
    return {path for path in paths if path in crossed and writers.get(path) == original}


def _reorder_edits(
    work: Path,
    state_dir: Path,
    plan: Plan,
    original: str,
    candidate: str,
    parent: str,
    touched: Iterable[bytes],
    approved: set[bytes],
) -> tuple[list[Resolution], set[bytes]]:
    if not plan.pure_reorder:
        return [], set()
    from .rebase_oracle import reorder_paths
    from .rebase_reorder import reorder_roundtrips

    # Only the actual owner may restore a crossed change, after an explicit
    # ruling or the proved and attested inverse on its replay parent.
    allowed = {
        path
        for path, owner in reorder_final_writers(work, plan, reorder_paths(state_dir, original)).items()
        if owner == original
    }
    eligible = reorder_tip_paths(work, plan, original, touched)
    scope = allowed | eligible
    if not scope:
        return [], set()
    wanted, actual = _entries(work, plan.source, scope), _entries(work, candidate, scope)
    residue = {path for path in scope if wanted.get(path) != actual.get(path)}
    automatic = (residue & allowed) - approved
    roundtrips = reorder_roundtrips(work, state_dir, plan, original, parent, residue & eligible - approved - automatic)
    edits = [roundtrips[path].resolution(path) for path in sorted(roundtrips)]
    edits.extend(_edit(path, wanted.get(path), "reorder-owner") for path in sorted(automatic))
    return edits, residue - automatic - roundtrips.keys()


def _replace_tree(
    work: Path, state_dir: Path, tree: str, edits: Sequence[Resolution]
) -> tuple[str, dict[bytes, Stage | None]]:
    """Build a scoped tree in a disposable index, never the checkout's own index."""
    entries: dict[bytes, Stage | None] = {}
    with tempfile.TemporaryDirectory(prefix="repair-", dir=state_dir) as temp:
        index = Path(temp) / "index"
        _git(work, "read-tree", tree, index_file=index)
        updates = bytearray()
        zero = b"0" * len(tree)
        for edit in sorted(edits, key=lambda item: item.mode is not None):
            if edit.mode is None:
                mode, oid = b"0", zero
                entries[edit.path] = None
            else:
                mode = edit.mode.encode()
                if edit.data is not None:
                    oid = _git(work, "hash-object", "-w", "--stdin", input_bytes=edit.data).stdout.strip()
                elif edit.oid is not None:
                    oid = edit.oid.encode("ascii")
                else:
                    raise GitError(f"Missing repair blob for {_name(edit.path)}")
                entries[edit.path] = Stage(edit.mode, oid.decode("ascii"))
            updates.extend(mode + b" " + oid + b"\t" + edit.path + b"\0")
        _git(work, "update-index", "-z", "--index-info", input_bytes=bytes(updates), index_file=index)
        repaired = _git(work, "write-tree", index_file=index).stdout.decode().strip()
    return repaired, entries


def _checkpoint_repair(
    work: Path, state_dir: Path, original: str, head: str, edits: Sequence[Resolution], *, reviewed: bool
) -> None:
    current, _, parents = _head(work)
    if current != head or not _checkpoint_guard(work, head)():
        raise GitError("Private checkpoint changed before its scoped repair could be applied")
    repaired, entries = _replace_tree(work, state_dir, head, edits)
    receipts = (
        {
            path.hex(): {
                "mode": entry.mode if entry else None,
                "oid": entry.oid if entry else None,
                "driver": "checkpoint-oracle",
            }
            for path, entry in entries.items()
        }
        if reviewed
        else {}
    )
    write_json(
        state_dir / "checkpoint-repair.json",
        {
            "original": original,
            "head": head,
            "parents": parents,
            "tree": repaired,
            "reviewed": receipts,
        },
    )
    _recover_review(work, state_dir, original)


def _recover_review(work: Path, state_dir: Path, original: str) -> None:
    journal = state_dir / "checkpoint-repair.json"
    if not journal.exists():
        return
    record = _read_json(journal)
    if (
        record["original"] != original
        or _git(work, "symbolic-ref", "-q", "HEAD", allow_exit_codes=(1,)).returncode != 1
    ):
        raise GitError("Checkpoint repair is no longer at its owned detached action")
    head, tree, parents = _head(work)
    target = record["tree"]
    if parents != tuple(record["parents"]) or (head != record["head"] and tree != target):
        raise GitError("Private checkpoint changed during repair")
    if tree != target:
        if _checkpoint_guard(work, head)():
            _git(work, "read-tree", "-m", "-u", head, target)
        elif (
            _git(
                work, "diff", "--cached", "--quiet", "--no-ext-diff", "--no-textconv", target, allow_exit_codes=(1,)
            ).returncode
            or not ordinary_index_entries(_git(work, "ls-files", "-v", "-z").stdout)
            or _git(work, "diff", "--quiet", "--no-ext-diff", "--no-textconv", allow_exit_codes=(1,)).returncode
            or _git(work, "ls-files", "--others", "--exclude-standard", "-z").stdout
        ):
            raise GitError("Private index or worktree diverged during checkpoint repair")
        _git(work, "commit", "--amend", "--no-edit", "--no-verify", "--allow-empty")
    current, final_tree, final_parents = _head(work)
    if (final_tree, final_parents) != (target, parents) or not _checkpoint_guard(work, current)():
        raise GitError("Private checkpoint repair did not produce the reviewed tree")
    if record["reviewed"]:
        path = state_dir / "resolutions" / f"{original}.json"
        _write_json(path, (_read_json(path) or {}) | record["reviewed"])
    journal.unlink()


def apply_checkpoint_review(
    work: Path,
    state_dir: Path,
    original: str,
    head: str,
    paths: set[bytes],
    edits: Sequence[Resolution],
) -> None:
    """Apply only the current verifier's named, preimage-bound paths and journal their acceptance."""
    if len(edits) != len(paths) or {edit.path for edit in edits} != paths:
        raise GitError("Checkpoint review did not cover precisely the requested paths")
    entries = _entries(work, head, paths)
    if any(entries.get(edit.path) != edit.expected for edit in edits):
        raise GitError("Checkpoint review is not bound to the candidate's exact path entries")
    _checkpoint_repair(work, state_dir, original, head, edits, reviewed=True)


def _applicable_checks(root: Path, config: CommitConfig, changed: set[bytes]) -> list[RebaseCheck]:
    if not changed or not config.rebase_checks:
        return []
    root = root.resolve()
    return [
        check
        for check in config.rebase_checks
        if check.repo.resolve() == root
        and any(
            prefix == b"." or path == prefix or path.startswith(prefix + b"/")
            for prefix in map(os.fsencode, check.paths)
            for path in changed
        )
    ]


def _check_spec(check: RebaseCheck) -> dict[str, Any]:
    return {**asdict(check), "repo": str(check.repo), "paths": list(check.paths), "argv": list(check.argv)}


def _registry(root: Path, config: CommitConfig) -> list[dict[str, Any]]:
    if not config.rebase_checks:
        return []
    root = root.resolve()
    return [_check_spec(check) for check in config.rebase_checks if check.repo.resolve() == root]


def _run_check(
    work: Path, state_dir: Path, check: RebaseCheck, candidate: str, tree: str, guard: Callable[[], bool]
) -> dict[str, Any]:
    result: dict[str, Any] = {"spec": _check_spec(check), "commit": candidate, "tree": tree, "status": None}
    root = work.resolve()
    cwd = (root / check.cwd).resolve()
    path = os.pathsep.join(
        str(p)
        for entry in os.get_exec_path()
        if os.path.isabs(entry)
        if not (p := Path(entry).resolve()).is_relative_to(root)
    )
    argv = check.argv
    executable = shutil.which(argv[0], path=path) if "/" not in argv[0] or os.path.isabs(argv[0]) else None
    tool = Path(executable).resolve() if executable else None
    if not cwd.is_relative_to(root) or not cwd.is_dir():
        return {**result, "outcome": "blocked", "detail": f"invalid check cwd {check.cwd!r}"}
    if tool is None or tool.name in _SHELLS or tool.is_relative_to(root):
        return {**result, "outcome": "blocked", "detail": f"unavailable or unsafe executable {argv[0]!r}"}
    result["executable"] = str(tool)
    try:
        with tempfile.TemporaryDirectory(prefix="check-", dir=state_dir) as sandbox, tempfile.TemporaryFile() as output:
            env = {
                "PATH": path,
                "HOME": sandbox,
                "XDG_CONFIG_HOME": sandbox,
                "XDG_CACHE_HOME": sandbox,
                "TMPDIR": sandbox,
                "PYTHONPYCACHEPREFIX": sandbox,
                "CARGO_TARGET_DIR": sandbox,
                "LANG": "C.UTF-8",
                "CI": "1",
                "GIT_TERMINAL_PROMPT": "0",
                "PIP_NO_INDEX": "1",
                "CARGO_NET_OFFLINE": "true",
                "npm_config_offline": "true",
            }
            with subprocess.Popen(
                (str(tool), *argv[1:]),
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as process:
                try:
                    result["status"] = process.wait(timeout=check.timeout)
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    # Also stops background children that would otherwise outlive the guard.
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
            if result["status"] is None:
                return {
                    **result,
                    "status": process.returncode,
                    "outcome": "blocked",
                    "detail": f"timed out after {check.timeout}s",
                }
            output.seek(max(0, output.tell() - 32_768))
            tail = output.read()
    except OSError as exc:
        return {**result, "outcome": "blocked", "detail": str(exc)}
    if not guard():
        return {**result, "outcome": "invalidated", "detail": "check changed HEAD, index or worktree"}
    if result["status"] != 0:
        reason = f"exit {result['status']}"
    elif _NO_TESTS.search(tail):
        reason = "no tests discovered or run"
    else:
        return {**result, "outcome": "passed"}
    detail = tail[-1200:].decode("utf-8", "replace").strip()
    return {**result, "outcome": "failed", "detail": f"{reason}: {detail}" if detail else reason}


def _verify_scope(
    work: Path,
    state_dir: Path,
    root: Path,
    plan: Plan,
    original: str,
    config: CommitConfig,
    changed: set[bytes],
    candidate: str,
    tree: str,
    record: dict[str, Any],
    record_path: Path,
    semantic_paths: set[bytes] | None = None,
    *,
    manifest_proofs: dict[tuple[bytes, str], str | None] | None = None,
    ensure_clean: bool = True,
    policy: Callable[[], None] | None = None,
) -> str | None:
    from .rebase_oracle import check_rulings
    from .rebase_producers import verify_produced

    checks = _applicable_checks(root, config, changed)
    previous = (_read_json(record_path) if checks else None) or {}
    previous_checks = (
        previous.get("checks", ())
        if all(previous.get(key) == value for key, value in record.items() if key != "passed")
        else ()
    )
    record["checks"] = results = []

    def blocked(reason: str) -> str:
        record["failure"] = reason
        _write_json(record_path, record)
        return reason

    rulings = (
        check_rulings(work, state_dir, original, candidate)
        if semantic_paths is None
        else check_rulings(work, state_dir, original, candidate, failed_paths=semantic_paths)
    )
    if rulings:
        return blocked("Replay ruling failed: " + "; ".join(rulings))
    if error := _manifests(work, tree, changed, manifest_proofs if manifest_proofs is not None else {}):
        return blocked(error)

    guard: Callable[[], bool] | None = None
    dirty = "Scoped validation changed the private checkpoint; inspect/reset it before continuing"
    drivers = config.rebase_drivers
    if (
        changed
        and drivers.bound_repo is not None
        and any("replay" in driver.phases for driver in (*drivers.generators, *drivers.codecs))
    ):
        guard = _checkpoint_guard(work, candidate, policy)
        if not guard():
            return blocked(dirty)
        stop = Stop(work, state_dir, plan, "replay", original, ())
        if stop.head != candidate:
            return blocked(dirty)
        if error := verify_produced(stop, tuple(sorted(changed)), config):
            return blocked(error)
        if not guard():
            return blocked(dirty)
    for index, check in enumerate(checks):
        spec = _check_spec(check)
        result = next(
            (
                old
                for old in previous_checks
                if (old["spec"], old["outcome"], old["status"], old["commit"], old["tree"])
                == (spec, "passed", 0, candidate, tree)
            ),
            None,
        )
        ran = result is None
        if result is None:
            if guard is None:
                guard = _checkpoint_guard(work, candidate, policy)
                if not guard():
                    return blocked(dirty)
            result = _run_check(work, state_dir, check, candidate, tree, guard)
        results.append(result)
        if result["outcome"] != "passed":
            _write_json(record_path, record)
            return f"Targeted check {check.name!r} {result['outcome']}: {result['detail']}"
        if ran and index + 1 < len(checks):
            _write_json(record_path, record)
    if ensure_clean and guard is None and not _checkpoint_guard(work, candidate)():
        return blocked(dirty)
    record["passed"] = True
    _write_json(record_path, record)
    return None


def _included(plan: Plan) -> set[str]:
    return set(plan.commits) if plan.preserve_merges else set(plan.commits) - set(plan.merges)


def _linear_object_plan(plan: Plan) -> bool:
    commits = plan.commits
    return (
        plan.action == "replay"
        and not (plan.order or plan.merges or plan.pure_reorder)
        and bool(commits)
        and commits[-1] == plan.source
        and len(set(commits)) == len(commits)
    )


def _object_settings(work: Path, root: Path, plan: Plan, config: CommitConfig) -> bool:
    if not _linear_object_plan(plan) or config.gpg_sign or _registry(root, config):
        return False
    drivers = config.rebase_drivers.for_repo(root)
    if any("replay" in driver.phases for driver in (*drivers.generators, *drivers.codecs)):
        return False
    configured = _git(work, "config", "--bool", "--get", "commit.gpgsign", allow_exit_codes=(1,))
    return configured.stdout.strip() != b"true"


def _pick_disposition(old_tree: str, old_parent_tree: str, tree: str, parent_tree: str) -> str:
    if old_tree == old_parent_tree:
        return "original-empty"
    return "became-empty" if tree == parent_tree else "produced"


def _checkpoint_record(
    original: str,
    oid: str,
    tree: str,
    parents: tuple[str, ...],
    before: str,
    original_parents: tuple[str, ...],
    disposition: str,
    registry: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "original": original,
        "commit": oid,
        "tree": tree,
        "parents": list(parents),
        "before": before,
        "original_parents": list(original_parents),
        "disposition": disposition,
        "registry": registry,
        "passed": False,
    }


def _prove_structural(
    work: Path,
    plan: Plan,
    pick: ObjectPick,
    old: _Delta,
    actual: _Delta,
    attrs: Callable[[str, set[bytes]], dict[bytes, PathAttrs]],
) -> dict[str, dict[str, str]] | None:
    """An engine receipt may exempt a path from the ordinary pick audit only after exact proof."""
    if not pick.resolutions:
        return {}
    from .rebase_drivers import structural_merge

    paths = {edit.path for edit in pick.resolutions}
    if len(paths) != len(pick.resolutions) or not paths <= old.keys():
        return None
    controls = {attr for path in paths for attr in _ancestors(path, (b".gitattributes",))}
    if not controls.isdisjoint(old) or not controls.isdisjoint(actual):
        return None
    origins = dict.fromkeys((pick.original_parent, pick.original, plan.cut, plan.source, plan.target, pick.tree))
    policy = attrs(pick.parent, paths)
    if any(attrs(oid, paths) != policy for oid in origins if oid != pick.parent):
        return None
    unchanged = _entries(work, pick.parent, paths - actual.keys())
    inputs: dict[bytes, tuple[Stage, Stage, Stage, Stage]] = {}
    for edit in pick.resolutions:
        path = edit.path
        base, incoming = old[path]
        current, result = actual.get(path, (unchanged.get(path), unchanged.get(path)))
        if (
            edit.data is not None
            or edit.mode not in _REGULAR
            or base is None
            or current is None
            or incoming is None
            or result is None
            or not base.mode == current.mode == incoming.mode == result.mode == edit.mode
            or result.oid != edit.oid
            or _trivial(base, current, incoming) is not _NO_PROOF
        ):
            return None
        inputs[path] = base, current, incoming, result
    blobs = _blobs(work, (entry.oid for sides in inputs.values() for entry in sides))
    receipts = {}
    for edit in pick.resolutions:
        path = edit.path
        base, current, incoming, result = inputs[path]
        proof = structural_merge(path, blobs[base.oid], blobs[current.oid], blobs[incoming.oid], policy[path])
        if proof != (blobs[result.oid], edit.driver):
            return None
        receipts[path.hex()] = {"mode": result.mode, "oid": result.oid, "driver": edit.driver}
    return receipts


class CheckpointVerifier:
    """Run-local proofs from immutable Git objects; never cache a live clean status."""

    def __init__(
        self, work: Path, state_dir: Path, plan: Plan, config: CommitConfig, *, root: Path | None = None
    ) -> None:
        self.work = work
        self.state_dir = state_dir
        self.plan = plan
        self.config = config
        self.root = root or work
        self.included = _included(plan)
        self.metadata: dict[str, tuple[str, tuple[str, ...]]] = {}
        self.source_deltas: dict[_TreePair, _Delta] = {}
        self.manifest_proofs: dict[tuple[bytes, str], str | None] = {}
        self.empty_tree: str | None = None
        self._object_enabled: bool | None = None
        self._object_count = 0
        self._object_parent = plan.target
        self._object_candidates: set[str] = {plan.target}
        self._object_attrs: dict[str, dict[bytes, PathAttrs]] = {}
        self._external_attributes: bool | None = None

    def _has_external_attributes(self) -> bool:
        # The caller seals the private config and out-of-tree attributes for
        # the entire speculative run.
        if self._external_attributes is None:
            self._external_attributes = _non_tree_attributes(self.work)
        return self._external_attributes

    def _attrs(self, oid: str, paths: set[bytes]) -> dict[bytes, PathAttrs]:
        tree = self.metadata[oid][0] if oid in self.metadata else oid
        known = self._object_attrs.setdefault(tree, {})
        if missing := paths - known.keys():
            known.update(read_attrs(self.work, missing, source=tree))
        return {path: known[path] for path in paths}

    def verify_object(
        self, pick: ObjectPick, *, commit: Callable[[str], str], policy: Callable[[str], None]
    ) -> str | None:
        """Prove the next pick before creating its commit or admitting a dependent action."""
        if self._object_enabled is None:
            self._object_enabled = _object_settings(self.work, self.root, self.plan, self.config)
        plan, work, state_dir = self.plan, self.work, self.state_dir
        index = self._object_count
        if not self._object_enabled or index >= len(plan.commits):
            return None
        original, parent, original_parent = pick.original, pick.parent, pick.original_parent
        if original != plan.commits[index] or parent != self._object_parent:
            return None
        if not self.metadata:
            self.metadata.update(_commit_metadata(work, (*plan.commits, plan.cut, plan.target)))
        original_tree, original_parents = self.metadata[original]
        if (
            original_parents != (original_parent,)
            or (index and original_parent != plan.commits[index - 1])
            or (not index and original_parent != plan.cut and not _reachable(work, original_parent, plan.cut))
        ):
            return None

        tree = pick.tree
        old, merged_scope, actual = self.deltas(original, original_parents, parent, tree)
        resolutions = _prove_structural(work, plan, pick, old, actual, self._attrs)
        if resolutions is None:
            return None
        approved = {edit.path for edit in pick.resolutions}
        blob_proofs: dict[str, bytes] = {}
        edits, reason = _audit_pick(
            work,
            original_parent,
            parent,
            tree,
            old,
            actual,
            approved,
            set(),
            scratch=state_dir,
            external_attributes=self._has_external_attributes,
            blob_proofs=blob_proofs,
        )
        if reason:
            return None
        parent_tree = self.metadata[parent][0]
        if edits:
            repaired, expected = _replace_tree(work, state_dir, tree, edits)
            delta = _diff(work, tree, repaired)
            if delta.keys() != expected.keys() or any(delta[path][1] != entry for path, entry in expected.items()):
                return None
            tree = repaired
            actual = _diff(work, parent_tree, tree)
            # Recheck after a repair too: in particular repairing an attribute file can
            # invalidate evidence used when auditing another path in the same action.
            if resolutions and resolutions != _prove_structural(
                work, plan, replace(pick, tree=tree), old, actual, self._attrs
            ):
                return None
            unproved, reason = _audit_pick(
                work,
                original_parent,
                parent,
                tree,
                old,
                actual,
                approved,
                set(),
                scratch=state_dir,
                external_attributes=self._has_external_attributes,
                blob_proofs=blob_proofs,
            )
            if reason or unproved:
                return None

        if _manifests(work, tree, merged_scope | actual.keys() | approved, self.manifest_proofs):
            return None
        policy(tree)
        candidate = commit(tree)
        if not _valid_oid(candidate, len(parent)) or candidate in self._object_candidates:
            raise GitError(f"Object replay did not retain a distinct commit for {original}")
        if _commit_metadata(work, (candidate,)).get(candidate) != (tree, (parent,)):
            raise GitError(f"Object replay commit {candidate} has unexpected tree or ordered parents")
        self.remember(candidate, tree, (parent,))
        record = _checkpoint_record(
            original,
            candidate,
            tree,
            (parent,),
            parent,
            original_parents,
            _pick_disposition(original_tree, self.metadata[original_parent][0], tree, parent_tree),
            [],
        )
        if resolutions:
            _write_json(state_dir / "resolutions" / f"{original}.json", resolutions)
        _write_json(
            state_dir / "checkpoints" / f"{original}.json",
            record | {"checks": [], "passed": True, "resolutions": resolutions},
        )
        self._object_count += 1
        self._object_parent = candidate
        self._object_candidates.add(candidate)
        return candidate

    def verify(
        self,
        original: str,
        action: Callable[[], NativeAction],
        *,
        semantic_paths: set[bytes] | None = None,
        before_verify: Callable[[NativeAction], None] | None = None,
    ) -> tuple[NativeReceipt | None, str | None]:
        """Stage an immutable receipt; the native runner must guard the live state before continuing."""
        return self._verify(original, action, semantic_paths, before_verify, ensure_clean=False)

    def _verify(
        self,
        original: str,
        action: Callable[[], NativeAction],
        semantic_paths: set[bytes] | None,
        before_verify: Callable[[NativeAction], None] | None,
        *,
        ensure_clean: bool,
    ) -> tuple[NativeReceipt | None, str | None]:
        if original not in self.included:
            return None, f"Unexpected native checkpoint for unselected commit {original}"
        try:
            self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            _recover_review(self.work, self.state_dir, original)
            current = action()
            if current.original != original:
                return None, f"Expected the native checkpoint for {original}, got {current.original}"
            return _verify_checkpoint(self, current, semantic_paths, before_verify, ensure_clean=ensure_clean)
        except (LgitError, OSError, ValueError, KeyError) as exc:
            return None, f"Cannot verify private checkpoint {original}: {exc}"

    def deltas(
        self, original: str, parents: tuple[str, ...], before: str, tree: str
    ) -> tuple[_Delta, set[bytes], _Delta]:
        pinned = (original, before, *parents)
        if not self.metadata:
            pinned = (*self.included, self.plan.target, self.plan.cut, *pinned)
        self.metadata.update(_commit_metadata(self.work, (oid for oid in pinned if oid not in self.metadata)))
        original_tree, original_parents = self.metadata[original]
        if original_parents != parents:
            raise GitError(f"Original ordered parents changed at {original}")

        source = tuple((self.metadata[parent][0], original_tree) for parent in original_parents)
        if not source:
            if self.empty_tree is None:
                self.empty_tree = (
                    _git(self.work, "hash-object", "-t", "tree", "--stdin", input_bytes=b"").stdout.decode().strip()
                )
            source = ((self.empty_tree, original_tree),)
        actual = (self.metadata[before][0], tree)
        cached = self.source_deltas
        missing = tuple(pair for pair in dict.fromkeys((*source, actual)) if pair[0] != pair[1] and pair not in cached)
        deltas = _diff_pairs(self.work, missing)

        def delta(pair: _TreePair) -> _Delta:
            if pair[0] == pair[1]:
                return {}
            return cached[pair] if pair in cached else deltas[pair]

        # Only keep the latest source deltas for a semantic review/retry, not the whole history's diffs.
        old = delta(source[0])
        merged_scope = set(old)
        for pair in source[1:]:
            merged_scope.update(delta(pair))
        self.source_deltas = {pair: delta(pair) for pair in source if pair[0] != pair[1]}
        return old, merged_scope, delta(actual)

    def remember(self, oid: str, tree: str, parents: tuple[str, ...]) -> None:
        pinned = (tree, parents)
        if self.metadata.setdefault(oid, pinned) != pinned:
            raise GitError(f"Candidate {oid} does not match its pinned commit metadata")


def verify_checkpoint(
    work: Path,
    state_dir: Path,
    plan: Plan,
    original: str,
    config: CommitConfig,
    *,
    root: Path | None = None,
    semantic_paths: set[bytes] | None = None,
) -> str | None:
    """Verify a standalone checkpoint, including the live private state."""
    verifier = CheckpointVerifier(work, state_dir, plan, config, root=root)
    _, reason = verifier._verify(
        original,
        lambda: native_action(work, state_dir, plan, original),
        semantic_paths,
        None,
        ensure_clean=True,
    )
    return reason


def _verify_checkpoint(
    verifier: CheckpointVerifier,
    action: NativeAction,
    semantic_paths: set[bytes] | None,
    before_verify: Callable[[NativeAction], None] | None,
    *,
    ensure_clean: bool,
) -> tuple[NativeReceipt | None, str | None]:
    work, state_dir, plan = verifier.work, verifier.state_dir, verifier.plan
    root, config, original = verifier.root, verifier.config, action.original
    candidate, tree, parents = action.candidate, action.tree, action.current_parents
    empty_outcomes = {"became-empty", "already-upstream"}
    if action.disposition not in {"produced", "original-empty", *empty_outcomes} or candidate == action.before:
        return None, f"Expected a retained commit for {original}; native action was {action.disposition}"
    if parents != action.expected_parents or not parents or parents[0] != action.before:
        return None, f"Incorrect ordered parents for {original}: expected {action.expected_parents}, got {parents}"
    if before_verify is not None:
        before_verify(action)
    old, merged_scope, actual = verifier.deltas(original, action.original_parents, action.before, tree)
    if action.kind == "pick" and (not old) != (action.disposition == "original-empty"):
        return None, f"Unexpected original-empty disposition at {original}"
    if action.kind == "pick" and old and (not actual) != (action.disposition in empty_outcomes):
        return None, f"Unexpected became-empty disposition at {original}"
    approved = _approved(state_dir, original)
    entries = _entries(work, tree, approved)
    if mismatch := next((path for path, entry in approved.items() if entries.get(path) != entry), None):
        return None, f"The checkpoint does not contain the staged resolution for {_name(mismatch)}"
    from .rebase_producers import is_regenerated

    reorder, residue = _reorder_edits(work, state_dir, plan, original, candidate, action.before, old, set(approved))
    unknown = semantic_paths if semantic_paths is not None else set()
    if residue:
        unknown.update(residue)
        return (
            None,
            "Unproven replay result at "
            + ", ".join(map(_name, sorted(residue)))
            + ": last writer in a pure reorder differs from the original endpoint; decide how this commit owns the adaptation",
        )
    audited = approved.keys() | {edit.path for edit in reorder}
    # `_verify_scope` proves these exact bytes by regenerating them at the checkpoint.
    audited.update(path for path in actual if is_regenerated(config, path))
    if plan.pure_reorder and action.kind == "pick" and old:
        from .rebase_reorder import has_crossed_ancestors, reorder_checkpoint_evidence

        if has_crossed_ancestors(work, plan, original):
            stop = Stop(work, state_dir, plan, "checkpoint", original, ())
            evidence = reorder_checkpoint_evidence(stop, action.before, tuple(old))
            checked = _entries(
                work, tree, (path for path, proof in evidence.items() if proof.choices and path in audited)
            )
            contents = _blobs(work, (stage.oid for stage in checked.values() if stage.mode in _REGULAR))
            failures = {
                path
                for path, stage in checked.items()
                if stage.oid in contents and evidence[path].violation(contents[stage.oid].decode("utf-8", "replace"))
            }
            risks = failures | {path for path, proof in evidence.items() if proof.risk and path not in audited}
            if risks:
                unknown.update(risks)
                return (
                    None,
                    "Earlier replay needs local adaptation to the parent API at "
                    + ", ".join(map(_name, sorted(risks))),
                )
    previous = action.original_parents[0] if action.original_parents else None

    def audit(repaired: set[bytes]) -> tuple[list[Resolution], str | None]:
        if action.kind == "merge":
            scope = merged_scope | actual.keys() | repaired
            return _audit_merge(work, original, candidate, action, scope, audited, unknown)
        return _audit_pick(work, previous, action.before, candidate, old, actual, audited, unknown)

    edits, reason = audit(set())
    if reason:
        return None, reason
    edits.extend(reorder)
    if edits:
        _checkpoint_repair(work, state_dir, original, candidate, edits, reviewed=False)
        candidate, tree, parents = _head(work)
        if parents != action.expected_parents:
            return None, f"Scoped repair changed the ordered parents of {original}"
        old_tree = action.tree
        action = replace(action, candidate=candidate, tree=tree, current_parents=parents)
        if before_verify is not None and tree != old_tree:
            before_verify(action)
        actual = _diff(work, verifier.metadata[action.before][0], tree)
        # Recheck the repaired tree: repairing an attribute or package file can invalidate
        # the evidence used to audit another path in the same action.
        unsettled, reason = audit({edit.path for edit in edits})
        if reason:
            return None, reason
        if unsettled:
            unknown.update(edit.path for edit in unsettled)
            return None, "Scoped repair left unproven replay results at " + ", ".join(
                _name(edit.path) for edit in sorted(unsettled, key=lambda edit: edit.path)
            )
    verifier.remember(candidate, tree, parents)
    record_path = state_dir / "checkpoints" / f"{original}.json"
    record = _checkpoint_record(
        original,
        candidate,
        tree,
        parents,
        action.before,
        action.original_parents,
        ("already-upstream" if action.disposition == "already-upstream" else "became-empty")
        if action.kind == "pick" and old and not actual
        else "produced"
        if action.kind == "pick" and old
        else action.disposition,
        _registry(root, config),
    )
    reason = _verify_scope(
        work,
        state_dir,
        root,
        plan,
        original,
        config,
        merged_scope | actual.keys() | audited,
        candidate,
        tree,
        record,
        record_path,
        semantic_paths,
        manifest_proofs=verifier.manifest_proofs,
        ensure_clean=ensure_clean,
        policy=(lambda: before_verify(action)) if before_verify is not None else None,
    )
    return (None, reason) if reason else (NativeReceipt(original, candidate, tree, parents), None)


def _reachable(work: Path, ancestor: str, descendant: str) -> bool:
    return _git(work, "merge-base", "--is-ancestor", ancestor, descendant, allow_exit_codes=(1,)).returncode == 0


def _commit_metadata(work: Path, oids: Iterable[str]) -> dict[str, tuple[str, tuple[str, ...]]]:
    selected = tuple(dict.fromkeys(oids))
    if not selected:
        return {}
    info = _git(
        work,
        "log",
        "--no-walk=unsorted",
        "--stdin",
        "--format=%H %T %P",
        "--no-notes",
        "--no-show-signature",
        "--no-decorate",
        input_bytes=("\n".join(selected) + "\n").encode(),
    ).stdout.decode()
    result = {}
    for line in info.splitlines():
        oid, tree, *parents = line.split()
        result[oid] = tree, tuple(parents)
    return result


def _valid_oid(value: Any, size: int) -> bool:
    return isinstance(value, str) and len(value) == size and re.fullmatch(r"[0-9a-f]+", value) is not None


def _object_json(file: Path) -> dict[str, Any]:
    if file.is_symlink():
        raise GitError(f"Unexpected symlink in object replay attestation: {file.name}")
    value = json.loads(file.read_bytes(), object_pairs_hook=_unambiguous_object)
    if not isinstance(value, dict):
        raise GitError(f"Malformed object replay attestation: {file.name}")
    return value


def _object_files(directory: Path) -> set[str]:
    if directory.is_symlink():
        raise GitError(f"Unexpected symlink in object replay attestation: {directory.name}")
    return {entry.name for entry in directory.iterdir()} if directory.exists() else set()


def _resolution_attested(work: Path, tree: str, receipts: dict[str, Any], path: Path, width: int) -> bool:
    if receipts != _object_json(path):
        return False
    expected = {}
    for key, row in receipts.items():
        name = bytes.fromhex(key)
        if (
            not name
            or b"\0" in name
            or name.hex() != key
            or not isinstance(row, dict)
            or row.keys() != {"mode", "oid", "driver"}
            or not isinstance(row["mode"], str)
            or row["mode"] not in _REGULAR
            or not _valid_oid(row["oid"], width)
            or not isinstance(row["driver"], str)
            or not row["driver"]
        ):
            return False
        expected[name] = Stage(row["mode"], row["oid"])
    return expected == _entries(work, tree, expected)


def object_candidates(state_dir: Path, plan: Plan) -> dict[str, str] | None:
    """Read the promoted object map, never interpreting a malformed series as native."""
    backend = state_dir / "object-replay"
    if not os.path.lexists(backend):
        return None
    if any(os.path.lexists(state_dir / name) for name in ("native", "checkpoints", "checkpoint-repair.json")) or (
        _object_files(state_dir / "resolutions") - {"staged.json", "unstaged.json"}
    ):
        raise GitError("Private result mixes native and object replay attestations")
    if backend.is_symlink():
        raise GitError("Private object replay attestation is not an owned directory")
    series = _object_json(backend / "series.json")
    candidates = series.get("candidates")
    width = len(plan.target)
    if (
        not _linear_object_plan(plan)
        or type(series.get("version")) is not int
        or not isinstance(candidates, list)
        or len(candidates) != len(plan.commits)
        or any(not _valid_oid(oid, width) for oid in candidates)
        or len(set(candidates)) != len(candidates)
        or plan.target in candidates
        or series
        != {
            "version": 1,
            "source": plan.source,
            "cut": plan.cut,
            "target": plan.target,
            "order": list(plan.commits),
            "candidates": candidates,
            "tip": candidates[-1],
        }
    ):
        raise GitError("Private object replay series does not match the pinned plan")
    return dict(zip(plan.commits, candidates, strict=True))


def _verify_object_series(
    work: Path,
    state_dir: Path,
    plan: Plan,
    config: CommitConfig,
    root: Path,
    candidate: str,
    tree: str,
    parents: tuple[str, ...],
) -> str | None:
    from .rebase_objects import verify_commit_metadata

    mapped = object_candidates(state_dir, plan)
    if mapped is None or mapped[plan.source] != candidate:
        return "Private object replay series does not match final HEAD"
    if not _object_settings(work, root, plan, config):
        return "Private object replay settings changed or are not eligible for object verification"
    backend = state_dir / "object-replay"
    width = len(plan.target)
    checkpoints, resolutions = backend / "checkpoints", backend / "resolutions"
    if _object_files(checkpoints) != {f"{oid}.json" for oid in plan.commits}:
        return "Private object replay did not record exactly the selected retained actions"
    resolution_files = _object_files(resolutions)
    metadata = _commit_metadata(work, (plan.cut, plan.target, *mapped, *mapped.values()))
    if metadata.get(candidate) != (tree, parents):
        return "Final HEAD no longer matches its checkpoint tree or ordered parents"
    oldest_parents = metadata[plan.commits[0]][1]
    if len(oldest_parents) != 1:
        return "Object replay does not begin at the pinned source range"
    (oldest_parent,) = oldest_parents
    if oldest_parent != plan.cut and not _reachable(work, oldest_parent, plan.cut):
        return "Object replay does not begin at the pinned source range"
    if oldest_parent not in metadata:
        metadata.update(_commit_metadata(work, (oldest_parent,)))
    original_parent, parent = oldest_parent, plan.target
    for original, oid in mapped.items():
        original_tree, original_parents = metadata[original]
        actual_tree, actual_parents = metadata[oid]
        if original_parents != (original_parent,) or actual_parents != (parent,):
            return f"Object replay has incorrect ordered parents for {original}"
        disposition = _pick_disposition(original_tree, metadata[original_parent][0], actual_tree, metadata[parent][0])
        record = _object_json(checkpoints / f"{original}.json")
        receipts = record.get("resolutions")
        expected = _checkpoint_record(
            original, oid, actual_tree, (parent,), parent, (original_parent,), disposition, []
        )
        if (
            record.get("passed") is not True
            or not isinstance(receipts, dict)
            or record != expected | {"checks": [], "passed": True, "resolutions": receipts}
        ):
            return f"Object replay checkpoint no longer matches its attestation for {original}"
        if receipts:
            name = f"{original}.json"
            if name not in resolution_files or not _resolution_attested(
                work, actual_tree, receipts, resolutions / name, width
            ):
                return f"Object replay resolution no longer matches its checkpoint for {original}"
            resolution_files.remove(name)
        original_parent, parent = original, oid
    if resolution_files:
        return "Private object replay contains unexpected resolution attestations"
    if not verify_commit_metadata(work, tuple(mapped.items())):
        return "Private object replay did not preserve the selected commits' metadata"
    if not _checkpoint_guard(work, candidate)():
        return "Private result has unexpected index or worktree changes"
    return None


def verify_final(
    work: Path,
    state_dir: Path,
    plan: Plan,
    config: CommitConfig,
    *,
    root: Path | None = None,
) -> str | None:
    """Require the checkpoint map and attestations to cover the exact final DAG."""
    try:
        return _verify_final(work, state_dir, plan, config, root or work)
    except (GitError, OSError, ValueError, KeyError) as exc:
        return f"Cannot verify private rebase result: {exc}"


def _verify_final(work: Path, state_dir: Path, plan: Plan, config: CommitConfig, root: Path) -> str | None:
    candidate, tree, parents = _head(work)
    operations = ("rebase-merge", "rebase-apply", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "sequencer")
    git_paths = _git(
        work,
        "rev-parse",
        "--path-format=absolute",
        *(arg for operation in operations for arg in ("--git-path", operation)),
    ).stdout.splitlines()
    for operation, path in zip(operations, git_paths, strict=True):
        if Path(os.fsdecode(path)).exists():
            return f"Private sequencer is not finished ({operation})"
    if os.path.lexists(state_dir / "object-replay"):
        return _verify_object_series(work, state_dir, plan, config, root, candidate, tree, parents)
    if plan.pure_reorder:
        original_tree = _git(work, "rev-parse", f"{plan.source}^{{tree}}").stdout.decode().strip()
        if tree != original_tree:
            residue = _diff(work, plan.source, candidate)
            return "Pure reorder changed the original endpoint tree; unproven residue: " + ", ".join(
                _name(path) for path in sorted(residue)[:6]
            )
    if plan.action != "replay":
        if candidate != (plan.source if plan.action == "noop" else plan.target):
            return "Private HEAD is not the pinned fast-forward/no-op result"
        changed = set(_diff(work, plan.source, candidate))
        return _verify_scope(
            work,
            state_dir,
            root,
            plan,
            candidate,
            config,
            changed,
            candidate,
            tree,
            {"original": candidate, "commit": candidate, "tree": tree, "passed": False},
            state_dir / "forward-check.json",
        )
    if not _reachable(work, plan.target, candidate):
        return "Private result does not descend from the pinned destination"
    mapped: dict[str, tuple[str, ...]] = {}
    registry = _registry(root, config)
    included = _included(plan)
    native = native_candidates(state_dir)
    if native.keys() != included:
        return "Native replay did not record exactly the selected retained actions"
    metadata = _commit_metadata(work, (*included, *native.values()))
    for original in sorted(included):
        record = _read_json(state_dir / "checkpoints" / f"{original}.json")
        if not record or not record.get("passed") or record.get("original") != original:
            return f"Missing accepted checkpoint for {original}"
        if record["registry"] != registry:
            return f"Trusted check configuration changed since checkpoint {original}; its attestation is stale"
        oid = record["commit"]
        expected_parents = tuple(record["parents"])
        if native[original] != oid or metadata.get(oid) != (record["tree"], expected_parents):
            return f"Native candidate or ordered-parent attestation no longer matches checkpoint {original}"
        if metadata[original][1] != tuple(record["original_parents"]):
            return f"Original ordered-parent attestation no longer matches checkpoint {original}"
        if any(
            (check["commit"], check["tree"], check["outcome"], check["status"]) != (oid, record["tree"], "passed", 0)
            for check in record["checks"]
        ):
            return f"Stale targeted-check attestation for {original}"
        if oid in mapped:
            return f"Two retained commits mapped to {oid}; an empty or equivalent action was incorrectly skipped"
        mapped[oid] = expected_parents
        if oid == candidate and (record["tree"] != tree or mapped[oid] != parents):
            return "Final HEAD no longer matches its checkpoint tree or ordered parents"
    if candidate not in mapped and mapped:
        return "Final HEAD has no accepted checkpoint; a later amend or reset invalidated its attestation"
    if not mapped and candidate != plan.target:
        return "A replay without retained actions must end at the pinned destination"
    seen = set()
    pending = [candidate]
    while pending:
        oid = pending.pop()
        if oid not in seen:
            seen.add(oid)
            pending.extend(mapped.get(oid, ()))
    for oid in mapped.keys() - seen:
        if not _reachable(work, oid, candidate):
            return f"Verified checkpoint {oid} is not reachable from the final private result"
    if not _checkpoint_guard(work, candidate)():
        return "Private result has unexpected index or worktree changes"
    return None
