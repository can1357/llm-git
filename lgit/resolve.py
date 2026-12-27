"""Resolve selected conflicts in an existing Git operation without advancing it."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Sequence, Set
from dataclasses import dataclass, replace
from pathlib import Path

from .config import CommitConfig
from .conflict_solver import deterministic_resolutions, producer_resolutions, worker_resolutions
from .errors import LgitError
from .rebase_conflicts import rename_cohorts, unmerged
from .rebase_producers import is_produced, producer_scope
from .rebase_types import Conflict, LiveOperation, Plan, RebasePaused, Resolution, Stage, Stop
from .rebase_workspace_eol import TextPolicy, text_policy
from .rebase_workspace_git import PathAttrs, guard_git_environment, object_sizes, read_attrs
from .resolve_install import Snapshot, capture, index_entries, install_resolutions, read_git, recover_install

_REGULAR = {"100644", "100755"}
_OP_FILES = (
    "MERGE_HEAD",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
    "REBASE_HEAD",
    "sequencer/head",
    "sequencer/todo",
    "sequencer/opts",
    "rebase-merge/onto",
    "rebase-merge/head-name",
    "rebase-merge/stopped-sha",
    "rebase-merge/done",
    "rebase-apply/onto",
    "rebase-apply/original-commit",
    "rebase-apply/next",
)
_INERT = {b"unspecified", b"unset"}
_MARKERS = re.compile(rb"(?m)^(<<<<<<< [^\r\n]*|=======|>>>>>>> [^\r\n]*)\r?$")


def _has_markers(data: bytes) -> bool:
    status = 0
    for marker in _MARKERS.finditer(data):
        kind = marker[0][0]
        if kind == ord("<"):
            status = 1
        elif kind == ord("=") and status == 1:
            status = 2
        elif kind == ord(">") and status == 2:
            return True
    return False


def _path(work: Path, *args: str) -> Path:
    return Path(os.fsdecode(read_git(work, list(args)).stdout.removesuffix(b"\n")))


def _oid(work: Path, name: str) -> str | None:
    result = read_git(work, ["rev-parse", "--verify", "--quiet", name], check=False)
    return result.stdout.strip().decode("ascii") if result.returncode == 0 else None


def _op_files(gitdir: Path, key: str) -> tuple[bytes, bytes]:
    marker = gitdir / key
    try:
        before = marker.stat()
        raw = marker.read_bytes()
        after = marker.stat()
    except FileNotFoundError:
        return b"", b"absent"
    identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    if identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise RebasePaused("native operation changed while reading its metadata")
    return raw, repr(identity).encode("ascii")


def _operation(work: Path, gitdir: Path) -> tuple[LiveOperation, str | None]:
    head = _oid(work, "HEAD^{commit}")
    if head is None:
        raise RebasePaused("live conflict lacks a stable HEAD commit")
    head_ref = read_git(work, ["symbolic-ref", "--quiet", "HEAD"], check=False).stdout.removesuffix(b"\n")
    native = _oid(work, "AUTO_MERGE^{tree}")
    digest = hashlib.sha256()
    for field in (head.encode("ascii"), head_ref, (native or "").encode("ascii")):
        digest.update(field + b"\0")
    markers = {}
    for key in _OP_FILES:
        data, identity = _op_files(gitdir, key)
        digest.update(identity + b"\0" + hashlib.sha256(data).digest())
        markers[key] = data
    merging = (gitdir / "rebase-merge").is_dir()
    applying = (gitdir / "rebase-apply").is_dir() and not (gitdir / "rebase-apply" / "applying").exists()
    digest.update(bytes((merging, applying)))
    bases: tuple[str, ...] = ()
    source = None

    def commits(raw: bytes) -> tuple[str, ...]:
        return tuple(
            value.decode("ascii")
            for value in raw.split()
            if len(value) == len(head) and re.fullmatch(rb"[0-9a-f]+", value)
        )

    incoming = commits(markers["MERGE_HEAD"])
    if len(incoming) == 1:
        result = read_git(work, ["merge-base", "--all", head, incoming[0]], check=False)
        if result.returncode == 0:
            bases = commits(result.stdout)

    if merging or applying:
        kind = "rebase"
        raw = markers["REBASE_HEAD"] or markers["rebase-merge/stopped-sha"] or markers["rebase-apply/original-commit"]
    elif markers["MERGE_HEAD"]:
        kind = "merge"
        raw = b""
    elif markers["CHERRY_PICK_HEAD"]:
        kind, raw = "cherry-pick", markers["CHERRY_PICK_HEAD"]
    elif markers["REVERT_HEAD"]:
        kind, raw = "revert", markers["REVERT_HEAD"]
    else:
        kind, raw = "unknown", b""
    picked = commits(raw)
    if len(picked) == 1:
        source = picked[0]
        result = read_git(work, ["rev-list", "--parents", "-n", "1", source, "--"], check=False)
        parents = commits(result.stdout)[1:] if result.returncode == 0 else ()
        if kind == "revert":
            bases = (source,)
            if len(parents) == 1:
                incoming = parents
        elif not markers["MERGE_HEAD"]:
            incoming = (source,)
            if len(parents) == 1:
                bases = parents
    return LiveOperation(kind, head, os.fsdecode(head_ref), incoming, bases, source, digest.hexdigest()), native


@dataclass(frozen=True, slots=True)
class _Selection:
    selectors: tuple[bytes, ...]

    @classmethod
    def read(cls, root: Path, work: Path, paths: Sequence[str]) -> _Selection:
        selectors = []
        for name in paths:
            if not name or "\0" in name:
                raise LgitError(f"invalid literal path selector: {name!r}")
            lexical = Path(os.path.abspath(root / name))
            if not lexical.is_relative_to(work):
                raise LgitError(f"path selector escapes the working tree: {name!r}")
            relative = lexical.relative_to(work)
            if any(part.casefold() == ".git" for part in relative.parts):
                raise LgitError(f"Git metadata is not a file selector: {name!r}")
            if any(part.is_symlink() for part in lexical.parents if part != work and part.is_relative_to(work)):
                raise LgitError(f"path selector traverses a symlink: {name!r}")
            selectors.append(b"/".join(os.fsencode(part) for part in relative.parts))
        return cls(tuple(selectors))

    def includes(self, path: bytes) -> bool:
        return not self.selectors or any(
            not item or path == item or path.startswith(item + b"/") for item in self.selectors
        )


def _core_conversion(work: Path) -> tuple[bytes, bytes]:
    def get(key: str) -> bytes:
        return read_git(work, ["config", "--get", key], check=False).stdout.strip().lower()

    return get("core.autocrlf"), get("core.eol")


def _safe_attrs(policy: PathAttrs | None, core: tuple[bytes, bytes]) -> bool:
    if policy is None or core[0] not in {b"", b"false", b"no", b"0", b"off", b"true", b"yes", b"on", b"1", b"input"}:
        return False
    return (
        core[1] in {b"", b"native", b"lf", b"crlf"}
        and policy.filter in _INERT
        and policy.encoding in _INERT
        and policy.ident in _INERT
        and policy.eol in (_INERT | {b"lf", b"crlf"})
        and policy.text in (_INERT | {b"auto", b"input", b"set"})
        and policy.crlf in (_INERT | {b"input", b"set"})
        and policy.merge in {b"unspecified", b"set", b"text", b"unset"}
        and policy.binary in {b"unspecified", b"set", b"unset"}
    )


def _control_paths(path: bytes) -> set[bytes]:
    parts = path.split(b"/")[:-1]
    return {b"/".join((*parts[:i], b".gitattributes")) for i in range(len(parts) + 1)}


def _tree_paths(work: Path, tree: str | None, paths: set[bytes]) -> dict[bytes, Stage]:
    if tree is None or not paths:
        return {}
    args = ["--literal-pathspecs", "ls-tree", "--full-tree", "-r", "-z", tree]
    if sum(map(len, paths)) < 32768:
        args.extend(("--", *map(os.fsdecode, paths)))
    out = {}
    for item in read_git(work, args).stdout.split(b"\0"):
        if item:
            value, path = item.split(b"\t", 1)
            mode, kind, oid = value.split(b" ")
            if path in paths and kind == b"blob":
                out[path] = Stage(mode.decode("ascii"), oid.decode("ascii"))
    return out


def _matches(
    data: bytes | None, snapshot: Snapshot, stage: Stage | None, stop: Stop, policy: TextPolicy | None
) -> bool:
    if data is None or snapshot.file is None:
        return data is None and snapshot.file is None and stage is None
    if stage is None or stage.mode not in _REGULAR or bool(snapshot.file.mode & 0o100) != (stage.mode == "100755"):
        return False
    if policy and policy.crlf:
        return data == policy.checkout(stop.blob(stage))
    digest = hashlib.new("sha1" if len(stage.oid) == 40 else "sha256", f"blob {len(data)}\0".encode("ascii"))
    digest.update(data)
    return digest.hexdigest() == stage.oid


def _stash_preimage(stop: Stop, conflict: Conflict, data: bytes) -> bool:
    # Stash historically does not leave an operation marker or AUTO_MERGE tree.
    # These literal labels only prove a Git-shaped preimage, not the stash's identity.
    cur, incoming = conflict.current, conflict.incoming
    if (
        cur is None
        or incoming is None
        or cur.mode != incoming.mode
        or any(s and s.mode not in _REGULAR for s in (conflict.base, cur, incoming))
    ):
        return False
    names = (b"<<<<<<< Updated upstream\n", b">>>>>>> Stashed changes\n")
    if not all(name in data for name in names):
        return False
    oids = tuple(s.oid for s in (conflict.base, cur, incoming) if s)
    sizes = object_sizes(stop.work, "blob", oids)
    if any(sizes[oid] > 1048576 for oid in oids):
        return False
    root = next(
        (p for p in (Path("/tmp"), Path("/var/tmp")) if p.is_dir() and not p.resolve().is_relative_to(stop.work)), None
    )
    if root is None:
        return False
    with tempfile.TemporaryDirectory(dir=root, prefix="lgit-preimage-") as folder:
        paths = [Path(folder) / name for name in ("current", "base", "incoming")]
        for path, stage in zip(paths, (cur, conflict.base, incoming), strict=True):
            path.write_bytes(stop.blob(stage) if stage else b"")
        options = ("--diff3", "--zdiff3") if b"||||||| Stash base\n" in data else ("",)
        for style in options:
            result = read_git(
                stop.work,
                [
                    "merge-file",
                    "-p",
                    *([style] if style else []),
                    "-L",
                    "Updated upstream",
                    "-L",
                    "Stash base",
                    "-L",
                    "Stashed changes",
                    "--",
                    *map(str, paths),
                ],
                check=False,
            )
            if 0 < result.returncode < 128 and result.stdout == data:
                return True
    return False


def _describe(stage: Stage | None) -> str:
    return f"{stage.mode} {stage.oid[:12]}" if stage else "absent"


def _change(base: Stage | None, side: Stage | None) -> str:
    if base == side:
        return "unchanged"
    if base is None:
        return "added"
    if side is None:
        return "deleted"
    if base.oid == side.oid:
        return "mode changed"
    return "changed" if base.mode == side.mode else "mode and object changed"


def _preview_changes(stop: Stop, conflict: Conflict, sizes: dict[str, int]) -> None:
    """Show a bounded sample from the immutable side deltas, never the surrounding worktree."""
    base = conflict.base
    for label, side in (("current", conflict.current), ("incoming", conflict.incoming)):
        if side == base or any(item and item.mode not in _REGULAR for item in (base, side)):
            continue
        before, after = (sizes[item.oid] if item else 0 for item in (base, side))
        if max(before, after) > 256 * 1024:
            continue
        if base and side:
            if base.oid == side.oid:
                continue
            patch = read_git(
                stop.work,
                [
                    "--no-pager",
                    "diff",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--no-renames",
                    "--unified=0",
                    base.oid,
                    side.oid,
                    "--",
                ],
            ).stdout
            samples = []
            hunk = False
            for line in patch.split(b"\n"):
                if line.startswith(b"@@"):
                    hunk = True
                elif hunk and line.startswith((b"+", b"-")):
                    samples.append(line)
                    if len(samples) == 3:
                        break
        else:
            item = side or base
            assert item is not None
            data = stop.blob(item)
            samples = (
                [] if b"\0" in data else [(b"+" if side else b"-") + line for line in data.split(b"\n", 3)[:2] if line]
            )
        sample = " ".join(repr(line[:120].decode("utf-8", "backslashreplace")) for line in samples)
        print(f"    {label}: {before} → {after} bytes" + (f"; {sample}" if sample else ""))


def _show(conflict: Conflict, route: str) -> None:
    print(
        f"  {os.fsdecode(conflict.path)!r}: base {_describe(conflict.base)}; "
        f"current {_describe(conflict.current)} ({_change(conflict.base, conflict.current)}); "
        f"incoming {_describe(conflict.incoming)} ({_change(conflict.base, conflict.incoming)}); {route}"
    )


def _state_dir(path: Path) -> None:
    path.mkdir(exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise RebasePaused(f"unsafe resolve state directory: {path}")


async def run_resolve(
    root: Path,
    config: CommitConfig,
    *,
    paths: Sequence[str] = (),
    dry_run: bool = False,
    context: str = "",
    announce: bool = True,
) -> int:
    """Resolve literal selected conflict paths. Exit 2 indicates selected work still pending.

    ``announce=False`` suppresses the uncontinued-operation notice for callers that commit themselves.
    """
    guard_git_environment()
    root = root.resolve()
    work = _path(root, "rev-parse", "--show-toplevel").resolve()
    gitdir = _path(work, "rev-parse", "--absolute-git-dir")
    index = _path(work, "rev-parse", "--path-format=absolute", "--git-path", "index")
    selection = _Selection.read(root, work, paths)
    store = gitdir / "llm-git" / "resolve"
    try:
        if store.parent.is_symlink() or store.is_symlink():
            raise RebasePaused(f"unsafe resolve state directory: {store}")
        if (store / "install.json").exists():
            if dry_run:
                print(f"an interrupted installation needs recovery: {store / 'install.json'}")
            else:
                recover_install(work, index, store)
        return await _resolve(
            work,
            gitdir,
            index,
            store,
            config,
            selection,
            dry_run=dry_run,
            context=context,
            announce=announce,
        )
    except (RebasePaused, OSError) as exc:
        print(f"resolve paused: {exc}")
        return 2


async def _resolve(
    work: Path,
    gitdir: Path,
    index: Path,
    store: Path,
    config: CommitConfig,
    selection: _Selection,
    *,
    dry_run: bool,
    context: str,
    announce: bool = True,
) -> int:
    conflicts = unmerged(work)
    indexed = index_entries(work)
    for selector in selection.selectors:
        if selector and not any(path == selector or path.startswith(selector + b"/") for path in indexed):
            raise LgitError(f"no indexed paths match literal selector {os.fsdecode(selector)!r}")
    selected = [c for c in conflicts if selection.includes(c.path)]
    if not selected:
        print("No selected unmerged paths.")
        return 0
    op, native = _operation(work, gitdir)
    mode = "preview" if dry_run else "resolve"
    print(f"{mode}: {op.kind} operation; {len(selected)} selected of {len(conflicts)} unmerged path(s)")
    config = replace(config, rebase_drivers=config.rebase_drivers.for_repo(work))
    plan = Plan(op.head, op.head, op.head, (), (), (), False, False, "resolve")
    state = store / "model" / op.pins
    produced = {c.path for c in selected if is_produced(config, c.path)}
    authorized = {path for path in produced if is_produced(config, path, "resolve")}
    all_unmerged = {c.path for c in conflicts}
    names = {c.path for c in selected}
    df_parents = {
        prefix for path in indexed for i, char in enumerate(path) if char == ord("/") and (prefix := path[:i]) in names
    }
    registered = producer_scope(config, authorized, set(indexed), phase="resolve")
    attrs_names = names | registered.paths
    policy = read_attrs(work, attrs_names)
    cached = read_attrs(work, attrs_names, cached=True)
    core = _core_conversion(work)
    config_eol = {
        key: [value.decode("ascii", "replace")]
        for key, value in zip(("core.autocrlf", "core.eol"), core, strict=True)
        if value
    }
    eol = {p: text_policy(attr, config_eol) for p, attr in policy.items() if _safe_attrs(attr, core)}
    native_paths = _tree_paths(work, native, names)
    snaps: dict[bytes, Snapshot] = {}
    safe = []
    manual: dict[bytes, str] = {}
    stop = Stop(work, state, plan, "live", None, tuple(selected), op)
    for c in selected:
        path = c.path
        if path in df_parents or any(path[:i] in indexed for i, char in enumerate(path) if char == ord("/")):
            manual[path] = "directory/file index overlap"
            continue
        if path in produced and path not in authorized:
            manual[path] = 'registered producer is not authorized for phase "resolve"'
            continue
        if any(side and side.mode not in _REGULAR for side in (c.base, c.current, c.incoming)):
            manual[path] = "unsupported symlink, gitlink, or file-kind conflict"
            continue
        if (
            _control_paths(path) & all_unmerged
            or policy.get(path) != cached.get(path)
            or not _safe_attrs(policy.get(path), core)
        ):
            manual[path] = "unproved working-tree conversion or attribute policy"
            continue
        try:
            snapshot, data = capture(work, path)
        except RebasePaused as exc:
            manual[path] = str(exc)
            continue
        if data is None:
            manual[path] = "missing working file (possible manual selection or D/F conflict)"
            continue
        rule = eol[path]
        native_match = op.kind != "unknown" and _matches(data, snapshot, native_paths.get(path), stop, rule)
        if path in authorized and native_match:
            pass  # Explicitly authorized producers may consume unchanged native binary outputs.
        elif not _has_markers(data) or any(
            _matches(data, snapshot, side, stop, rule) for side in (c.base, c.current, c.incoming)
        ):
            manual[path] = "no untouched Git markers (possible manual side selection)"
            continue
        elif policy[path].merge == b"unset" or policy[path].diff == b"unset":
            manual[path] = "binary file needs manual resolution or an authorized producer"
            continue
        elif not native_match and not (
            op.kind == "unknown"
            and c.current is not None
            and snapshot.file is not None
            and bool(snapshot.file.mode & 0o100) == (c.current.mode == "100755")
            and (not rule or rule.checkout(rule.clean(data)) == data)
            and _stash_preimage(stop, c, rule.clean(data) if rule else data)
        ):
            manual[path] = "working bytes differ from Git's provable native preimage"
            continue
        snaps[path] = snapshot
        safe.append(c)

    viable = {c.path for c in safe}
    for cohort in rename_cohorts(conflicts):
        if not cohort <= viable or cohort & produced:
            for path in viable & cohort:
                manual[path] = "coupled rename needs every related path resolved together"
            viable.difference_update(cohort)
    if len(viable) != len(safe):
        safe = [c for c in safe if c.path in viable]

    sources = [c for c in safe if c.path not in produced]
    deterministic = deterministic_resolutions(stop, sources)
    native_routes = {edit.path: edit.driver for edit in deterministic}
    workers = [c for c in sources if c.path not in native_routes]
    if dry_run:
        sizes = object_sizes(
            work, "blob", (s.oid for c in selected for s in (c.base, c.current, c.incoming) if s and s.mode in _REGULAR)
        )
        for c in selected:
            path = c.path
            if path in manual:
                route = f"manual: {manual[path]}"
            elif path in native_routes:
                route = f"proved: {native_routes[path]}"
            elif path in authorized:
                if missing := sorted(pathname for pathname in registered.paths if not selection.includes(pathname)):
                    route = f"pending producer: requires selected inputs/outputs {', '.join(map(repr, map(os.fsdecode, missing)))}"
                else:
                    route = "pending: authorized producer, after verifying selected inputs"
            else:
                route = "pending: bounded model decision on unchanged conflict"
            _show(c, route)
            _preview_changes(stop, c, sizes)
        return 0

    for path, reason in manual.items():
        print(f"  manual {os.fsdecode(path)!r}: {reason}")

    def require_operation() -> None:
        if _operation(work, gitdir)[0] != op:
            raise RebasePaused("HEAD or native operation changed; discarded stale resolutions")

    def guard(
        active: Set[bytes],
        expected: dict[bytes, dict[int, Stage]],
        *,
        producer: bool = False,
        installed: frozenset[bytes] = frozenset(),
    ) -> None:
        require_operation()
        now = index_entries(work)
        if any(now.get(path) != expected.get(path) for path in active):
            raise RebasePaused("index stages changed; discarded stale resolutions")
        if producer and producer_scope(config, authorized, set(now), phase="resolve") != registered:
            raise RebasePaused("registered producer inputs changed; discarded stale resolutions")
        if (
            _core_conversion(work) != core
            or read_attrs(work, active) != {p: policy[p] for p in active}
            or read_attrs(work, active, cached=True) != {p: cached[p] for p in active}
        ):
            raise RebasePaused("working-tree conversion policy changed; discarded stale resolutions")
        controls = set().union(*(_control_paths(path) for path in active))
        if any(any(slot != 0 for slot in now.get(path, ())) for path in controls):
            raise RebasePaused("attribute controls became conflicted; discarded stale resolutions")
        for path in active - installed:
            if capture(work, path, with_data=False)[0] != snaps[path]:
                raise RebasePaused(f"working file changed while resolving: {os.fsdecode(path)!r}")

    def dirs(*, model: bool = False) -> None:
        for folder in (store.parent, store):
            _state_dir(folder)
        if model:
            _state_dir(state.parent)
            _state_dir(state)

    def note(edits: Sequence[Resolution]) -> None:
        for edit in edits:
            print(f"  staged {os.fsdecode(edit.path)!r}: {edit.driver}")

    if deterministic:
        dirs()
        active = set(native_routes)
        install_resolutions(
            stop,
            index,
            store,
            deterministic,
            snaps,
            lambda: guard(active, indexed),
            lambda: guard(active, indexed, installed=frozenset(active)),
            eol=eol,
        )
        note(deterministic)
    if workers:
        active = {c.path for c in workers}
        worker_stop = Stop(work, state, plan, "live", None, tuple(workers), op)
        dirs(model=True)

        def current_workers() -> None:
            guard(active, indexed)

        current_workers()
        edits, worker_reason = await worker_resolutions(
            worker_stop, workers, config, intent=context, require_current=current_workers
        )
        if edits:
            installed = frozenset(edit.path for edit in edits)
            install_resolutions(
                worker_stop,
                index,
                store,
                edits,
                {path: snaps[path] for path in active},
                current_workers,
                lambda: guard(active, indexed, installed=installed),
                eol=eol,
            )
            note(edits)
        if worker_reason:
            print(worker_reason)

    pending_producers = [c for c in safe if c.path in authorized]
    if pending_producers:
        # Do not use stale stages or working blobs as source inputs. An omitted dependency
        # never authorizes expanding selection, even if the driver would write only one file.
        now = index_entries(work)
        current_scope = producer_scope(config, authorized, set(now), phase="resolve")
        needed = registered.paths
        required_conflicts = {c.path for c in pending_producers}
        blocked: list[str] = []
        if current_scope != registered:
            blocked.append("producer input paths changed")
        for path in sorted(needed):
            text = repr(os.fsdecode(path))
            if not selection.includes(path):
                blocked.append(f"unselected dependency/output {text}")
            elif path in required_conflicts:
                continue
            elif nodes := now.get(path):
                if set(nodes) != {0}:
                    blocked.append(f"unresolved dependency/output {text}")
                elif policy.get(path) != cached.get(path) or not _safe_attrs(policy.get(path), core):
                    blocked.append(f"unproved conversion for dependency/output {text}")
                else:
                    try:
                        snap, data = capture(work, path)
                    except RebasePaused as exc:
                        blocked.append(str(exc))
                    else:
                        if not _matches(data, snap, nodes[0], stop, eol[path]):
                            blocked.append(f"unstaged dependency/output {text}")
                        else:
                            snaps[path] = snap
            else:
                blocked.append(f"absent producer dependency/output {text}")
        if blocked:
            print("producer pending: " + "; ".join(blocked))
        else:
            for path in required_conflicts:
                if now.get(path) != indexed.get(path):
                    raise RebasePaused("producer conflict stages changed before generation")
            dirs(model=True)
            prod_stop = Stop(work, state, plan, "live", None, tuple(pending_producers), op)

            def current_producer() -> None:
                guard(needed, now, producer=True)

            edits, producer_reason = await producer_resolutions(
                prod_stop, pending_producers, config, intent=context, require_current=current_producer, pinned_index=now
            )
            if edits:
                installed = frozenset(edit.path for edit in edits)
                install_resolutions(
                    prod_stop,
                    index,
                    store,
                    edits,
                    {path: snaps[path] for path in registered.outputs},
                    current_producer,
                    lambda: guard(needed, now, producer=True, installed=installed),
                    eol=eol,
                )
                note(edits)
            if producer_reason:
                print(producer_reason)

    left = {c.path for c in unmerged(work)} & names
    if left:
        print(f"{len(left)} selected path(s) still unmerged; resolve manually or rerun with additional context.")
        return 2
    if announce:
        print("Selected paths are resolved. Git operation was not continued.")
    return 0
