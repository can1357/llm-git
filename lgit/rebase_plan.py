"""Pin a rebase plan, then drive only its private, detached Git sequencer."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from ._rebase_native_editor import _reorder, write_atomic
from .errors import GitError, LgitError
from .rebase_types import Plan, write_json
from .rebase_workspace_git import git_env, is_private_checkout

_EDITOR = Path(__file__).with_name("_rebase_native_editor.py")
_OID = re.compile(r"[a-fA-F0-9]{4,64}\Z")
_NONORDINARY_INDEX_ENTRY = re.compile(rb"(?:^|\0)(?!H |\Z)")
_NATIVE_CONFIG = (
    "core.hooksPath=/dev/null",
    "core.fsmonitor=false",
    "core.untrackedCache=false",
    "core.trustctime=true",
    "core.checkStat=default",
    "core.abbrev=no",
    "rebase.instructionFormat=%s",
    "rebase.abbreviateCommands=false",
    "rebase.autoSquash=false",
    "rebase.autostash=false",
    "rebase.updateRefs=false",
    "rebase.rescheduleFailedExec=false",
    "rerere.enabled=false",
    "rerere.autoupdate=false",
    "merge.conflictStyle=diff3",
    "protocol.ext.allow=never",
)


def native_git_env(*, private: bool = False) -> dict[str, str]:
    """Use the selected repository, retaining source config only for live operations."""
    safe_config = {"GIT_ATTR_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_SYSTEM"}
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_") or key in safe_config}
    if private:
        isolated = git_env(private=True)
        env.update({key: isolated[key] for key in (*safe_config, "GIT_ALLOW_PROTOCOL")})
    env.update(
        GIT_OPTIONAL_LOCKS="0",
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
        GIT_TERMINAL_PROMPT="0",
        LC_ALL="C",
        GIT_EDITOR="true",
        GIT_SEQUENCE_EDITOR="false",
    )
    return env


def native_git(
    repo: Path,
    *args: str,
    env: dict[str, str] | None = None,
    data: bytes | None = None,
    check: bool = True,
    fd: int | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run Git as the native sequencer does, unlike the workspace's plumbing `git`.

    Object replay must merge and commit exactly like `git rebase`: fixed rebase/merge/hook
    settings, editor variables, a caller env (alternates, index, attribute source) and the
    runner lock's inherited descriptor.
    """
    command = ["git", *(word for setting in _NATIVE_CONFIG for word in ("-c", setting)), *args]
    try:
        result = subprocess.run(
            command,
            cwd=repo,
            env=native_git_env(private=is_private_checkout(repo)) if env is None else env,
            input=data,
            capture_output=True,
            pass_fds=() if fd is None else (fd,),
        )
    except OSError as exc:
        raise GitError(f"{args[0]} in {repo}: {exc}") from exc
    if check and result.returncode:
        raise GitError(f"{args[0]} in {repo}: {_diagnostic(result)}")
    return result


def _diagnostic(result: subprocess.CompletedProcess[bytes]) -> str:
    text = (result.stderr or result.stdout).decode(errors="replace").strip()
    return f"exit {result.returncode}" + (f": {text}" if text else "")


def _text(result: subprocess.CompletedProcess[bytes]) -> str:
    return os.fsdecode(result.stdout).rstrip("\n")


def _pin(repo: Path, ref: str, env: dict[str, str] | None = None) -> str:
    result = native_git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}", env=env, check=False)
    if result.returncode:
        raise LgitError(
            f"No committed rebase ref {ref!r} in {repo}; name a local ref, commit OID, or configured tracking ref"
        )
    return _text(result)


def _ancestor(repo: Path, old: str, new: str, env: dict[str, str] | None = None) -> bool:
    if old == new:
        return True
    result = native_git(repo, "merge-base", "--is-ancestor", old, new, env=env, check=False)
    if result.returncode not in (0, 1):
        raise GitError(f"cannot compare {old} and {new}: {_diagnostic(result)}")
    return not result.returncode


def _valid_ref(repo: Path, name: str) -> bool:
    return not native_git(repo, "check-ref-format", name, check=False).returncode


@dataclass(frozen=True, slots=True)
class _Tracking:
    remote: str
    src: str
    dst: str


@dataclass(frozen=True, slots=True)
class _Ref:
    repo: Path
    name: str
    tracking: _Tracking | None = None


class _Refs:
    def __init__(self, root: Path, *, tracking: bool = True) -> None:
        self.root = root
        self.tracking = tracking
        self._specs: dict[str, list[str]] | None = None

    @property
    def specs(self) -> dict[str, list[str]]:
        if self._specs is None:
            self._specs = {}
            if self.tracking:
                result = native_git(self.root, "config", "--null", "--get-regexp", r"^remote\..*\.fetch$", check=False)
                if result.returncode not in (0, 1):
                    raise GitError(f"cannot read remote refspecs: {_diagnostic(result)}")
                for row in result.stdout.split(b"\0"):
                    if row:
                        key, spec = os.fsdecode(row).split("\n", 1)
                        self._specs.setdefault(key[7:-6], []).append(spec)
        return self._specs

    def mappings(self, destination: str) -> list[_Tracking]:
        # A configured refspec may use a nonstandard remote-tracking prefix, but
        # fetching must never update branches/tags (even via a custom refspec).
        if not destination.startswith("refs/remotes/"):
            return []
        matches = set()
        for remote, specs in self.specs.items():
            negatives = [spec[1:] for spec in specs if spec.startswith("^")]
            for spec in specs:
                src, sep, dst = spec.removeprefix("+").partition(":")
                if not sep or src.startswith("^"):
                    continue
                if "*" in dst:
                    prefix, suffix = dst.split("*", 1)
                    if not destination.startswith(prefix) or not destination.endswith(suffix):
                        continue
                    end = len(destination) - len(suffix)
                    if end < len(prefix):
                        continue
                    src = src.replace("*", destination[len(prefix) : end])
                elif dst != destination:
                    continue
                if any(re.fullmatch(re.escape(n).replace(r"\*", ".*"), src) for n in negatives):
                    continue
                if src.startswith("refs/") and _valid_ref(self.root, src):
                    matches.add(_Tracking(remote, src, destination))
        return sorted(matches, key=lambda item: (item.remote, item.src))

    def exact(self, name: str) -> _Ref:
        is_tracking_ref = self.tracking and name.startswith("refs/remotes/")
        if is_tracking_ref and name.endswith("/HEAD"):
            symref = native_git(self.root, "symbolic-ref", "-q", name, check=False)
            if not symref.returncode:
                name = _text(symref)
        mappings = self.mappings(name) if is_tracking_ref else []
        if len(mappings) > 1:
            choices = ", ".join(f"{item.remote}:{item.src}" for item in mappings)
            raise LgitError(f"Ambiguous tracking ref {name!r}: {choices}")
        return _Ref(self.root, name, mappings[0] if mappings else None)

    def resolve(self, name: str) -> _Ref:
        if name in ("HEAD", "@"):
            return _Ref(self.root, "HEAD" if name == "@" else name)
        if name.startswith("refs/") and _valid_ref(self.root, name):
            return self.exact(name)
        if name not in ("@{upstream}", "@{u}") and not _valid_ref(self.root, f"refs/heads/{name}"):
            raise LgitError(f"Invalid rebase ref {name!r}; revision expressions and commands are not accepted")

        branch = native_git(self.root, "symbolic-ref", "-q", "HEAD", check=False)
        current = _text(branch) if not branch.returncode else ""
        upstream = remote_ref = ""
        if current and (name in ("@{upstream}", "@{u}") or self.tracking):
            row = _text(native_git(self.root, "for-each-ref", "--format=%(upstream)%00%(upstream:remoteref)", current))
            upstream, _, remote_ref = row.partition("\0")
            if name in ("@{upstream}", "@{u}"):
                if upstream:
                    return self.exact(upstream)
                raise LgitError("The current branch has no configured upstream")
            if upstream and current == f"refs/heads/{name}" and remote_ref == f"refs/heads/{name}":
                return self.exact(upstream)
        if name in ("@{upstream}", "@{u}"):
            raise LgitError("A detached HEAD has no configured upstream")

        candidates = {f"refs/{prefix}{name}" for prefix in ("", "heads/", "tags/", "remotes/")}
        names = _text(native_git(self.root, "for-each-ref", "--format=%(refname)", *sorted(candidates)))
        matches = candidates.intersection(names.splitlines())
        explicit_remote = f"refs/remotes/{name}"
        if explicit_remote not in matches and "/" in name and self.mappings(explicit_remote):
            matches.add(explicit_remote)
        if not matches and self.tracking:
            cached = _text(native_git(self.root, "for-each-ref", "--format=%(refname)", "refs/remotes/"))
            # A branch basename is only a shortcut for a configured tracking ref.
            matches.update(
                ref
                for ref in cached.splitlines()
                if ref.partition("refs/remotes/")[2].partition("/")[2] == name and self.mappings(ref)
            )
            if upstream and remote_ref == f"refs/heads/{name}":
                matches.add(upstream)
        if not matches and _OID.fullmatch(name):
            # Like Git, an abbreviated object name only applies when no ref claims it.
            return _Ref(self.root, name)
        if len(matches) != 1:
            if matches:
                raise LgitError(f"Ambiguous rebase ref {name!r}; choose {', '.join(sorted(matches))}")
            raise LgitError(f"No local or configured tracking rebase ref {name!r} in {self.root}")
        return self.exact(matches.pop())


def _resolve(root: Path, refs: _Refs, value: str) -> _Ref:
    checkout, sep, ref = value.rpartition(":")
    if not sep:
        return refs.resolve(value)
    if not checkout or not ref:
        raise LgitError(f"Invalid checkout-qualified rebase ref {value!r}")
    external = (root / checkout).resolve()
    result = native_git(external, "rev-parse", "--show-toplevel", check=False)
    if result.returncode:
        bare = native_git(external, "rev-parse", "--is-bare-repository", check=False)
        if bare.returncode or _text(bare) != "true":
            raise LgitError(f"Not a Git checkout: {external}")
    elif Path(_text(result)).resolve() != external:
        raise LgitError(f"Checkout-qualified rebase ref must name a checkout root: {external}")
    return _Refs(external, tracking=False).resolve(ref)


def _fetch(root: Path, choices: Sequence[_Ref], dry_run: bool) -> tuple[str, ...]:
    mappings: dict[str, set[_Tracking]] = {}
    for choice in choices:
        if choice.tracking is not None:
            mappings.setdefault(choice.tracking.remote, set()).add(choice.tracking)
    notices: list[str] = []
    for remote, batch in mappings.items():
        ordered = sorted(batch, key=lambda item: item.dst)
        if not dry_run:
            native_git(
                root,
                "fetch",
                "--no-tags",
                "--no-prune",
                "--no-prune-tags",
                "--no-write-fetch-head",
                "--no-recurse-submodules",
                "--no-auto-maintenance",
                "--refmap=",
                "--",
                remote,
                *(f"+{item.src}:{item.dst}" for item in ordered),
            )
        label = "cached (not fetched)" if dry_run else "fetched"
        notices.extend(f"{label}: {item.dst}" for item in ordered)
    return tuple(notices)


def _require_complete_history(repo: Path) -> None:
    shallow, grafts = _text(
        native_git(repo, "rev-parse", "--is-shallow-repository", "--path-format=absolute", "--git-path", "info/grafts")
    ).split("\n", 1)
    if shallow == "true" or _file(Path(grafts)):
        raise LgitError(f"Cannot pin complete ancestry in a shallow or grafted repository: {repo}")


def _alternates(root: Path, external: tuple[str, ...]) -> dict[str, str] | None:
    if not external:
        return None
    env = native_git_env()
    expected = _text(native_git(root, "rev-parse", "--show-object-format"))
    stores = []
    for directory in external:
        repo = Path(directory)
        if _text(native_git(repo, "rev-parse", "--show-object-format")) != expected:
            raise LgitError(f"Checkout {directory} uses a different Git object format")
        path = native_git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects").stdout.removesuffix(
            b"\n"
        )
        # Git accepts C-quoted alternate paths, including the list separator.
        stores.append(
            b'"'
            + b"".join(
                b"\\" + bytes([byte])
                if byte in (34, 92)
                else f"\\{byte:03o}".encode()
                if byte < 32 or byte >= 127
                else bytes([byte])
                for byte in path
            )
            + b'"'
        )
    env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = os.fsdecode(os.fsencode(os.pathsep).join(stores))
    return env


def _read_order(path: Path, selected: tuple[str, ...]) -> tuple[str, ...]:
    try:
        rows = path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError) as exc:
        raise LgitError(f"Cannot read rebase order {path}: {exc}") from exc
    order = tuple(row.strip() for row in rows if row.strip())
    valid = set(selected)
    seen: set[str] = set()
    for oid in order:
        if oid not in valid:
            raise LgitError(f"Invalid rebase order entry {oid!r}; expected a selected full commit OID")
        if oid in seen:
            raise LgitError(f"Duplicate rebase order entry {oid}")
        seen.add(oid)
    if missing := valid - seen:
        raise LgitError(f"Rebase order omits {len(missing)} selected commit(s), including {min(missing)}")
    return order


def plan_rebase(
    root: Path,
    where: str,
    *,
    onto: str | None,
    reorder: Path | None,
    no_merges: bool,
    dry_run: bool,
    before_fetch: Callable[[], None] | None = None,
) -> Plan:
    root = root.resolve()
    _require_complete_history(root)
    source = _pin(root, "HEAD")
    refs = _Refs(root)
    cutoff = _resolve(root, refs, where)
    target_ref = cutoff if onto is None else _resolve(root, refs, onto)
    external = tuple(dict.fromkeys(str(ref.repo) for ref in (cutoff, target_ref) if ref.repo != root))
    for checkout in external:
        _require_complete_history(Path(checkout))
    if not dry_run and (cutoff.tracking or target_ref.tracking) and before_fetch is not None:
        before_fetch()
    tracking = _fetch(root, (cutoff, target_ref), dry_run)
    cut = source if cutoff.repo == root and cutoff.name == "HEAD" else _pin(cutoff.repo, cutoff.name)
    target = (
        cut
        if target_ref == cutoff
        else (
            source if target_ref.repo == root and target_ref.name == "HEAD" else _pin(target_ref.repo, target_ref.name)
        )
    )
    env = _alternates(root, external)
    lines = native_git(
        root, "rev-list", "--reverse", "--topo-order", "--parents", source, f"^{cut}", "--", env=env
    ).stdout
    parents = {oid: old_parents for oid, *old_parents in (line.decode().split() for line in lines.splitlines())}
    commits = tuple(parents)
    merges = tuple(oid for oid, values in parents.items() if len(values) > 1)
    excluded = {*merges} if no_merges else set()
    order = _read_order(reorder, tuple(oid for oid in commits if oid not in excluded)) if reorder is not None else ()
    if order and merges and not no_merges:
        # Validate dependencies without starting a sequencer, including on dry run.
        projection = {
            oid: (
                "merge" if len(values) > 1 else "pick",
                [":" + parent if parent in parents else parent for parent in values] or [target],
            )
            for oid, values in parents.items()
        }
        try:
            _reorder(projection, ":" + source, list(order), target)
        except ValueError as exc:
            raise LgitError(str(exc)) from exc
    if reorder is None and onto is None and not (no_merges and merges) and _ancestor(root, target, source, env):
        action = "noop"
    elif not commits and _ancestor(root, source, target, env):
        action = "noop" if source == target else "ff"
    else:
        action = "replay"
    pure_reorder = bool(order and cut == target and _ancestor(root, target, source, env))
    return Plan(
        source=source,
        cut=cut,
        target=target,
        commits=commits,
        merges=merges,
        order=order,
        preserve_merges=not no_merges,
        pure_reorder=pure_reorder,
        action=action,
        object_sources=external,
        tracking=tracking,
    )


@dataclass(frozen=True, slots=True)
class NativeEvent:
    kind: str  # not_started | checkpoint | conflict | done | blocked
    original: str | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class NativeAction:
    kind: str
    original: str
    original_parents: tuple[str, ...]
    expected_parents: tuple[str, ...]
    current_parents: tuple[str, ...]
    before: str
    disposition: str
    candidate: str
    tree: str


@dataclass(frozen=True, slots=True)
class NativeReceipt:
    """The exact checkpoint commit attested by verification."""

    original: str
    candidate: str
    tree: str
    parents: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Commit:
    tree: str
    parents: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Action:
    oid: str
    kind: str
    parents: tuple[str, ...]
    original_parents: tuple[str, ...]
    command: str
    action_end: int
    break_end: int


@dataclass(frozen=True, slots=True)
class _Graph:
    actions: tuple[_Action, ...]
    indices: Mapping[str, int]
    ends: tuple[int, ...]
    tip: str
    script: bytes


_Stamp = tuple[int, int, int, int]


@lru_cache(maxsize=8)
def _cached_graph(native: Path, _identity: tuple[_Stamp, _Stamp]) -> _Graph:
    raw = (native / "graph.json").read_bytes()
    if hashlib.sha256(raw).hexdigest().encode() != _file(native / "graph.sha256"):
        raise LgitError("Native action graph differs from the validated graph")
    record = json.loads(raw)
    actions = tuple(
        _Action(
            **{**action, "parents": tuple(action["parents"]), "original_parents": tuple(action["original_parents"])}
        )
        for action in record["actions"]
    )
    return _Graph(
        actions,
        MappingProxyType({action.oid: i for i, action in enumerate(actions)}),
        tuple(action.break_end for action in actions),
        record["tip"],
        record["script"].encode("ascii"),
    )


def _stamp(path: Path) -> _Stamp | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size


def _graph_stamp(native: Path) -> tuple[_Stamp, _Stamp] | None:
    graph = _stamp(native / "graph.json")
    digest = _stamp(native / "graph.sha256")
    if graph is None and digest is None:
        return None
    if graph is None or digest is None:
        raise LgitError("Native action graph has no validated checksum")
    return graph, digest


def _binding(plan: Plan) -> list:
    return [
        plan.source,
        plan.cut,
        plan.target,
        list(plan.commits),
        list(plan.merges),
        list(plan.order),
        plan.preserve_merges,
        plan.action,
    ]


def _file(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return b""


def _read_oid(path: Path) -> str:
    return _file(path).strip().decode("ascii")


def _read_error(native: Path, filename: str) -> str:
    raw = _file(native / filename)
    return json.loads(raw) if raw else ""


def _accepted(native: Path) -> int:
    return int(_file(native / "accepted") or b"-1")


def _full_oid(oid: str) -> bool:
    return len(oid) in (40, 64) and _OID.fullmatch(oid) is not None


def _resolve_spec(native: Path, graph: _Graph, spec: str) -> str:
    if spec.startswith(":"):
        oid = _read_oid(native / f"candidate-{graph.indices[spec[1:]]}")
        if not _full_oid(oid):
            raise LgitError(f"Missing or invalid verified native candidate for {spec[1:]}")
        return oid
    return spec


def _parents(native: Path, graph: _Graph, action: _Action) -> tuple[str, ...]:
    return tuple(_resolve_spec(native, graph, spec) for spec in action.parents)


def _position(seq: Path, graph: _Graph) -> tuple[int, _Action, bool] | None:
    try:
        with (seq / "done").open("rb") as stream:
            offset = stream.seek(0, os.SEEK_END)
            index = bisect_left(graph.ends, offset)
            if index == len(graph.actions):
                return None
            action = graph.actions[index]
            if offset not in (action.action_end, action.break_end):
                return None
            command = action.command.encode() + b"\n"
            if offset == action.break_end:
                command += b"break\n"
            stream.seek(offset - len(command))
            if stream.read() == command:
                return index, action, offset == action.break_end
    except FileNotFoundError:
        pass
    return None


def _directory_identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


def _git_entry(work: Path) -> tuple[int, ...]:
    info = (work / ".git").lstat()
    if stat.S_ISDIR(info.st_mode):
        return info.st_dev, info.st_ino
    # A linked worktree's gitfile must not redirect the pinned administration path.
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size


@contextmanager
def _runner(native: Path, *, create: bool) -> Iterator[int | None]:
    import fcntl

    path = native / "runner.lock"
    if not create and not path.exists():
        yield None
        return
    with path.open("a+b" if create else "rb") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield -1
        else:
            yield lock.fileno()


def possible_overlaps(root: Path, plan: Plan, dirty: set[bytes]) -> list[bytes]:
    """List dirty paths overlapping the old-tip/destination delta, not predicted replay conflicts."""
    if not dirty or plan.action == "noop":
        return []
    raw = native_git(
        root,
        "diff-tree",
        "--no-commit-id",
        "-r",
        "--name-only",
        "-z",
        "--no-renames",
        plan.source,
        plan.target,
        "--",
        env=_alternates(root, plan.object_sources),
    ).stdout
    changed = set(raw.removesuffix(b"\0").split(b"\0")) if raw else set()
    ordered = sorted(changed)

    def overlaps(path: bytes) -> bool:
        if path in changed or any(path[: m.start()] in changed for m in re.finditer(b"/", path)):
            return True
        child = path + b"/"
        at = bisect_left(ordered, child)
        return at < len(ordered) and ordered[at].startswith(child)

    return sorted(path for path in dirty if overlaps(path))


def ordinary_index_entries(raw: bytes) -> bool:
    """Reject index flags that can hide edits from status (`ls-files -v -z`)."""
    return _NONORDINARY_INDEX_ENTRY.search(raw) is None


class NativeController:
    """Drive one owned Git sequencer without rehydrating its immutable inputs."""

    _admin: Path

    def __init__(self, work: Path, state_dir: Path, plan: Plan) -> None:
        self.work = work
        self.native = state_dir / "native"
        self.plan = plan
        self._binding = _binding(plan)
        excluded = set() if plan.preserve_merges else set(plan.merges)
        self._selected = tuple(oid for oid in plan.commits if oid not in excluded)
        self._layout: tuple[tuple[int, int], tuple[int, ...], tuple[int, int]] | None = None
        self._request_id: _Stamp | None = None
        self._graph_id: tuple[_Stamp, _Stamp] | None = None
        self._graph_value: _Graph | None = None
        self._commits: dict[str, _Commit] = {}
        self._native_index: tuple[str, _Stamp | None] | None = None
        self._observed: NativeEvent | None = None
        self._env = native_git_env(private=is_private_checkout(work))

    def _git(self, *args: str, **kwargs) -> subprocess.CompletedProcess[bytes]:
        kwargs.setdefault("env", self._env)
        return native_git(self.work, *args, **kwargs)

    def _bind_admin(self) -> None:
        root, entry = _directory_identity(self.work), _git_entry(self.work)
        if self._layout is None:
            self._admin = Path(_text(self._git("rev-parse", "--absolute-git-dir")))
            self._layout = root, entry, _directory_identity(self._admin)
        elif self._layout != (root, entry, _directory_identity(self._admin)):
            raise LgitError("Private native checkout or Git administration changed")

    def _head(self) -> str:
        path = self._admin / "HEAD"
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            head = stream.read().strip().decode("ascii")
        if not _full_oid(head):
            raise LgitError("Native rebase requires an owned detached checkout")
        return head

    def _request(self) -> bool:
        path = self.native / "request.json"
        identity = _stamp(path)
        if self._request_id is not None:
            if identity != self._request_id:
                raise LgitError("Native journal changed since planning the replay")
        elif identity is not None:
            record = json.loads(path.read_bytes())
            if (
                record["binding"] != self._binding
                or record["target"] != self.plan.target
                or record["order"] != list(self.plan.order)
            ):
                raise LgitError("Native journal does not match the pinned rebase plan")
            self._request_id = identity
        return identity is not None

    def _graph(self) -> _Graph | None:
        identity = _graph_stamp(self.native)
        if self._graph_id is not None:
            if identity != self._graph_id:
                raise LgitError("Native action graph changed during replay")
        elif identity is not None:
            self._graph_value = _cached_graph(self.native, identity)
            self._graph_id = identity
        return self._graph_value

    def _hydrate(self, revisions: Sequence[str]) -> None:
        rows = self._git(
            "log",
            "--no-walk=unsorted",
            "--stdin",
            "--format=%H %T %P",
            "--no-notes",
            "--no-decorate",
            "--no-show-signature",
            "--no-color",
            "--no-patch",
            data=("\n".join(revisions) + "\n").encode("ascii"),
        ).stdout
        for line in rows.decode("ascii").splitlines():
            oid, tree, *parents = line.split()
            self._commits[oid] = _Commit(tree, tuple(parents))

    def _hydrate_originals(self) -> None:
        if self.plan.target not in self._commits:
            # ^@ adds each original parent without walking the ancestry.
            self._hydrate([self.plan.target, *self._selected, *(f"{oid}^@" for oid in self._selected)])

    def _commit(self, oid: str) -> _Commit:
        if oid not in self._commits:
            self._hydrate([oid])
        return self._commits[oid]

    def _unmerged(self) -> bool:
        return bool(self._git("ls-files", "-u", "-z").stdout)

    def _clean(self, *, untracked: bool = False) -> bool:
        return not self._git(
            "status", "--porcelain=v1", "-z", "--untracked-files=all" if untracked else "--untracked-files=no"
        ).stdout

    def _inspect(self) -> NativeEvent:
        self._bind_admin()
        head = self._head()
        request = self._request()
        graph = self._graph()
        seq = self._admin / "rebase-merge"
        plan, native, admin = self.plan, self.native, self._admin
        if (admin / "rebase-apply").exists():
            return NativeEvent("blocked", detail="Unexpected Git apply operation in private rebase checkout")
        if not seq.is_dir():
            if any((admin / name).exists() for name in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "sequencer", "REVERT_HEAD")):
                return NativeEvent("blocked", detail="Unexpected Git operation in private rebase checkout")
            if plan.action in ("ff", "noop") and request:
                expected_tip = plan.target if plan.action == "ff" else plan.source
                if head == expected_tip:
                    return NativeEvent("done")
            elif graph is not None and _accepted(native) == len(graph.actions) - 1:
                if head == _resolve_spec(native, graph, graph.tip):
                    return NativeEvent("done")
            if detail := _read_error(native, "editor-error.json") or _read_error(native, "failure.json"):
                return NativeEvent("blocked", detail=detail)
            if head == plan.source and graph is None:
                return NativeEvent("not_started")
            return NativeEvent(
                "blocked", detail="Native sequencer disappeared without reaching the verified pinned result"
            )
        if graph is None or not request:
            return NativeEvent(
                "blocked",
                detail=_read_error(native, "editor-error.json")
                or "Native rebase was interrupted before its verified todo was installed",
            )
        if (
            _read_oid(seq / "orig-head") != plan.source
            or _read_oid(seq / "onto") != plan.target
            or _file(seq / "head-name") != b"detached HEAD\n"
            or (seq / "autostash").exists()
            or (seq / "update-refs").exists()
        ):
            return NativeEvent(
                "blocked", detail="Private native sequencer does not match the pinned source and destination"
            )
        position = _position(seq, graph)
        if position is None:
            return NativeEvent(
                "blocked",
                detail=_read_error(native, "failure.json")
                or "Native sequencer did not stop at a recognized action boundary",
            )
        index, action, at_break = position
        previous = _accepted(native)
        if index not in (previous, previous + 1):
            return NativeEvent("blocked", action.oid, "Native sequencer moved past an unverified checkpoint")
        end = action.break_end if at_break else action.action_end
        if _file(seq / "git-rebase-todo") != memoryview(graph.script)[end:]:
            return NativeEvent("blocked", action.oid, "Native todo differs from the validated remaining actions")
        cherry = _read_oid(admin / "CHERRY_PICK_HEAD")
        others = tuple(_read_oid(admin / "MERGE_HEAD").splitlines())
        if at_break:
            if cherry or others or any((admin / name).exists() for name in ("sequencer", "REVERT_HEAD")):
                return NativeEvent("blocked", action.oid, "Unexpected Git operation at a native checkpoint")
            return NativeEvent("checkpoint", action.oid)
        expected = _parents(native, graph, action)
        stopped = _read_oid(seq / "stopped-sha") or _read_oid(admin / "REBASE_HEAD")
        merge_stop = action.kind == "merge" and others == expected[1:]
        if head == expected[0] and (merge_stop or (not others and action.oid in (stopped, cherry))):
            if self._unmerged():
                return NativeEvent("conflict", action.oid)
            if (native / f"conflict-{index}").exists():
                return NativeEvent("conflict", action.oid, "Native conflict is staged and ready to continue")
        if head != expected[0] and not (cherry or others) and self._commit(head).parents == expected and self._clean():
            return NativeEvent("checkpoint", action.oid, "Native action completed before its break was consumed")
        return NativeEvent(
            "blocked",
            action.oid,
            _read_error(native, "failure.json") or "Native action did not finish or expose a resolvable stop",
        )

    def inspect(self) -> NativeEvent:
        """Read the journal without starting or continuing Git."""
        with _runner(self.native, create=False) as fd:
            if fd == -1:
                return NativeEvent("blocked", detail="The private Git process is still running")
            try:
                return self._inspect()
            except (LgitError, OSError, ValueError, KeyError) as exc:
                return NativeEvent("blocked", detail=str(exc))

    def _run(self, args: list[str], fd: int, env: dict[str, str] | None = None) -> NativeEvent:
        native = self.native
        (native / "failure.json").unlink(missing_ok=True)
        result = self._git(*args, check=False, fd=fd, env=self._env if env is None else env)
        event = self._inspect()
        if result.returncode == 0 and event.kind in ("done", "checkpoint"):
            if event.kind == "checkpoint":
                self._native_index = self._head(), _stamp(self._admin / "index")
            return event
        if result.returncode == 1 and event.kind == "conflict" and not event.detail:
            graph = self._graph()
            assert graph is not None and event.original is not None
            write_atomic(native / f"conflict-{graph.indices[event.original]}", b"\n")
            return event
        detail = _read_error(native, "editor-error.json") or (
            f"Native {' '.join(args[:2])} {_diagnostic(result)}" if result.returncode else event.detail
        )
        write_json(native / "failure.json", detail)
        return NativeEvent("blocked", event.original, detail)

    def _launch(self, fd: int) -> NativeEvent:
        plan, native = self.plan, self.native
        request = self._request()
        if not (plan.action == "ff" and request) and not self._clean():
            return NativeEvent("blocked", detail="Private checkout must start with a clean tracked tree and index")
        if not request or plan.action == "replay":
            selected = {}
            if plan.action == "replay":
                self._hydrate_originals()
                selected = {oid: self._commits[oid].parents for oid in self._selected}
            write_json(
                native / "request.json",
                {"binding": self._binding, "target": plan.target, "selected": selected, "order": list(plan.order)},
            )
            self._request_id = None
            self._request()
        if plan.action == "noop":
            return NativeEvent("done")
        if plan.action == "ff":
            return self._run(["reset", "--hard", plan.target], fd)
        env = self._env | {
            "GIT_SEQUENCE_EDITOR": shlex.join([sys.executable, "-I", str(_EDITOR.resolve())]),
            "LGIT_NATIVE_STATE": str(native.resolve()),
        }
        merges = "--rebase-merges=no-rebase-cousins" if plan.preserve_merges and plan.merges else "--no-rebase-merges"
        return self._run(
            [
                "rebase",
                "--interactive",
                "--no-verify",
                "--no-fork-point",
                "--no-autostash",
                "--no-update-refs",
                "--no-autosquash",
                "--no-reschedule-failed-exec",
                "--reapply-cherry-picks",
                "--keep-empty",
                "--empty=keep",
                merges,
                "--onto",
                plan.target,
                plan.cut,
            ],
            fd,
            env,
        )

    def advance(self, *, start: bool, verified: NativeReceipt | None = None) -> NativeEvent:
        """Start the replay or advance one stop, requiring any proof to match live Git state."""
        self.native.mkdir(exist_ok=True)
        with _runner(self.native, create=True) as fd:
            assert fd is not None
            if fd == -1:
                return NativeEvent("blocked", detail="The private Git process is still running")
            try:
                return self._advance(start, verified, fd)
            except (LgitError, OSError, ValueError, KeyError) as exc:
                return NativeEvent("blocked", detail=str(exc))

    def _advance(self, start: bool, verified: NativeReceipt | None, fd: int) -> NativeEvent:
        native = self.native
        event = self._inspect()
        if event.kind == "blocked":
            return event
        if verified is not None and (
            start
            or event.kind != "checkpoint"
            or event.original != verified.original
            or (self._observed is not None and self._observed != event)
        ):
            return NativeEvent("blocked", verified.original, "Native checkpoint moved after verification")
        if start:
            return self._launch(fd) if event.kind == "not_started" else event
        if event.kind not in ("checkpoint", "conflict"):
            return event
        graph = self._graph()
        assert graph is not None and event.original is not None
        index = graph.indices[event.original]
        action = graph.actions[index]
        if event.kind == "checkpoint":
            candidate = self._head()
            if verified is not None and candidate != verified.candidate:
                return NativeEvent("blocked", event.original, "Native checkpoint HEAD changed after verification")
            commit = self._commit(candidate)
            expected = _parents(native, graph, action)
            if candidate == expected[0] or commit.parents != expected:
                return NativeEvent(
                    "blocked", event.original, "Checkpoint parents differ from the validated native action"
                )
            if verified is not None and (verified.tree, verified.parents) != (commit.tree, commit.parents):
                return NativeEvent("blocked", event.original, "Native checkpoint differs from its verification receipt")
            index_file = self._admin / "index"
            identity = _stamp(index_file)
            # The receipt attests content, not worktree or index cleanliness after checks.
            if self._native_index != (candidate, identity):
                # A manually replaced index can hide dirt via skip-worktree or assume-unchanged.
                flags = self._git("ls-files", "-v", "-z").stdout
                if not ordinary_index_entries(flags):
                    return NativeEvent("blocked", event.original, "Unsupported index entries at the native checkpoint")
            if not self._clean(untracked=True):
                return NativeEvent("blocked", event.original, "Uncommitted changes at the native checkpoint")
            if (
                self._inspect() != event
                or self._head() != candidate
                or _stamp(index_file) != identity
                or _parents(native, graph, action) != expected
            ):
                return NativeEvent("blocked", event.original, "Native checkpoint changed during its continuation guard")
            if event.detail:
                # Consume only the pending break of an already completed action.
                stopped = self._run(["rebase", "--continue"], fd)
                if stopped != NativeEvent("checkpoint", event.original) or self._head() != candidate:
                    return NativeEvent("blocked", event.original, stopped.detail or "Native pending break changed")
                identity = _stamp(index_file)
                if not self._clean(untracked=True) or _stamp(index_file) != identity:
                    return NativeEvent("blocked", event.original, "Uncommitted changes at the native checkpoint")
            accepted = native / f"candidate-{index}"
            write_atomic(accepted, candidate.encode() + b"\n")
            write_atomic(native / "accepted", str(index).encode() + b"\n")
            if (
                self._inspect() != NativeEvent("checkpoint", event.original)
                or self._head() != candidate
                or _stamp(index_file) != identity
                or _parents(native, graph, action) != expected
                or _read_oid(accepted) != candidate
                or _accepted(native) != index
            ):
                return NativeEvent("blocked", event.original, "Native checkpoint changed before continuation")
        else:
            if not event.detail:
                return event
            if action.kind == "pick":
                empty = self._clean()
                if self._inspect() != event:
                    return NativeEvent("blocked", event.original, "Native conflict changed before continuation")
                if empty:
                    # Git may ask to skip an empty resolution. Retain its commit
                    # with the normal signing policy instead.
                    result = self._git(
                        "commit",
                        "--allow-empty",
                        "--allow-empty-message",
                        "--no-edit",
                        "--cleanup=verbatim",
                        "--no-verify",
                        "-C",
                        action.oid,
                        check=False,
                        fd=fd,
                    )
                    if result.returncode:
                        return NativeEvent(
                            "blocked", event.original, f"Cannot preserve empty replay: {_diagnostic(result)}"
                        )
                    completed = self._inspect()
                    if completed.kind != "checkpoint" or completed.original != event.original:
                        return NativeEvent("blocked", event.original, completed.detail or "Empty replay changed")
        return self._run(["rebase", "--continue"], fd)

    def action(self, event: NativeEvent) -> NativeAction:
        """Capture current candidate metadata, including any completed scoped amendment."""
        with _runner(self.native, create=False) as fd:
            if fd == -1:
                raise LgitError("The private Git process is still running")
            current = self._inspect()
            if current != event or event.original is None or event.kind not in ("checkpoint", "conflict"):
                raise LgitError(
                    f"Native action {event.original} is not the current conflict or checkpoint: {current.detail}"
                )
            self._observed = event
            graph = self._graph()
            assert graph is not None
            action = graph.actions[graph.indices[event.original]]
            expected = _parents(self.native, graph, action)
            before = expected[0]
            self._hydrate_originals()
            candidate = self._head()
            commit = self._commit(candidate)
            actual = commit.parents
            disposition = "produced"
            if event.kind == "conflict":
                actual = (candidate, *_read_oid(self._admin / "MERGE_HEAD").splitlines())
                disposition = "pending"
            elif action.kind == "pick":
                old_parent_tree = (
                    self._commit(action.original_parents[0]).tree
                    if action.original_parents
                    else _text(self._git("hash-object", "-t", "tree", "--stdin", data=b""))
                )
                if self._commit(action.oid).tree == old_parent_tree:
                    disposition = "original-empty"
                elif commit.tree == self._commit(before).tree:
                    disposition = (
                        "already-upstream"
                        if _ancestor(self.work, action.oid, self.plan.target, self._env)
                        else "became-empty"
                    )
            return NativeAction(
                action.kind,
                action.oid,
                action.original_parents,
                expected,
                actual,
                before,
                disposition,
                candidate,
                commit.tree,
            )


def native_action(work: Path, state_dir: Path, plan: Plan, original: str) -> NativeAction:
    controller = NativeController(work, state_dir, plan)
    event = controller.inspect()
    if event.original != original:
        raise LgitError(f"Native action {original} is not the current conflict or checkpoint: {event.detail}")
    return controller.action(event)


def native_candidates(state_dir: Path) -> dict[str, str]:
    """Return the old-to-new candidates accepted before moving past their breaks."""
    native = state_dir / "native"
    identity = _graph_stamp(native)
    if identity is None:
        return {}
    graph = _cached_graph(native, identity)
    return {
        action.oid: _read_oid(native / f"candidate-{index}")
        for index, action in enumerate(graph.actions[: _accepted(native) + 1])
    }
