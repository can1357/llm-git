"""Speculative linear picks using Git's object-only ort merge."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Set
from dataclasses import dataclass
from pathlib import Path

from .errors import GitError, LgitError
from .rebase_drivers import structural_merge
from .rebase_plan import _git, native_git_env
from .rebase_types import Plan, Resolution, Stage
from .rebase_workspace import WorkspaceBlocked
from .rebase_workspace_git import (
    Entry,
    PathAttrs,
    blob_sizes,
    git,
    object_reader,
    read_attrs,
    store_bytes,
    tree_entries,
    write_tree,
)

_OID = re.compile(rb"(?:[a-f0-9]{40}|[a-f0-9]{64})\Z")
_IDENT = re.compile(
    rb"([^<>\x00-\x1f]+) <([^<>\x00-\x20]+)> (0|[1-9][0-9]{0,17}) ([+-](?:[01][0-9]|2[0-3])[0-5][0-9])\Z"
)
_CRUD = bytes(range(33)) + b",:;<>\"\\'"
_SPACE = b" \t\r\v\f"
_FILE_MODES = ("100644", "100755")
_MERGE_DRIVERS = (b"unspecified", b"unset", b"set", b"text", b"binary", b"union")
_MAX_BLOB = 256_000


@dataclass(frozen=True, slots=True)
class ObjectPick:
    original: str
    original_parent: str
    parent: str
    tree: str
    resolutions: tuple[Resolution, ...]


@dataclass(frozen=True, slots=True)
class _Commit:
    tree: str
    parents: tuple[str, ...]
    author: bytes
    message: bytes
    supported: bool
    signed: bool = False


def _oid(raw: bytes, *, length: int | None = None) -> str:
    if (length is not None and len(raw) != length) or _OID.fullmatch(raw) is None:
        raise GitError("invalid object ID in object replay")
    return raw.decode("ascii")


def _ident_valid(identity: bytes) -> bool:
    match = _IDENT.fullmatch(identity)
    if match is None:
        return False
    return all(field == field.strip(_CRUD) for field in match.groups()[:2]) and _utf8(identity)


def _utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeError:
        return False
    return True


def _only_signature_headers(rows: list[bytes]) -> bool:
    signatures: set[bytes] = set()
    for line in rows:
        if b"\0" in line:
            return False
        if line.startswith(b" "):
            if not signatures:
                return False
            continue
        key, _, initial = line.partition(b" ")
        if not initial or key not in (b"gpgsig", b"gpgsig-sha256") or key in signatures:
            return False
        signatures.add(key)
    return True


def _read_commits(work: Path, oids: Iterable[str], env: dict[str, str]) -> dict[str, _Commit]:
    wanted = tuple(dict.fromkeys(oids))
    for oid in wanted:
        _oid(oid.encode())
    data = _git(work, "cat-file", "--batch", env=env, data="".join(f"{oid}\n" for oid in wanted).encode()).stdout
    result = {}
    position = 0
    for oid in wanted:
        end = data.find(b"\n", position)
        header = data[position:end].split()
        if end == -1 or len(header) != 3 or header[:2] != [oid.encode(), b"commit"] or not header[2].isdigit():
            raise GitError(f"pinned commit {oid} is unavailable during object replay")
        position = end + 1 + int(header[2])
        if data[position : position + 1] != b"\n":
            raise GitError(f"incomplete pinned commit {oid} during object replay")
        # An unsupported but well-formed extra header such as encoding is
        # different from a missing object or malformed tree/parent linkage.
        size = header[2]
        hasher = hashlib.new("sha1" if len(oid) == 40 else "sha256", b"commit " + size + b"\0")
        hasher.update(memoryview(data)[end + 1 : position])
        if hasher.hexdigest() != oid:
            raise GitError(f"pinned commit {oid} does not match its object ID")
        headers, sep, message = data[end + 1 : position].partition(b"\n\n")
        rows = headers.split(b"\n")
        if not sep or not rows[0].startswith(b"tree "):
            raise GitError(f"invalid raw pinned commit {oid}")
        tree = _oid(rows[0][5:], length=len(oid))
        index = 1
        while index < len(rows) and rows[index].startswith(b"parent "):
            index += 1
        parents = tuple(_oid(row[7:], length=len(oid)) for row in rows[1:index])
        metadata = rows[index:]
        author = metadata[0][7:] if metadata and metadata[0].startswith(b"author ") else b""
        supported = (
            len(metadata) >= 2
            and metadata[1].startswith(b"committer ")
            and _ident_valid(author)
            and _ident_valid(metadata[1][10:])
            and _only_signature_headers(metadata[2:])
            and b"\0" not in message
            and _utf8(message)
        )
        result[oid] = _Commit(tree, parents, author, message, supported, len(metadata) > 2)
        position += 1
    if position != len(data):
        raise GitError("unexpected trailing raw commit data during object replay")
    return result


def verify_commit_metadata(work: Path, pairs: tuple[tuple[str, str], ...]) -> bool:
    """Verify exact original author/message and that rewritten picks dropped old signatures."""
    if not pairs:
        return True
    commits = _read_commits(work, (oid for pair in pairs for oid in pair), native_git_env(private=True))
    for original, candidate in pairs:
        a, b = commits[original], commits[candidate]
        if (
            not a.supported
            or not b.supported
            or (b.signed and original != candidate)
            or a.author != b.author
            or a.message != b.message
        ):
            return False
    return True


def _cfg_allowed(work: Path, env: dict[str, str]) -> bool:
    raw = git(work, "config", "--no-includes", "--null", "--list", private=True).stdout
    for row in raw.rstrip(b"\0").split(b"\0"):
        name = row.partition(b"\n")[0]
        if name == b"commit.gpgsign":
            continue
        if name.startswith((b"commit.", b"merge.", b"diff.", b"include.", b"includeif.", b"i18n.")) or name in (
            b"core.commentchar",
            b"core.commentstring",
            b"extensions.compatobjectformat",
        ):
            return False
    sign = _git(work, "config", "--type=bool", "--get", "commit.gpgsign", env=env, check=False)
    if sign.returncode not in (0, 1):
        raise GitError("cannot read the private replay signing policy")
    return sign.stdout != b"true\n"


def _control(path: bytes) -> bool:
    return path.rsplit(b"/", 1)[-1].lower() == b".gitattributes"


def _prefixes(path: bytes) -> Iterable[bytes]:
    return (path[: match.start()] for match in re.finditer(b"/", path))


def _related(path: bytes, paths: Set[bytes], *, exact: bool = True) -> bool:
    prefix = path + b"/"
    return (
        (exact and path in paths)
        or any(parent in paths for parent in _prefixes(path))
        or any(other.startswith(prefix) for other in paths)
    )


def _control_scopes(paths: Iterable[bytes]) -> set[bytes]:
    return {b".gitattributes"} | {prefix + b"/.gitattributes" for path in paths for prefix in _prefixes(path)}


def _normal_control(path: bytes, mode: bytes) -> bool:
    return path.rsplit(b"/", 1)[-1] == b".gitattributes" and mode in (b"100644", b"100755")


def _stripspace_is_verbatim(message: bytes) -> bool:
    # A conflicted native pick uses `git commit` with editing enabled. Only
    # accept messages for which removal of blank lines, comments, and trailing
    # whitespace would leave the original buffer intact.
    if not message.endswith(b"\n") or message.startswith(b"\n") or message.endswith(b"\n\n"):
        return False
    if b"\n\n\n" in message:
        return False
    return all(not line.startswith(b"#") and line == line.rstrip(_SPACE) for line in message.split(b"\n"))


def _merge_output(raw: bytes, length: int) -> tuple[str, dict[bytes, dict[int, Stage]], set[bytes], set[bytes]] | None:
    """Parse Git's machine output, refusing conflict types we do not prove."""
    if not raw.endswith(b"\0"):
        raise GitError("incomplete merge-tree result during object replay")
    fields = iter(raw[:-1].split(b"\0"))
    tree = _oid(next(fields), length=length)
    stages: dict[bytes, dict[int, Stage]] = {}
    try:
        while row := next(fields):
            meta, path = row.split(b"\t", 1)
            mode, oid, stage = meta.split(b" ")
            if not path or stage not in (b"1", b"2", b"3"):
                raise ValueError
            entries = stages.setdefault(path, {})
            slot = int(stage)
            if slot in entries:
                raise ValueError
            entries[slot] = Stage(mode.decode("ascii"), _oid(oid, length=length))
        auto: set[bytes] = set()
        conflicts: set[bytes] = set()
        for count in fields:
            if not count.isdigit() or not 1 <= int(count) <= 1024:
                raise ValueError
            paths = tuple(next(fields) for _ in range(int(count)))
            kind, _ = next(fields), next(fields)
            if len(paths) != 1 or kind not in (b"Auto-merging", b"CONFLICT (contents)"):
                return None
            (path,) = paths
            seen = auto if kind == b"Auto-merging" else conflicts
            if not path:
                raise ValueError
            if path in seen:
                return None
            seen.add(path)
    except (StopIteration, RuntimeError, ValueError) as exc:
        raise GitError("malformed merge-tree result during object replay") from exc
    return tree, stages, auto, conflicts


def _changed_paths(work: Path, commits: tuple[str, ...], env: dict[str, str]) -> dict[str, dict[bytes, bytes]] | None:
    if not commits:
        return {}
    changes = _git(
        work,
        "diff-tree",
        "--stdin",
        "-r",
        "--raw",
        "-z",
        "--no-renames",
        "--ignore-submodules=none",
        env=env,
        data=b"\n".join(oid.encode() for oid in commits) + b"\n",
    ).stdout
    if not changes.endswith(b"\0"):
        if not changes:
            return None  # For example, the sole tree delta is an empty directory.
        raise GitError("incomplete pinned pick tree delta")
    paths: dict[str, dict[bytes, bytes]] = {}
    fields = iter(changes[:-1].split(b"\0"))
    current: dict[bytes, bytes] | None = None
    for row in fields:
        if not row.startswith(b":"):
            oid = _oid(row)
            if oid in paths:
                raise GitError("duplicate pinned pick tree delta")
            current = paths[oid] = {}
            continue
        path = next(fields, b"")
        parts = row[1:].split()
        if not path or current is None or len(parts) != 5:
            raise GitError("malformed pinned pick tree delta")
        old, new = parts[:2]
        if b"160000" in (old, new) or (_control(path) and new != b"000000" and not _normal_control(path, new)):
            return None
        current[path] = parts[4]
    if not paths.keys() <= set(commits):
        raise GitError("unrequested pinned pick tree delta")
    return paths if len(paths) == len(commits) and all(paths.values()) else None


def _transfer_entries(
    work: Path, tree: str, paths: Set[bytes], env: dict[str, str]
) -> dict[bytes, Entry | None] | None:
    """Read exact entries, distinguishing true absence from a directory/file replacement."""
    parents = {prefix for path in paths for prefix in _prefixes(path)}
    selected = paths | parents
    if len(selected) > 64 or sum(map(len, selected)) >= 32_768:
        return None
    raw = _git(
        work, "--literal-pathspecs", "ls-tree", "-t", "-z", tree, "--", *map(os.fsdecode, sorted(selected)), env=env
    ).stdout
    entries: dict[bytes, Entry | None] = dict.fromkeys(paths)
    for row in raw.removesuffix(b"\0").split(b"\0") if raw else ():
        meta, path = row.split(b"\t", 1)
        if path in entries:
            mode, kind, oid = meta.split()
            text_mode = mode.decode("ascii")
            if kind != b"blob" or text_mode not in _FILE_MODES:
                return None
            entries[path] = text_mode, _oid(oid, length=len(tree))
        elif path in parents and not meta.startswith(b"040000 tree "):
            return None
    return entries


class ObjectReplay:
    """Drive a validated suffix one pick at a time without moving Git state.

    All immutable outputs are unreachable in the isolated repository until the
    surrounding transaction accepts the entire series. The worktree and its
    index are never used by the merge.
    """

    def __init__(self, work: Path, scratch: Path, plan: Plan, commits: dict[str, _Commit], env: dict[str, str]) -> None:
        self.work = work
        self.scratch = scratch
        self.plan = plan
        self._commits = commits
        self._env = env
        self._paths: dict[str, dict[bytes, bytes]] = {}
        self._index = 0
        self._parent = plan.target
        self._pending: ObjectPick | None = None
        self._transfers: tuple[dict[bytes, Entry | None], dict[bytes, PathAttrs]] | None = None
        self._algo = "sha1" if len(plan.source) == 40 else "sha256"

    @classmethod
    def open(cls, work: Path, scratch: Path, plan: Plan) -> ObjectReplay | None:
        if (
            plan.action != "replay"
            or plan.order
            or plan.pure_reorder
            or plan.merges
            or not plan.commits
            or plan.commits[-1] != plan.source
        ):
            return None
        admin = work / ".git"
        if admin.is_symlink() or not admin.is_dir() or any(p.name != ".git" for p in work.iterdir()):
            raise LgitError("object replay needs the untouched private checkout")
        if any(os.path.lexists(admin / path) for path in ("index", "index.lock", "shallow", "info/grafts")):
            raise LgitError("unexpected index or ancestry policy in the private object replay checkout")
        env = native_git_env(private=True)
        if not _cfg_allowed(work, env):
            return None
        algorithm = _git(work, "rev-parse", "--show-object-format", env=env).stdout
        if algorithm not in (b"sha1\n", b"sha256\n"):
            return None
        if len(plan.source) != (40 if algorithm == b"sha1\n" else 64):
            raise GitError("pinned object IDs do not match the private checkout format")
        env["GIT_INDEX_FILE"] = os.fspath(scratch / "merge-index")
        commits = _read_commits(work, (*plan.commits, plan.target, plan.cut), env)
        previous = None
        for oid in plan.commits:
            commit = commits[oid]
            if not commit.supported or len(commit.parents) != 1:
                return None
            if previous is not None and commit.parents != (previous,):
                return None
            if commit.message and not commit.message.partition(b"\n")[0].strip(_SPACE):
                return None
            previous = oid
        first_parent = commits[plan.commits[0]].parents[0]
        replay = cls(work, scratch, plan, commits, env)
        if not replay._ancestor(first_parent, plan.cut) or replay._ancestor(plan.commits[0], plan.target):
            return None
        if first_parent not in commits:
            commits.update(_read_commits(work, (first_parent,), env))
        nonempty = tuple(oid for oid in plan.commits if commits[oid].tree != commits[commits[oid].parents[0]].tree)
        paths = _changed_paths(work, nonempty, env)
        if paths is None:
            return None
        replay._paths = paths
        # A tree-backed attr lookup would read a symlink as a blob, unlike a
        # checkout. The mapped-parent chain starts at the target; no pick may
        # introduce a differently-cased or nonregular control.
        listing = _git(work, "ls-tree", "-r", "-t", "-z", plan.target, env=env).stdout
        for row in listing.rstrip(b"\0").split(b"\0") if listing else ():
            meta, path = row.split(b"\t", 1)
            mode = meta.split(b" ", 1)[0]
            if mode == b"160000" or (_control(path) and not _normal_control(path, mode)):
                return None
        ident = _git(work, "var", "GIT_COMMITTER_IDENT", env=env, check=False)
        if ident.returncode or not _ident_valid(ident.stdout.removesuffix(b"\n")):
            return None
        return replay

    def _ancestor(self, older: str, younger: str) -> bool:
        if older == younger:
            return True
        result = _git(self.work, "merge-base", "--is-ancestor", older, younger, env=self._env, check=False)
        if result.returncode not in (0, 1):
            raise GitError(result.stderr.decode(errors="replace").strip() or "cannot prove object replay ancestry")
        return result.returncode == 0

    def _resolve(
        self,
        original: str,
        original_parent: str,
        parent: str,
        tree: str,
        stages: dict[bytes, dict[int, Stage]],
        parent_attrs: dict[bytes, PathAttrs],
    ) -> tuple[str, tuple[Resolution, ...]] | None:
        paths = set(stages)
        if any(_control(path) for path in paths):
            return None
        base, current, incoming = (
            tree_entries(self.work, ref, paths=paths) for ref in (original_parent, parent, original)
        )
        for path, entries in stages.items():
            if entries.keys() != {1, 2, 3}:
                return None
            left, head, right = entries[1], entries[2], entries[3]
            if not left.mode == head.mode == right.mode or left.mode not in _FILE_MODES:
                return None
            if len({left.oid, head.oid, right.oid}) != 3:
                return None
            if any(
                endpoint.get(path) != (stage.mode, stage.oid)
                for endpoint, stage in ((base, left), (current, head), (incoming, right))
            ):
                return None
        result_entries = tree_entries(self.work, tree, paths=paths)
        if any(result_entries.get(path, (None,))[0] != entries[1].mode for path, entries in stages.items()):
            return None
        attrs = {path: parent_attrs[path] for path in paths}
        origins = dict.fromkeys((self.plan.cut, self.plan.source, self.plan.target, original, original_parent, tree))
        if any(read_attrs(self.work, paths, source=ref) != attrs for ref in origins if ref != parent):
            return None
        sizes = blob_sizes(self.work, (stage.oid for entries in stages.values() for stage in entries.values()))
        if any(size > _MAX_BLOB for size in sizes.values()):
            return None
        edits = {}
        resolutions = []
        with object_reader(self.work, "blob") as read:
            for path, entries in stages.items():
                proved = structural_merge(
                    path, read(entries[1].oid), read(entries[2].oid), read(entries[3].oid), attrs[path]
                )
                if proved is None:
                    return None
                payload, driver = proved
                mode = entries[1].mode
                oid = store_bytes(payload, self._algo, self.work / ".git" / "objects")
                edits[path] = (mode, oid)
                resolutions.append(Resolution(path, mode, oid=oid, driver=driver))
        return write_tree(self.work, edits, self.scratch, base=tree), tuple(resolutions)

    def _prove_transfers(
        self, base: str, parent: str, incoming: str, changes: dict[bytes, bytes], paths: Set[bytes]
    ) -> dict[bytes, Entry | None] | None:
        # An addition and a deletion in the original action could be a rename,
        # even if one side's object ID or mode also changed. There is no such
        # pairing available for a one-sided update of an existing regular file.
        statuses = set(changes.values())
        for path in paths:
            status = changes[path]
            if (
                _control(path)
                or (status == b"A" and b"D" in statuses)
                or (status == b"D" and b"A" in statuses)
                or _related(path, changes.keys(), exact=False)
            ):
                return None
        old = _transfer_entries(self.work, base, paths, self._env)
        if old is None or old != _transfer_entries(self.work, parent, paths, self._env):
            return None
        theirs = _transfer_entries(self.work, incoming, paths, self._env)
        if theirs is None or any(old[path] == theirs[path] for path in paths):
            return None
        return theirs

    def _transfers_match(self, tree: str, entries: dict[bytes, Entry | None], attrs: dict[bytes, PathAttrs]) -> bool:
        return (
            _transfer_entries(self.work, tree, entries.keys(), self._env) == entries
            and read_attrs(self.work, entries, source=tree) == attrs
        )

    def pick(self, original: str, parent: str) -> ObjectPick | None:
        if (
            self._pending is not None
            or self._index == len(self.plan.commits)
            or original != self.plan.commits[self._index]
            or parent != self._parent
        ):
            raise LgitError("object pick is not the next verified linear replay action")
        commit = self._commits[original]
        (original_parent,) = commit.parents
        original_base = self._commits[original_parent].tree
        resolutions: tuple[Resolution, ...] = ()
        if commit.tree == original_base:
            tree = self._commits[parent].tree
        else:
            changes = self._paths[original]
            changed = changes.keys()
            if original_parent == parent:
                tree = commit.tree
            else:
                controls = _control_scopes(changed)
                try:
                    attrs = read_attrs(self.work, changed | controls, source=parent)
                except GitError as exc:
                    if "unknown option" in str(exc) and "source" in str(exc):
                        return None
                    raise
                if any(attrs[path].protected() for path in controls):
                    return None
                transfer_attrs = {path: attrs[path] for path in changed if attrs[path].merge not in _MERGE_DRIVERS}
                transfers = None
                if transfer_attrs:
                    transfers = self._prove_transfers(
                        original_base, parent, commit.tree, changes, transfer_attrs.keys()
                    )
                    if transfers is None:
                        return None
                merged = _git(
                    self.work,
                    "merge-tree",
                    "--write-tree",
                    "-z",
                    "--messages",
                    f"--merge-base={original_parent}",
                    parent,
                    original,
                    env=self._env | {"GIT_ATTR_SOURCE": parent},
                    check=False,
                )
                if merged.returncode == 129 and b"usage: git merge-tree" in merged.stderr:
                    return None
                if merged.returncode not in (0, 1):
                    raise GitError(
                        merged.stderr.decode(errors="replace").strip() or "ort merge failed during object replay"
                    )
                if merged.stderr:
                    return None  # Warnings may describe state the replay did not model; native replay decides.
                parsed = _merge_output(merged.stdout, len(original))
                if parsed is None:
                    return None
                tree, stages, auto, conflicts = parsed
                if bool(merged.returncode) != bool(stages) or stages.keys() != conflicts or not conflicts <= auto:
                    return None
                if not auto <= changed:
                    return None
                if transfers and any(_related(path, auto) for path in transfers):
                    return None
                if stages:
                    if not _stripspace_is_verbatim(commit.message) or commit.author.endswith(b" -0000"):
                        return None
                    resolved = self._resolve(original, original_parent, parent, tree, stages, attrs)
                    if resolved is None:
                        return None
                    tree, resolutions = resolved
                if transfers:
                    if not self._transfers_match(tree, transfers, transfer_attrs):
                        return None
                    self._transfers = transfers, transfer_attrs
        self._pending = ObjectPick(original, original_parent, parent, tree, resolutions)
        return self._pending

    def commit(self, pick: ObjectPick, tree: str) -> str:
        """Write only the tree approved by the checkpoint verifier."""
        if pick is not self._pending:
            raise LgitError("object commit does not correspond to the current pending pick")
        _oid(tree.encode(), length=len(pick.original))
        if tree != pick.tree and self._transfers and not self._transfers_match(tree, *self._transfers):
            raise WorkspaceBlocked("checkpoint repair changed an exact one-sided object transfer")
        original = self._commits[pick.original]
        # Git fast-forwards an unchanged pick. Otherwise its parent/tree have
        # changed and the original signature must not be attached to the rewrite.
        if pick.parent == pick.original_parent and tree == original.tree:
            oid = pick.original
        else:
            ident = _git(self.work, "var", "GIT_COMMITTER_IDENT", env=self._env).stdout.removesuffix(b"\n")
            if not _ident_valid(ident):
                raise GitError("the private object replay committer is no longer usable")
            data = b"".join(
                (
                    f"tree {tree}\nparent {pick.parent}\nauthor ".encode(),
                    original.author,
                    b"\ncommitter ",
                    ident,
                    b"\n\n",
                    original.message,
                )
            )
            raw = _git(self.work, "hash-object", "-t", "commit", "-w", "--stdin", env=self._env, data=data).stdout
            oid = _oid(raw.removesuffix(b"\n"), length=len(pick.original))
            self._commits[oid] = _Commit(tree, (pick.parent,), original.author, original.message, True)
        self._index += 1
        self._parent = oid
        self._pending = None
        self._transfers = None
        return oid
