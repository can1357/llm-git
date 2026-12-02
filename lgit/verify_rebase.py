"""Audit a rewritten Git history without consulting the live index or worktree."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import asdict, dataclass, field
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from .errors import GitError, LgitError
from .rebase_journal import Transaction, transactions
from .rebase_plan import native_git_env
from .rebase_types import Stage
from .rebase_verify import _diff, _entries, _name, object_candidates
from .rebase_workspace_git import object_sizes, read_attrs, read_objects

_SCOPE = "Pinned commit graph and per-commit tree replay; no worktree, index, or semantic conflict attestation."
_OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_REFLOG = re.compile(rb"^rebase(?: -i)? \((start|finish|abort)\): (.*)$")


class _Indeterminate(LgitError):
    pass


class _Git:
    def __init__(self, root: Path, *, isolated: bool = False) -> None:
        self.root = root
        self.env = native_git_env()
        self.env["GIT_ALLOW_PROTOCOL"] = ""
        if isolated:
            self.env.update(
                GIT_CONFIG_NOSYSTEM="1",
                GIT_CONFIG_GLOBAL=os.devnull,
                GIT_ATTR_NOSYSTEM="1",
                GIT_AUTHOR_NAME="lgit verify-rebase",
                GIT_AUTHOR_EMAIL="lgit@localhost",
                GIT_AUTHOR_DATE="@1 +0000",
                GIT_COMMITTER_NAME="lgit verify-rebase",
                GIT_COMMITTER_EMAIL="lgit@localhost",
                GIT_COMMITTER_DATE="@1 +0000",
            )

    def run(
        self, *args: str, data: bytes | None = None, allow: tuple[int, ...] = (0,)
    ) -> subprocess.CompletedProcess[bytes]:
        result = subprocess.run(
            ("git", "--no-pager", "-c", "core.fsmonitor=false", *args),
            cwd=self.root,
            env=self.env,
            capture_output=True,
            input=data,
            check=False,
        )
        if result.returncode not in allow:
            detail = result.stderr.decode(errors="replace").strip()
            raise GitError(f"{args[0]}: {detail or f'exit {result.returncode}'}")
        return result

    def one(self, *args: str) -> str:
        return os.fsdecode(self.run(*args).stdout.removesuffix(b"\n"))

    def pin(self, value: str, option: str) -> str:
        result = self.run("rev-parse", "--verify", "--quiet", "--end-of-options", f"{value}^{{commit}}", allow=(0, 1))
        oid = result.stdout.decode("ascii").strip()
        if not _OID.fullmatch(oid):
            raise LgitError(f"{option}: {value!r} is not a local commit reference")
        return oid

    def ancestor(self, old: str, new: str) -> bool:
        return old == new or self.run("merge-base", "--is-ancestor", old, new, allow=(0, 1)).returncode == 0

    def bases(self, a: str, b: str) -> tuple[str, ...]:
        return tuple(self.run("merge-base", "--all", a, b, allow=(0, 1)).stdout.decode("ascii").split())


@dataclass(frozen=True, slots=True)
class _Commit:
    oid: str
    tree: str
    parents: tuple[str, ...]
    author: bytes
    subject: str
    body: bytes

    @property
    def identity(self) -> tuple[bytes, bytes]:
        return self.author, self.body


def _history(repo: _Git, base: str, tip: str) -> dict[str, _Commit]:
    raw = repo.run(
        "log",
        "--topo-order",
        "--reverse",
        "--no-show-signature",
        "--no-notes",
        "--encoding=UTF-8",
        "--format=%H%x00%T%x00%P%x00%an%x0A%ae%x0A%at%x00%s%x00%B",
        "-z",
        f"^{base}",
        tip,
        "--",
    ).stdout
    if not raw:
        return {}
    fields = iter(raw.removesuffix(b"\0").split(b"\0"))
    history = {}
    for oid_b, tree, parents, author, subject, body in zip(*[fields] * 6, strict=True):
        oid = oid_b.decode("ascii")
        history[oid] = _Commit(
            oid,
            tree.decode("ascii"),
            tuple(parents.decode("ascii").split()),
            author,
            subject.decode("utf-8", "replace"),
            body,
        )
    return history


@dataclass(slots=True)
class _Issue:
    kind: str
    detail: str
    old: str | None = None
    new: str | None = None
    paths: list[str] = field(default_factory=list)
    severity: str = "difference"


@dataclass(slots=True)
class _Pair:
    old: str
    new: str
    subject: str
    evidence: str
    old_parents: tuple[str, ...]
    new_parents: tuple[str, ...]
    expected_parents: tuple[str | None, ...] | None = None


@dataclass(slots=True)
class _Report:
    version: int = 1
    status: str = "indeterminate"
    scope: str = _SCOPE
    old_tip: str | None = None
    new_tip: str | None = None
    onto: str | None = None
    old_base: str | None = None
    onto_source: str | None = None
    old_base_source: str | None = None
    old_count: int | None = None
    new_count: int | None = None
    reordered: bool = False
    pairs: list[_Pair] = field(default_factory=list)
    issues: list[_Issue] = field(default_factory=list)
    notes: list[_Issue] = field(default_factory=list)


def _branches(repo: _Git, new_tip: str, new: str) -> dict[str, str]:
    ref = repo.run("rev-parse", "--symbolic-full-name", "--verify", "--end-of-options", new_tip, allow=(0, 1, 128))
    named = os.fsdecode(ref.stdout).strip()
    raw = repo.run("for-each-ref", f"--points-at={new}", "--format=%(refname)%00%(upstream)", "refs/heads").stdout
    result = {}
    for line in raw.split(b"\n"):
        if not line:
            continue
        branch, upstream = map(os.fsdecode, line.split(b"\0", 1))
        if not named.startswith("refs/heads/") or branch == named:
            result[branch] = upstream
    return result


def _reflog_onto(repo: _Git, old: str, new: str, branches: Iterable[str]) -> set[str]:
    candidates: set[str] = set()
    for ref in ("HEAD", *branches):
        if repo.run("reflog", "exists", ref, allow=(0, 1)).returncode:
            continue
        raw = repo.run("reflog", "show", "--format=%H%x00%gs", ref, "--").stdout
        log = [line.split(b"\0", 1) for line in raw.split(b"\n") if b"\0" in line]
        for i, (oid, text) in enumerate(log[:-1]):
            if oid != new.encode() or not (match := _REFLOG.fullmatch(text)) or match[1] != b"finish":
                continue
            if ref != "HEAD":
                destination = re.search(rb" onto ([0-9a-f]+)$", match[2])
                if destination and log[i + 1][0] == old.encode() and _OID.fullmatch(destination[1].decode()):
                    candidates.add(destination[1].decode())
                continue
            for j in range(i + 1, len(log) - 1):
                start = _REFLOG.fullmatch(log[j][1])
                if start is None:
                    continue
                if start[1] == b"start" and log[j + 1][0] == old.encode():
                    candidates.add(log[j][0].decode())
                break
    return candidates


def _records(repo: _Git, old: str, new: str) -> list[Transaction]:
    store = Path(repo.one("rev-parse", "--path-format=absolute", "--git-dir")) / "llm-git" / "rebase"
    if not store.is_dir():
        return []
    records = []
    for path in transactions(store):
        try:
            tx = Transaction.load(repo.root, path)
        except LgitError:
            continue  # A journal isn't required for this independent audit.
        if (
            tx.verified == new
            and tx.plan.source == old
            and all(isinstance(pin, str) and _OID.fullmatch(pin) for pin in (tx.plan.cut, tx.plan.target))
        ):
            records.append(tx)
    return records


def _boundaries(
    repo: _Git, report: _Report, old: str, new: str, new_ref: str, onto: str | None, old_base: str | None
) -> list[Transaction]:
    if onto is not None:
        report.onto = repo.pin(onto, "--onto")
        report.onto_source = "explicit"
        if not repo.ancestor(report.onto, new):
            raise LgitError("--onto must be an ancestor of --new-tip")
    if old_base is not None:
        report.old_base = repo.pin(old_base, "--old-base")
        report.old_base_source = "explicit"
        if not repo.ancestor(report.old_base, old):
            raise LgitError("--old-base must be an ancestor of <old-tip>")
    records = _records(repo, old, new)
    branches = _branches(repo, new_ref, new) if onto is None or old_base is None else {}
    upstreams = set(branches.values()) - {""}
    if report.onto is None:
        possible = {tx.plan.target for tx in records}
        source = "private rebase record"
        if not possible:
            possible = _reflog_onto(repo, old, new, branches)
            source = "matching rebase reflog"
        if not possible:
            source = "configured upstream"
            for ref in sorted(upstreams):
                try:
                    possible.add(repo.pin(ref, "configured upstream"))
                except LgitError:
                    continue
        if len(possible) != 1 or not repo.ancestor(next(iter(possible)), new):
            raise _Indeterminate("Cannot determine a unique destination; pass --onto <commit beneath the new series>.")
        report.onto = next(iter(possible))
        report.onto_source = source
    records = [tx for tx in records if tx.plan.target == report.onto]
    # A plan excludes everything reachable from its cut. On diverged branches
    # the cut is often the destination, not an ancestor of the original tip.
    record_bases: dict[str, str] = {}
    for cut in {tx.plan.cut for tx in records}:
        try:
            bases = repo.bases(old, cut)
        except GitError:
            continue
        if len(bases) == 1:
            record_bases[cut] = bases[0]
    if report.old_base is None:
        cuts = {record_bases.get(tx.plan.cut) for tx in records}
        if len(cuts) == 1 and (base := next(iter(cuts))) is not None:
            report.old_base = base
            report.old_base_source = "private rebase record"
        elif not cuts:
            bases = repo.bases(old, report.onto)
            if len(bases) == 1:
                forks = {
                    point.decode("ascii")
                    for ref in sorted(upstreams)
                    if repo.run("rev-parse", "--verify", "--quiet", ref, allow=(0, 1)).stdout.strip()
                    == report.onto.encode()
                    and (point := repo.run("merge-base", "--fork-point", ref, old, allow=(0, 1)).stdout.strip())
                }
                if not forks - set(bases):
                    (report.old_base,) = bases
                    report.old_base_source = "unique merge base of old tip and destination"
        if report.old_base is None:
            raise _Indeterminate("Cannot determine the old replay cut; pass --old-base <parent of the old series>.")
    return [tx for tx in records if record_bases.get(tx.plan.cut) == report.old_base]


@dataclass(frozen=True, slots=True)
class _Merge:
    tree: str
    conflicts: frozenset[bytes] = frozenset()
    stages: dict[bytes, dict[int, Stage]] = field(default_factory=dict)


class _Replay:
    def __init__(self, repo: _Git, histories: Iterable[_Commit]) -> None:
        self.repo = repo
        self.trees = {commit.oid: commit.tree for commit in histories}
        self.synthetic: dict[tuple[str, str | None], str] = {}
        self.paths: dict[str, frozenset[bytes]] = {}
        self.direct_base: bool | None = None

    def tree(self, oid: str) -> str:
        if oid not in self.trees:
            self.trees[oid] = self.repo.one("rev-parse", "--verify", f"{oid}^{{tree}}")
        return self.trees[oid]

    def change_paths(self, commit: _Commit) -> frozenset[bytes]:
        if commit.oid not in self.paths:
            self.paths[commit.oid] = frozenset(
                _diff(self.repo.root, commit.parents[0] if commit.parents else None, commit.oid)
            )
        return self.paths[commit.oid]

    def patch_id(self, commit: _Commit) -> str | None:
        if len(commit.parents) != 1 or self.tree(commit.parents[0]) == commit.tree:
            return None
        patch = self.repo.run(
            "diff-tree",
            "--no-commit-id",
            "-r",
            "-p",
            "--binary",
            "--full-index",
            "--no-renames",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            commit.parents[0],
            commit.oid,
            "--",
        ).stdout
        rows = self.repo.run("patch-id", "--stable", data=patch).stdout.split()
        return rows[0].decode("ascii") if rows else None

    def merge(self, current: str, incoming: str, *, base: str | None = None) -> _Merge:
        override = (f"--merge-base={base}",) if base else ("--allow-unrelated-histories",)
        result = self.repo.run("merge-tree", "--write-tree", "-z", *override, current, incoming, allow=(0, 1))
        tree_b, *sections = result.stdout.split(b"\0")
        tree = tree_b.decode("ascii")
        if not _OID.fullmatch(tree):
            raise GitError("merge-tree did not produce an expected tree")
        if not result.returncode:
            return _Merge(tree)
        fields = iter(sections)
        stages: dict[bytes, dict[int, Stage]] = defaultdict(dict)
        for line in fields:
            if not line:
                break
            meta, path = line.split(b"\t", 1)
            mode, oid, stage = meta.decode("ascii").split()
            stages[path][int(stage)] = Stage(mode, oid)
        conflicts = set(stages)
        for count in fields:
            if not count:
                break
            paths = tuple(next(fields) for _ in range(int(count)))
            condition = next(fields)
            next(fields)  # human message; the preceding type and paths are stable
            if condition.startswith(b"CONFLICT"):
                conflicts.update(paths)
        if not conflicts:
            raise GitError("merge-tree did not identify the paths of its conflicts")
        return _Merge(tree, frozenset(conflicts), dict(stages))

    def accepts_explicit_base(self) -> bool:
        if self.direct_base is None:
            help_result = self.repo.run("merge-tree", "-h", allow=(0, 129))
            self.direct_base = b"--merge-base" in help_result.stdout + help_result.stderr
        return self.direct_base

    def combine(self, base: str, current: str, incoming: str) -> _Merge:
        if base == incoming or current == incoming:
            return _Merge(current)
        if base == current:
            return _Merge(incoming)

        # These are trees, not branch tips. Synthetic siblings give merge-tree
        # commit inputs with the exact requested base on every supported Git.
        def commit(tree: str, parent: str | None = None) -> str:
            key = tree, parent
            if key not in self.synthetic:
                args = ("-p", parent) if parent else ()
                self.synthetic[key] = (
                    self.repo.run("commit-tree", tree, "--no-gpg-sign", *args, data=b"lgit audit merge input\n")
                    .stdout.decode("ascii")
                    .strip()
                )
            return self.synthetic[key]

        ancestor = commit(base)
        return self.merge(commit(current, ancestor), commit(incoming, ancestor))

    def pick(self, original: _Commit, parent: str) -> _Merge:
        (base,) = original.parents
        before, current = self.tree(base), self.tree(parent)
        if before == original.tree or current == original.tree:
            return _Merge(current)
        if before == current:
            return _Merge(original.tree)
        if self.accepts_explicit_base():
            return self.merge(parent, original.oid, base=base)
        return self.combine(before, current, original.tree)


def _chain(history: dict[str, _Commit], base: str) -> bool:
    for commit in history.values():
        if commit.parents != (base,):
            return False
        base = commit.oid
    return True


def _mapping(
    replay: _Replay,
    old: dict[str, _Commit],
    new: dict[str, _Commit],
    records: list[Transaction],
    old_base: str,
    onto: str,
    linear: bool,
) -> dict[str, tuple[str, str]]:
    paired: dict[str, tuple[str, str]] = {}
    available = set(new)

    def pair(a: str, b: str, evidence: str) -> None:
        paired[a] = b, evidence
        available.remove(b)

    for oid in old:
        if oid in available:
            pair(oid, oid, "exact commit")
    hints: dict[str, set[str]] = defaultdict(set)
    for tx in records:
        try:
            sealed = object_candidates(tx.directory, tx.plan)
        except GitError, OSError, ValueError:
            continue  # Incomplete or mixed journals are not mapping evidence.
        if sealed is not None and sealed.get(tx.plan.source) != tx.verified:
            continue
        proof = tx.directory / "object-replay" if sealed is not None else tx.directory
        for oid in old.keys() - paired.keys():
            try:
                row = json.loads((proof / "checkpoints" / f"{oid}.json").read_bytes())
            except OSError, ValueError:
                continue
            if not isinstance(row, dict) or row.get("original") != oid or row.get("passed") is not True:
                continue
            candidate = row.get("commit")
            if sealed is not None and sealed.get(oid) != candidate:
                continue
            if isinstance(candidate, str) and candidate in available and row.get("tree") == new[candidate].tree:
                hints[oid].add(candidate)
    claimed: dict[str, list[str]] = defaultdict(list)
    for oid, values in hints.items():
        if len(values) == 1:
            claimed[next(iter(values))].append(oid)
    for candidate, claims in claimed.items():
        if len(claims) == 1:
            pair(claims[0], candidate, "private checkpoint map")

    def groups(
        key: Callable[[_Commit], Hashable | None],
    ) -> Iterable[tuple[list[_Commit], list[_Commit]]]:
        lhs: dict[Hashable, list[_Commit]] = defaultdict(list)
        rhs: dict[Hashable, list[_Commit]] = defaultdict(list)
        for oid, commit in old.items():
            if oid not in paired and (k := key(commit)) is not None:
                lhs[k].append(commit)
        for oid, commit in new.items():
            if oid in available and (k := key(commit)) is not None:
                rhs[k].append(commit)
        for k, originals in lhs.items():
            if k in rhs:
                yield originals, rhs[k]

    patches: dict[str, str | None] = {}

    def patch(c: _Commit) -> str | None:
        if c.oid not in patches:
            patches[c.oid] = replay.patch_id(c)
        return patches[c.oid]

    def patch_and_identity(c: _Commit) -> Hashable | None:
        patch_id = patch(c)
        return (patch_id, c.identity) if patch_id else None

    for key, evidence in (
        (patch_and_identity, "patch + author/message"),
        (patch, "stable patch ID"),
        (lambda c: c.identity, "author/message"),
    ):
        for left, right in groups(key):
            if len(left) == len(right) == 1:
                pair(left[0].oid, right[0].oid, evidence)
    for left, right in groups(lambda c: (c.author, c.subject)):
        if (
            len(left) == len(right) == 1
            and left[0].subject
            and (
                len(left[0].parents) > 1
                and len(right[0].parents) > 1
                or replay.change_paths(left[0]) & replay.change_paths(right[0])
            )
        ):
            pair(left[0].oid, right[0].oid, "author/subject + compatible scope")

    projected = {oid: candidate for oid, (candidate, _) in paired.items()} | {old_base: onto}
    for left, right in groups(lambda c: c.body or None):
        if len(left) != 1 or len(right) != 1:
            continue
        a, b = left[0], right[0]
        anchor = any(projected.get(p, p) in b.parents for p in a.parents)
        if anchor and (
            len(a.parents) > 1
            or len(b.parents) > 1
            or replay.change_paths(a) & replay.change_paths(b)
            or not replay.change_paths(a)
            and not replay.change_paths(b)
        ):
            pair(a.oid, b.oid, "message + mapped parent and compatible role")

    # Repeated identities may be distinguished by already-mapped immediate parents.
    # On linear histories identical edits are interchangeable only if their exact
    # preimage/postimage, metadata and multiplicity agree within each side.
    while True:
        count = len(paired)
        projected = {oid: candidate for oid, (candidate, _) in paired.items()} | {old_base: onto}
        for left, right in groups(lambda c: c.identity):
            by_parents: dict[tuple[str, ...], list[_Commit]] = defaultdict(list)
            for c in left:
                if all(p not in old or p in projected for p in c.parents):
                    by_parents[tuple(projected.get(p, p) for p in c.parents)].append(c)
            candidates: dict[tuple[str, ...], list[_Commit]] = defaultdict(list)
            for c in right:
                candidates[c.parents].append(c)
            for parents, originals in by_parents.items():
                matches = candidates.get(parents, [])
                if len(originals) == len(matches) == 1:
                    pair(originals[0].oid, matches[0].oid, "author/message + parent topology")
        if count == len(paired):
            break
    if linear:

        def delta(c: _Commit) -> Hashable:
            return c.identity, tuple(sorted(_diff(replay.repo.root, c.parents[0], c.oid).items()))

        for left, right in groups(delta):
            if len(left) == len(right) > 1:
                for a, b in zip(left, right, strict=True):
                    pair(a.oid, b.oid, "identical repeated edit in occurrence order")
    return paired


def _bullet_form(data: bytes) -> bytes | None:
    """Sort only flat Markdown bullet lists under a heading, preserving all surrounding source."""
    from .format_markdown import _MARKDOWN

    try:
        text = data.decode("utf-8")
    except UnicodeError:
        return None
    if b"\0" in data:
        return None
    lines = data.splitlines(keepends=True)
    tokens = _MARKDOWN.parse(text)
    headed = False
    replacements: list[tuple[int, int, tuple[bytes, ...]]] = []
    for i, token in enumerate(tokens):
        if token.level != 0:
            continue
        if token.type == "heading_open":
            headed = token.tag != "h1"
        if not headed or token.type != "bullet_list_open" or token.map is None:
            continue
        j = i + 1
        items: list[tuple[int, int]] = []
        paragraphs = 0
        while j < len(tokens) and tokens[j].level > 0:
            item = tokens[j]
            if item.level == 1 and item.type == "list_item_open" and item.map is not None:
                a, b = item.map
                while b > a and not lines[b - 1].strip():
                    b -= 1
                items.append((a, b))
                paragraphs = 0
            elif item.level == 1 and item.type == "list_item_close":
                if paragraphs != 1:
                    break
            elif item.level == 2 and item.type == "paragraph_open":
                paragraphs += 1
            elif item.type not in {"paragraph_close", "inline"}:
                break
            j += 1
        else:
            if len(items) < 2 or not all(a < b and all(line.endswith(b"\n") for line in lines[a:b]) for a, b in items):
                continue
            entries = sorted(tuple(lines[a:b]) for a, b in items)
            replacements.extend((a, b, entry) for (a, b), entry in zip(items, entries, strict=True))
    if not replacements:
        return data
    parts = []
    offset = 0
    for a, b, entry in replacements:
        parts.extend(lines[offset:a])
        parts.extend(entry)
        offset = b
    parts.extend(lines[offset:])
    return b"".join(parts)


def _changelog(path: bytes) -> bool:
    return path.rsplit(b"/", 1)[-1].lower() == b"changelog.md"


def _ordered_only(expected: bytes, actual: bytes) -> bool:
    form = _bullet_form(expected)
    return form is not None and form == _bullet_form(actual)


def _conflict_paths(path: bytes, conflicts: frozenset[bytes]) -> bool:
    return any(path == conflict or path.startswith(conflict + b"/") for conflict in conflicts)


def _compare(report: _Report, replay: _Replay, a: _Commit, b: _Commit, expected: _Merge, *, pick: bool = False) -> None:
    root = replay.repo.root
    changes = _diff(root, expected.tree, b.tree)
    drift: set[bytes] = set()
    order_only: set[bytes] = set()
    conflicts = set(expected.conflicts)
    for path, (wanted, actual) in changes.items():
        if _conflict_paths(path, expected.conflicts):
            continue
        if (
            _changelog(path)
            and wanted
            and actual
            and wanted.mode == actual.mode
            and wanted.mode in {"100644", "100755"}
        ):
            blobs = read_objects(root, "blob", (wanted.oid, actual.oid))
            if _ordered_only(blobs[wanted.oid], blobs[actual.oid]):
                order_only.add(path)
                continue
        drift.add(path)
    if pick and expected.stages:
        # Reuse the same proof as the resolver, but never trust its staged bytes,
        # its decision ledger, or a formatter/generator executed by the repo.
        from .rebase_drivers import structural_merge

        inputs = {
            path: sides
            for path, sides in expected.stages.items()
            if sides.keys() == {1, 2, 3}
            and sides[1].mode in ("100644", "100755")
            and sides[1].mode == sides[2].mode == sides[3].mode
        }
        revisions = dict.fromkeys((*a.parents, *b.parents, a.oid, b.oid))
        try:
            policies = [read_attrs(root, inputs, source=rev) for rev in revisions] if inputs else []
        except GitError:
            policies = []  # No pinned attribute evidence on older Git.
        if policies:
            actual_entries = _entries(root, b.tree, inputs)
            sizes = object_sizes(root, "blob", (s.oid for sides in inputs.values() for s in sides.values()))
            for path, sides in inputs.items():
                if any(sizes[s.oid] > 1 << 20 for s in sides.values()):
                    continue
                policy = policies[0][path]
                if any(p.get(path) != policy for p in policies[1:]):
                    continue
                blobs = read_objects(root, "blob", (s.oid for s in sides.values()))
                proved = structural_merge(path, blobs[sides[1].oid], blobs[sides[2].oid], blobs[sides[3].oid], policy)
                if proved is None:
                    continue
                wanted_contents, driver = proved
                conflicts.discard(path)
                actual_entry = actual_entries.get(path)
                if actual_entry and actual_entry.mode == sides[1].mode:
                    hasher = hashlib.new(
                        "sha1" if len(actual_entry.oid) == 40 else "sha256",
                        f"blob {len(wanted_contents)}\0".encode("ascii"),
                    )
                    hasher.update(wanted_contents)
                    if hasher.hexdigest() == actual_entry.oid:
                        continue
                    if (
                        driver == "changelog"
                        and object_sizes(root, "blob", [actual_entry.oid])[actual_entry.oid] <= 1 << 20
                    ):
                        actual_contents = read_objects(root, "blob", (actual_entry.oid,))[actual_entry.oid]
                        if _ordered_only(wanted_contents, actual_contents):
                            order_only.add(path)
                            continue
                drift.add(path)
    for kind, detail, paths, severity, destination in (
        ("file_drift", "Tree differs from the independently expected replay.", drift, "difference", report.issues),
        (
            "conflict_resolution",
            "Three-way conflict; the chosen resolution is not mechanically proven.",
            conflicts,
            "unproven",
            report.issues,
        ),
        ("changelog_bullet_order", "Only scoped changelog bullet order differs.", order_only, "note", report.notes),
    ):
        if paths:
            destination.append(_Issue(kind, detail, a.oid, b.oid, [_name(p) for p in sorted(paths)], severity))


def _merge_replay(replay: _Replay, a: _Commit, b: _Commit) -> _Merge | None:
    if a.parents == b.parents:
        return _Merge(a.tree)
    if len(a.parents) != 2 or len(b.parents) != 2:
        return None
    old_auto = replay.merge(*a.parents)
    new_auto = replay.merge(*b.parents)
    if tuple(map(replay.tree, a.parents)) == tuple(map(replay.tree, b.parents)) and tuple(
        map(replay.tree, replay.repo.bases(*a.parents))
    ) == tuple(map(replay.tree, replay.repo.bases(*b.parents))):
        return _Merge(a.tree)
    reapplied = replay.combine(old_auto.tree, new_auto.tree, a.tree)
    return _Merge(reapplied.tree, old_auto.conflicts | new_auto.conflicts | reapplied.conflicts)


def _missing(
    report: _Report,
    replay: _Replay,
    old: dict[str, _Commit],
    new: dict[str, _Commit],
    mapped: dict[str, tuple[str, str]],
    onto: str,
) -> None:
    paired_new = {new_oid for new_oid, _ in mapped.values()}
    extra = [c for oid, c in new.items() if oid not in paired_new]
    extra_at: dict[bytes, set[str]] = defaultdict(set)
    for commit in extra:
        for path in replay.change_paths(commit):
            extra_at[path].add(commit.oid)
        report.issues.append(_Issue("extra_commit", commit.subject, new=commit.oid))
    for oid, commit in old.items():
        delta = replay.change_paths(commit) if oid not in mapped or extra else ()
        if oid not in mapped:
            if (
                len(commit.parents) == 1
                and delta
                and (expected := replay.pick(commit, onto)).tree == replay.tree(onto)
                and not expected.conflicts
            ):
                detail = f"Patch already present at destination, but replay commit not retained: {commit.subject}"
                kind = "skipped_upstream"
            elif any(c.identity == commit.identity for c in extra):
                detail = f"Cannot pair repeated or ambiguous intent: {commit.subject}"
                kind = "ambiguous_mapping"
            else:
                detail = f"No retained replay found: {commit.subject}"
                kind = "missing_commit"
            report.issues.append(_Issue(kind, detail, old=oid))
        overlapping = {candidate for path in delta for candidate in extra_at.get(path, ())}
        if overlapping:
            report.notes.append(
                _Issue(
                    "possible_split_or_squash",
                    "Unpaired new changes overlap this original: " + ", ".join(sorted(overlapping)),
                    old=oid,
                    severity="note",
                )
            )


def _audit(
    report: _Report,
    replay: _Replay,
    old: dict[str, _Commit],
    new: dict[str, _Commit],
    records: list[Transaction],
    old_base: str,
    onto: str,
    old_tip: str,
    new_tip: str,
) -> None:
    linear = _chain(old, old_base) and _chain(new, onto)
    mapping = _mapping(replay, old, new, records, old_base, onto, linear)
    if linear:
        matched = {oid for oid, _ in mapping.values()}
        projection = [mapping[oid][0] for oid in old if oid in mapping]
        report.reordered = projection != [oid for oid in new if oid in matched]
    _missing(report, replay, old, new, mapping, onto)
    for a in old.values():
        if a.oid not in mapping:
            continue
        new_oid, evidence = mapping[a.oid]
        b = new[new_oid]
        pair = _Pair(a.oid, b.oid, a.subject, evidence, a.parents, b.parents)
        report.pairs.append(pair)
        if not linear:
            pair.expected_parents = tuple(
                mapping[p][0] if p in mapping else None if p in old else onto if p == old_base else p for p in a.parents
            )
            if pair.expected_parents != b.parents:
                report.issues.append(
                    _Issue(
                        "merge_parents" if max(len(a.parents), len(b.parents)) > 1 else "parents",
                        "Ordered parents differ from the mapped original topology.",
                        a.oid,
                        b.oid,
                    )
                )
        if a.identity != b.identity:
            report.notes.append(
                _Issue(
                    "commit_metadata",
                    "Author identity, author date or commit message changed.",
                    a.oid,
                    b.oid,
                    severity="note",
                )
            )
        if a.oid == b.oid:
            continue
        if len(a.parents) != len(b.parents):
            continue  # The parent count is already reported; there is no analogous replay.
        if not a.parents:
            _compare(report, replay, a, b, _Merge(a.tree))
        elif len(a.parents) == 1:
            _compare(report, replay, a, b, replay.pick(a, b.parents[0]), pick=True)
        else:
            expected = _merge_replay(replay, a, b)
            if expected is None:
                report.issues.append(
                    _Issue(
                        "merge_replay",
                        "Cannot prove a rewritten merge with more than two parents.",
                        a.oid,
                        b.oid,
                        severity="unproven",
                    )
                )
            else:
                _compare(report, replay, a, b, expected)
    if old_base == onto and replay.tree(old_tip) != replay.tree(new_tip):
        paths = _diff(replay.repo.root, old_tip, new_tip)
        report.issues.append(
            _Issue(
                "endpoint_drift",
                "Same-base replay must retain the exact old endpoint tree.",
                old_tip,
                new_tip,
                [_name(p) for p in sorted(paths)],
            )
        )


def _emit(report: _Report, json_output: bool) -> None:
    if json_output:
        print(json.dumps(asdict(report), ensure_ascii=True))
        return
    print(f"Rebase audit: {report.status}")
    if report.old_base and report.onto:
        print(f"  old: {report.old_base}..{report.old_tip} ({report.old_base_source})")
        print(f"  new: {report.onto}..{report.new_tip} ({report.onto_source})")
    if report.old_count is not None:
        print(
            f"  {len(report.pairs)} paired; {report.old_count} old, {report.new_count} new"
            + ("; reordered" if report.reordered else "")
        )
    for issue in (*report.issues, *report.notes):
        ids = " -> ".join(oid[:12] for oid in (issue.old, issue.new) if oid)
        paths = ", ".join(repr(path) for path in issue.paths)
        print(f"  {issue.kind}{f' [{ids}]' if ids else ''}: {issue.detail}{f' {paths}' if paths else ''}")
    print(report.scope)


def _alternate_line(path: str) -> bytes:
    def escape(match: re.Match[bytes]) -> bytes:
        byte = match[0]
        return b"\\" + byte if byte in (b'"', b"\\") else f"\\{byte[0]:03o}".encode("ascii")

    return b'"' + re.sub(rb'["\\\x00-\x1f\x7f-\xff]', escape, os.fsencode(path)) + b'"\n'


def run_verify_rebase(
    root: Path,
    old_tip: str,
    *,
    new_tip: str = "HEAD",
    onto: str | None = None,
    old_base: str | None = None,
    json_output: bool = False,
) -> int:
    """Return 0 for verified, 2 for differences/unknown proof, and 1 for input/operational errors."""
    report = _Report()
    try:
        repo = _Git(root)
        report.old_tip = old = repo.pin(old_tip, "<old-tip>")
        report.new_tip = new = repo.pin(new_tip, "--new-tip")
        grafts = Path(repo.one("rev-parse", "--path-format=absolute", "--git-path", "info/grafts"))
        if repo.one("rev-parse", "--is-shallow-repository") == "true" or grafts.is_file():
            raise _Indeterminate(
                "Cannot prove ancestry in a shallow or grafted repository; use complete, ungrafted history."
            )
        if repo.run("rev-parse", "--is-bare-repository").stdout == b"false\n":
            repo.root = Path(repo.one("rev-parse", "--show-toplevel")).resolve()
        records = _boundaries(repo, report, old, new, new_tip, onto, old_base)
        assert report.old_base is not None and report.onto is not None
        object_format = repo.one("rev-parse", "--show-object-format")
        objects = repo.one("rev-parse", "--path-format=absolute", "--git-path", "objects")
        with TemporaryDirectory(prefix="lgit-verify-rebase-") as directory:
            scratch = _Git(Path(directory), isolated=True)
            scratch.run("init", "--quiet", "--bare", "--template=", f"--object-format={object_format}")
            scratch.run("config", "--local", "core.attributesFile", os.devnull)
            # A C-quoted alternate works even when the requested Git directory contains spaces or newlines.
            (scratch.root / "objects" / "info" / "alternates").write_bytes(_alternate_line(objects))
            originals = _history(scratch, report.old_base, old)
            candidates = _history(scratch, report.onto, new)
            report.old_count, report.new_count = len(originals), len(candidates)
            replay = _Replay(scratch, chain(originals.values(), candidates.values()))
            _audit(report, replay, originals, candidates, records, report.old_base, report.onto, old, new)
        report.status = (
            "differences"
            if any(issue.severity == "difference" for issue in report.issues)
            else "indeterminate"
            if report.issues
            else "verified"
        )
        code = 2 if report.issues else 0
    except _Indeterminate as exc:
        report.issues.append(
            _Issue("boundary" if report.old_count is None else "unproven", str(exc), severity="unproven")
        )
        code = 2
    except (LgitError, OSError, ValueError, StopIteration) as exc:
        report.status = "error"
        report.issues.append(_Issue("error", str(exc), severity="error"))
        code = 1
    _emit(report, json_output)
    return code
