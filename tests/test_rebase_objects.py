import os
from dataclasses import dataclass, replace
from pathlib import Path
from subprocess import CompletedProcess

import pytest
from lgit import rebase_objects
from lgit.errors import GitError, LgitError
from lgit.rebase_objects import ObjectReplay, verify_commit_metadata
from lgit.rebase_types import Plan
from lgit.rebase_workspace import WorkspaceBlocked
from lgit.rebase_workspace_git import git, one, store_bytes, tree_entries, write_tree

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")

_AUTHOR = "O’Neil, Key <auth+pick@example.org> 1680000029 +0545".encode()
_SIGNATURES = (
    b"gpgsig -----BEGIN PGP SIGNATURE-----\n \n dummy\n -----END PGP SIGNATURE-----\n"
    b"gpgsig-sha256 -----BEGIN SSH SIGNATURE-----\n dummy\n -----END SSH SIGNATURE-----\n"
)
_PATH = b"CHANGELOG.md"
_HEADER = b"# Changelog\n\n## [Unreleased]\n\n### Added\n\n"
_BASE = _HEADER + b"- Initial entry\n"
_CURRENT = _HEADER + b"- Upstream entry\n- Initial entry\n"
_INCOMING = _HEADER + b"- Incoming entry\n- Initial entry\n"
_JOINED = _HEADER + b"- Upstream entry\n- Incoming entry\n- Initial entry\n"
_LFS_PATH = b"fixtures/files/report.docx"
_LFS_POLICY = b"*.docx filter=lfs diff=lfs merge=lfs -text\n"
_LFS_POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\nsize 123\n"


@dataclass
class _Repo:
    work: Path
    scratch: Path

    def tree(self, entries: dict[bytes, bytes | tuple[str, bytes] | None], *, base: str | None = None) -> str:
        edits = {}
        for path, value in entries.items():
            if value is None:
                edits[path] = None
                continue
            mode, data = value if isinstance(value, tuple) else ("100644", value)
            edits[path] = mode, store_bytes(data, "sha1", self.work / ".git" / "objects")
        return write_tree(self.work, edits, self.scratch, base=base)

    def commit(self, tree: str, *parents: str, message: bytes = b"pick\n", extra: bytes = b"") -> str:
        header = f"tree {tree}\n" + "".join(f"parent {parent}\n" for parent in parents)
        raw = header.encode() + b"author " + _AUTHOR + b"\ncommitter Old Committer <old@example.org> 1680000090 -0330\n"
        result = git(self.work, "hash-object", "-w", "-t", "commit", "--stdin", data=raw + extra + b"\n" + message)
        return result.stdout.decode().strip()

    def blob(self, tree: str, path: bytes) -> bytes:
        return git(self.work, "cat-file", "blob", tree_entries(self.work, tree, paths={path})[path][1]).stdout

    def plan(self, target: str, *commits: str, cut: str | None = None) -> Plan:
        return Plan(commits[-1], cut or target, target, commits, (), (), True, False, "replay")

    def start(self, plan: Plan) -> ObjectReplay | None:
        return ObjectReplay.open(self.work, self.scratch, plan)


@pytest.fixture
def objects(tmp_path: Path) -> _Repo:
    work = tmp_path / "lgit-rebase-objects-test"
    work.mkdir()
    git(work, "init", "-q", "--template=", "--object-format=sha1", private=True)
    (work / ".git" / "lgit-private").touch()
    git(work, "config", "user.name", "New Committer")
    git(work, "config", "user.email", "new@example.org")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return _Repo(work, scratch)


@pytest.fixture
def ort(objects: _Repo) -> None:
    status = git(objects.work, "merge-tree", "-h", allow=(0, 129))
    if b"merge-base <tree-ish>" not in status.stdout + status.stderr:
        pytest.skip("Git does not support an explicit merge-tree base")


@pytest.mark.usefixtures("ort")
def test_clean_series_keeps_exact_author_message_and_both_empty_commits_but_drops_old_signatures(
    objects: _Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_tree = objects.tree({b"unchanged": b"base\n"})
    base = objects.commit(base_tree)
    dest_tree = objects.tree({b"dest file": b"same\n"}, base=base_tree)
    dest = objects.commit(dest_tree, base)
    same = objects.commit(dest_tree, base, message=b"becomes empty\n")
    empty = objects.commit(dest_tree, same, message=b"")
    source_tree = objects.tree({b"other\tfile": b"incoming\n"}, base=dest_tree)
    message = b"subject remains  \n\n# not a Git comment in a clean pick\n" + "é long line\n".encode() * 3000
    source = objects.commit(source_tree, empty, message=message + b"no final newline", extra=_SIGNATURES)
    plan = objects.plan(dest, same, empty, source)
    replay = objects.start(plan)
    assert replay is not None

    pairs = []
    parent = dest
    for original, expect_tree in zip(plan.commits, (dest_tree, dest_tree, source_tree), strict=True):
        pick = replay.pick(original, parent)
        assert pick is not None and pick.tree == expect_tree
        assert pick.parent == parent and pick.original == original
        if original == same:
            with pytest.raises(LgitError, match="next verified"):
                replay.pick(empty, parent)
        parent = replay.commit(pick, pick.tree)
        pairs.append((original, parent))
    assert verify_commit_metadata(objects.work, tuple(pairs))
    assert one(objects.work, "rev-list", "--reverse", f"{dest}..{parent}").splitlines() == [oid for _, oid in pairs]
    candidate = git(objects.work, "cat-file", "commit", parent).stdout
    assert candidate.endswith(message + b"no final newline")
    assert b"\ngpgsig" not in candidate.partition(b"\n\n")[0]
    assert set(objects.work.iterdir()) == {objects.work / ".git"}
    assert not (objects.work / ".git" / "index").exists()
    assert not git(objects.work, "for-each-ref").stdout

    git(objects.work, "config", "commit.gpgsign", "false")
    monkeypatch.setenv("GIT_SEQUENCE_EDITOR", "true")
    git(objects.work, "switch", "--detach", source)
    git(objects.work, "rebase", "-i", "--reapply-cherry-picks", "--keep-empty", "--empty=keep", "--onto", dest, dest)
    native = one(objects.work, "rev-list", "--reverse", f"{dest}..HEAD").splitlines()
    assert verify_commit_metadata(objects.work, tuple(zip(native, (oid for _, oid in pairs), strict=True)))
    for actual, expected in zip(native, (oid for _, oid in pairs), strict=True):
        for field in ("%T", "%cn <%ce>"):
            assert one(objects.work, "show", "-s", f"--format={field}", actual) == one(
                objects.work, "show", "-s", f"--format={field}", expected
            )


@pytest.mark.usefixtures("ort")
def test_structural_conflict_has_exact_oid_mode_and_retains_unrelated_additions(objects: _Repo) -> None:
    attrs = {b".gitattributes": b"CHANGELOG.md text eol=lf\n"}
    base_tree = objects.tree({_PATH: ("100755", _BASE), **attrs})
    base = objects.commit(base_tree)
    dest_tree = objects.tree({_PATH: ("100755", _CURRENT), b"target-only": b"target\n"}, base=base_tree)
    dest = objects.commit(dest_tree, base)
    source_tree = objects.tree({_PATH: ("100755", _INCOMING), b"source-only": b"source\n"}, base=base_tree)
    source = objects.commit(source_tree, base)
    plan = objects.plan(dest, source)
    replay = objects.start(plan)
    assert replay is not None
    pick = replay.pick(source, dest)
    assert pick is not None and pick.original_parent == base
    (receipt,) = pick.resolutions
    mode, oid = tree_entries(objects.work, pick.tree, paths={_PATH})[_PATH]
    assert (receipt.path, receipt.mode, receipt.oid, receipt.data, receipt.driver) == (
        _PATH,
        "100755",
        oid,
        None,
        "changelog",
    )
    assert mode == "100755"
    assert objects.blob(pick.tree, _PATH) == _JOINED
    assert objects.blob(pick.tree, b"target-only") == b"target\n"
    assert objects.blob(pick.tree, b"source-only") == b"source\n"


@pytest.mark.usefixtures("ort")
def test_builtin_driver_uses_mapped_parent_attrs_without_a_checkout(objects: _Repo) -> None:
    base_tree = objects.tree({b"file": b"base\n"})
    base = objects.commit(base_tree)
    source = objects.commit(objects.tree({b"file": b"source\n"}, base=base_tree), base)
    dest_tree = objects.tree({b"file": b"dest\n", b".gitattributes": b"file merge=union\n"}, base=base_tree)
    dest = objects.commit(dest_tree, base)
    replay = objects.start(objects.plan(dest, source))
    assert replay is not None
    pick = replay.pick(source, dest)
    assert pick is not None
    assert objects.blob(pick.tree, b"file") == b"dest\nsource\n"


@pytest.mark.usefixtures("ort")
def test_clean_rename_delete_and_mode_are_carried_in_the_resulting_tree(objects: _Repo) -> None:
    base_tree = objects.tree({b"old name": b"keep\n", b"delete": b"remove\n", b"mode": b"file\n"})
    base = objects.commit(base_tree)
    dest = objects.commit(objects.tree({b"target-only": b"target\n"}, base=base_tree), base)
    source_tree = objects.tree(
        {b"old name": None, b"new name": b"keep\n", b"delete": None, b"mode": ("100755", b"file\n")}, base=base_tree
    )
    source = objects.commit(source_tree, base)
    replay = objects.start(objects.plan(dest, source))
    assert replay is not None
    pick = replay.pick(source, dest)
    assert pick is not None
    entries = tree_entries(objects.work, pick.tree)
    assert entries == tree_entries(objects.work, source_tree) | tree_entries(objects.work, dest, paths={b"target-only"})


@pytest.mark.usefixtures("ort")
@pytest.mark.parametrize("delete", [False, True], ids=["add", "delete"])
def test_one_sided_lfs_transfer_and_ordinary_clean_overlap(objects: _Repo, delete: bool) -> None:
    common = b"".join(f"line {i}\n".encode() for i in range(12))
    assets = {_LFS_PATH: _LFS_POINTER} if delete else {}
    base_tree = objects.tree({b".gitattributes": _LFS_POLICY, b"overlap": common} | assets)
    base = objects.commit(base_tree)
    dest_tree = objects.tree({b"overlap": common.replace(b"line 0", b"upstream edit")}, base=base_tree)
    dest = objects.commit(dest_tree, base)
    expected = common.replace(b"line 11", b"source edit")
    source_tree = objects.tree({b"overlap": expected, _LFS_PATH: None if delete else _LFS_POINTER}, base=base_tree)
    source = objects.commit(source_tree, base, message=b"clean transfer\n\n")
    replay = objects.start(objects.plan(dest, source))
    assert replay is not None
    pick = replay.pick(source, dest)
    assert pick is not None
    assert tree_entries(objects.work, pick.tree, paths={_LFS_PATH}) == tree_entries(
        objects.work, source_tree, paths={_LFS_PATH}
    )
    assert objects.blob(pick.tree, b"overlap") == expected.replace(b"line 0", b"upstream edit")
    assert verify_commit_metadata(objects.work, ((source, replay.commit(pick, pick.tree)),))


@pytest.mark.usefixtures("ort")
@pytest.mark.parametrize("unsafe", ["overlap", "rename", "directory", "blocking-file", "configured-driver"])
def test_lfs_transfer_rejects_nontrivial_path_or_driver(objects: _Repo, unsafe: str) -> None:
    assets = {b"old.docx": _LFS_POINTER} if unsafe == "rename" else {}
    base_tree = objects.tree({b".gitattributes": _LFS_POLICY, b"normal": b"base\n"} | assets)
    base = objects.commit(base_tree)
    ours = {b"normal": b"upstream\n"}
    theirs: dict[bytes, bytes | None] = {_LFS_PATH: _LFS_POINTER}
    if unsafe == "overlap":
        ours[_LFS_PATH] = _LFS_POINTER.replace(b"a" * 64, b"e" * 64)
    elif unsafe == "rename":
        theirs[b"old.docx"] = None
    elif unsafe == "directory":
        ours[_LFS_PATH + b"/nested"] = b"directory entry\n"
    elif unsafe == "blocking-file":
        ours[b"fixtures/files"] = b"formerly a file\n"
    dest = objects.commit(objects.tree(ours, base=base_tree), base)
    source = objects.commit(objects.tree(theirs, base=base_tree), base)
    if unsafe == "configured-driver":
        git(objects.work, "config", "merge.lfs.driver", "false")
        assert objects.start(objects.plan(dest, source)) is None
    else:
        replay = objects.start(objects.plan(dest, source))
        assert replay is not None
        assert replay.pick(source, dest) is None


@pytest.mark.usefixtures("ort")
@pytest.mark.parametrize("tampered", ["mode", "blob"])
def test_lfs_transfer_declines_inexact_result(objects: _Repo, monkeypatch: pytest.MonkeyPatch, tampered: str) -> None:
    base_tree = objects.tree({b".gitattributes": _LFS_POLICY})
    base = objects.commit(base_tree)
    dest_tree = objects.tree({b"target": b"upstream\n"}, base=base_tree)
    dest = objects.commit(dest_tree, base)
    source = objects.commit(objects.tree({_LFS_PATH: _LFS_POINTER}, base=base_tree), base)
    actual = _LFS_POINTER if tampered == "mode" else _LFS_POINTER.replace(b"a" * 64, b"b" * 64)
    wrong_tree = objects.tree({_LFS_PATH: ("100755" if tampered == "mode" else "100644", actual)}, base=dest_tree)
    replay = objects.start(objects.plan(dest, source))
    assert replay is not None
    pick = replay.pick(source, dest)
    assert pick is not None
    with pytest.raises(WorkspaceBlocked, match="changed an exact one-sided object transfer"):
        replay.commit(pick, wrong_tree)

    git_command = rebase_objects.native_git

    def wrong_result(work: Path, command: str, *args: str, **kwargs: object) -> CompletedProcess[bytes]:
        result = git_command(work, command, *args, **kwargs)
        if command == "merge-tree" and result.returncode == 0:
            result.stdout = wrong_tree.encode() + b"\0" + result.stdout.partition(b"\0")[2]
        return result

    monkeypatch.setattr(rebase_objects, "native_git", wrong_result)
    replay = objects.start(objects.plan(dest, source))
    assert replay is not None
    assert replay.pick(source, dest) is None


@pytest.mark.usefixtures("ort")
def test_merge_warning_declines_instead_of_failing(objects: _Repo, monkeypatch: pytest.MonkeyPatch) -> None:
    base_tree = objects.tree({b"target": b"base\n"})
    base = objects.commit(base_tree)
    dest = objects.commit(objects.tree({b"target": b"upstream\n"}, base=base_tree), base)
    source = objects.commit(objects.tree({b"other": b"incoming\n"}, base=base_tree), base)
    git_command = rebase_objects.native_git

    def warned(work: Path, command: str, *args: str, **kwargs: object) -> CompletedProcess[bytes]:
        result = git_command(work, command, *args, **kwargs)
        if command == "merge-tree":
            result.stderr = b"warning: ignoring broken ref refs/heads/stale\n"
        return result

    monkeypatch.setattr(rebase_objects, "native_git", warned)
    replay = objects.start(objects.plan(dest, source))
    assert replay is not None
    assert replay.pick(source, dest) is None


@pytest.mark.usefixtures("ort")
def test_structural_blob_limit_declines_large_conflicts(objects: _Repo) -> None:
    suffix = b"\n## Archived release\n\n" + (b"An old note.\n" * 21_000)
    base = objects.commit(objects.tree({_PATH: _BASE + suffix}))
    dest = objects.commit(objects.tree({_PATH: _CURRENT + suffix}), base)
    source = objects.commit(objects.tree({_PATH: _INCOMING + suffix}), base)
    replay = objects.start(objects.plan(dest, source))
    assert replay is not None
    assert replay.pick(source, dest) is None


@pytest.mark.usefixtures("ort")
@pytest.mark.parametrize(
    "unsupported",
    ["binary", "mode", "delete", "rename-delete", "directory", "symlink", "attribute", "control", "custom"],
)
def test_rejects_unproved_conflicts_or_driver_policy(objects: _Repo, unsupported: str) -> None:
    base_tree = objects.tree({_PATH: _BASE})
    base = objects.commit(base_tree)
    ours: dict[bytes, bytes | tuple[str, bytes] | None] = {_PATH: _CURRENT}
    theirs: dict[bytes, bytes | tuple[str, bytes] | None] = {_PATH: _INCOMING}
    if unsupported == "binary":
        ours[_PATH], theirs[_PATH] = b"binary\0current", b"binary\0incoming"
    elif unsupported == "mode":
        ours[_PATH] = ("100755", _CURRENT)
    elif unsupported == "delete":
        ours[_PATH] = None
    elif unsupported == "rename-delete":
        ours = {_PATH: None, b"NEWS.md": _BASE}
        theirs = {_PATH: None}
        # Retain a source edit so a real rename/delete merge is attempted.
        theirs[b"source-only"] = b"edit\n"
    elif unsupported == "directory":
        ours = {_PATH: None, _PATH + b"/file": b"directory entry\n"}
    elif unsupported == "symlink":
        ours[_PATH] = ("120000", b"elsewhere")
    elif unsupported == "attribute":
        ours[b".gitattributes"] = b"CHANGELOG.md merge=text\n"
    elif unsupported == "control":
        ours[b".gitattributes"] = b"# current\n"
        theirs[b".gitattributes"] = b"# incoming\n"
    elif unsupported == "custom":
        ours[b".gitattributes"] = b"CHANGELOG.md merge=ours\n"
    dest = objects.commit(objects.tree(ours, base=base_tree), base)
    source = objects.commit(objects.tree(theirs, base=base_tree), base)
    replay = objects.start(objects.plan(dest, source))
    assert replay is not None
    assert replay.pick(source, dest) is None
    assert not (objects.work / ".git" / "index").exists()


def test_rejects_roots_merges_reorder_existing_ancestry_or_unusual_metadata(objects: _Repo) -> None:
    tree = objects.tree({b"file": b"value\n"})
    base = objects.commit(tree, message=b"base\n")
    dest = objects.commit(tree, base, message=b"destination\n")
    source = objects.commit(tree, base)
    merge = objects.commit(tree, source, dest)
    successor = objects.commit(tree, source)
    unsupported = objects.commit(tree, base, extra=_SIGNATURES + b"mergetag dummy\n continuation\n")
    encoded = objects.commit(tree, base, extra=b"encoding ISO-8859-1\n")
    unusual_message = objects.commit(tree, base, message=b"\n\nleading blank lines\n")
    assert objects.start(objects.plan(dest, source)) is not None
    for plan in (
        objects.plan(dest, base),
        objects.plan(dest, source, merge),
        replace(objects.plan(dest, source), order=(source,)),
        objects.plan(successor, source, cut=base),
        objects.plan(dest, unsupported),
        objects.plan(dest, encoded),
        objects.plan(dest, unusual_message),
    ):
        assert objects.start(plan) is None
    git(objects.work, "config", "commit.gpgSign", "true")
    assert objects.start(objects.plan(dest, source)) is None


def test_reusing_an_unchanged_pick_keeps_its_signed_object(objects: _Repo) -> None:
    base = objects.commit(objects.tree({b"file": b"base\n"}))
    tree = objects.tree({b"file": b"source\n"})
    source = objects.commit(tree, base, extra=_SIGNATURES)
    replay = objects.start(objects.plan(base, source))
    assert replay is not None
    pick = replay.pick(source, base)
    assert pick is not None
    assert replay.commit(pick, pick.tree) == source
    incorrectly_resigned = objects.commit(tree, source, extra=_SIGNATURES)
    assert verify_commit_metadata(objects.work, ((source, source),))
    assert not verify_commit_metadata(objects.work, ((source, incorrectly_resigned),))


def test_missing_pinned_object_is_an_error_not_a_native_fallback(objects: _Repo) -> None:
    tree = objects.tree({b"file": b"value\n"})
    dest = objects.commit(tree)
    with pytest.raises(GitError, match="pinned commit .* unavailable"):
        objects.start(objects.plan(dest, "c" * 40))
