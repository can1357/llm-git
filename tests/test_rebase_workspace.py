from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from lgit import rebase_workspace as workspace
from lgit import rebase_workspace_git as workspace_git
from lgit.config import CommitConfig
from lgit.errors import GitError, LgitError
from lgit.rebase_types import Plan

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def _pointer(data: bytes) -> bytes:
    return (
        b"version https://git-lfs.github.com/spec/v1\n"
        + f"oid sha256:{hashlib.sha256(data).hexdigest()}\nsize {len(data)}\n".encode()
    )


def _head(root: Path) -> str:
    return _git(root, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("LGIT_REBASE_ISOLATION", "independent")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root, state = tmp_path / "source", tmp_path / "transaction"
    root.mkdir()
    state.mkdir()
    _git(root, "init", "-b", "main", "--quiet")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.test")
    return root.resolve(), state.resolve()


def _plan(root: Path, source: str, target: str, *sources: Path) -> Plan:
    assert _head(root) == source
    return Plan(source, source, target, (), (), (), True, False, "ff", tuple(map(str, sources)))


def _commit(root: Path, message: str) -> str:
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", message)
    return _head(root)


def _candidate(root: Path, state: Path, plan: Plan) -> Path:
    work = workspace.create_workspace(root, state, plan)
    assert workspace.workspace_path(state) == work
    _git(work, "checkout", "--quiet", "--detach", plan.target)
    return work


def _finish(work: Path, state: Path) -> None:
    assert workspace.overlay(work, state, "staged", resume=False)
    assert workspace.overlay(work, state, "unstaged", resume=False)


def _simple(repo: tuple[Path, Path], *, same_tree: bool = False) -> Plan:
    root, _ = repo
    (root / "file").write_text("base\n")
    old = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    if same_tree:
        _git(root, "commit", "-q", "--allow-empty", "-m", "new history")
        target = _head(root)
    else:
        (root / "file").write_text("target\n")
        target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    return _plan(root, old, target)


def test_initial_checkout_materializes_tip_then_restores_dirty_layers(repo: tuple[Path, Path]) -> None:
    root, state = repo
    (root / ".gitattributes").write_bytes(b"*.txt text eol=crlf\n")
    (root / "file").write_text("base\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "file").write_text("target\n")
    (root / "file").chmod(0o755)
    (root / "link").symlink_to("file")
    (root / "new.txt").write_bytes(b"one\n")
    target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    layer = root / "layer"
    layer.write_bytes(b"staged\n")
    _git(root, "add", "layer")
    layer.write_bytes(b"unstaged\n")
    (root / "untracked").write_bytes(b"local\n")
    before = (root / ".git/index").read_bytes()

    def initial(work: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> str:
        guard()
        assert {path.name for path in work.iterdir()} == {".git"}
        assert not (work / ".git/index").exists()
        assert _head(work) == source
        assert _git(work, "rev-parse", "refs/lgit/index").strip()
        policy(workspace._tree_id(work, target))
        return target

    work = workspace.create_workspace(root, state, _plan(root, source, target), initial_checkout=initial)
    assert _head(work) == target
    assert _git(work, "status", "--porcelain") == b""
    assert (work / "new.txt").read_bytes() == b"one\r\n"
    assert (work / "link").readlink() == Path("file")
    assert (work / "file").stat().st_mode & 0o100
    workspace.check_workspace_replay(work, state, current=True)
    _finish(work, state)
    assert _git(work, "show", ":layer") == b"staged\n"
    assert (work / "layer").read_bytes() == b"unstaged\n"
    assert (work / "untracked").read_bytes() == b"local\n"
    assert (root / ".git/index").read_bytes() == before
    assert _head(root) == source
    assert layer.read_bytes() == b"unstaged\n"
    assert workspace.source_unchanged(root, state)


def test_initial_checkout_decline_keeps_source_ready_for_native(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)

    def decline(work: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> None:
        policy(workspace._tree_id(work, plan.target))

    work = workspace.create_workspace(root, state, plan, initial_checkout=decline)
    assert _head(work) == plan.source
    assert _git(work, "show", ":file") == b"base\n"
    assert (work / "file").read_bytes() == b"base\n"
    _git(work, "checkout", "-q", "--detach", plan.target)
    workspace.check_workspace_replay(work, state, current=True)
    assert json.loads((state / "checked-conversions.json").read_bytes())["tree"] == workspace._tree_id(
        work, plan.target
    )


@pytest.mark.parametrize(
    "path,kind",
    [
        ("file", "file"),
        ("ignored", "directory"),
        ("ignored", "symlink"),
        (".git/config", "append"),
        (".git/HEAD", "symbolic"),
        (".git/index", "file"),
        (".git/sequencer", "directory"),
        (".git/objects/info/http-alternates", "file"),
    ],
)
def test_initial_checkout_retains_private_interference(repo: tuple[Path, Path], path: str, kind: str) -> None:
    root, state = repo
    plan = _simple(repo)
    (root / ".git/info/exclude").write_text("file\nignored\n")
    private: Path

    def tamper(work: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> str | None:
        nonlocal private
        policy(workspace._tree_id(work, plan.target))
        private = work / path
        if kind == "directory":
            private.mkdir()
        elif kind == "symlink":
            private.symlink_to("nowhere")
        elif kind == "append":
            with private.open("a") as config:
                config.write("[core]\n\teol = crlf\n")
        elif kind == "symbolic":
            _git(work, "symbolic-ref", "HEAD", "refs/lgit/source")
        else:
            private.write_bytes(b"not owned by replay\n")
        return None if path == "ignored" else plan.target

    with pytest.raises(LgitError, match="private checkout changed"):
        workspace.create_workspace(root, state, plan, initial_checkout=tamper)
    assert os.path.lexists(private)
    if path != "file":
        assert not (workspace.workspace_path(state) / "file").exists()
    if kind == "file":
        assert private.read_bytes() == b"not owned by replay\n"
    assert _head(root) == plan.source
    assert (root / "file").read_bytes() == b"base\n"


def test_initial_checkout_guard_refuses_changed_policy_before_using_git(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)

    def replay(work: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> None:
        tree = workspace._tree_id(work, plan.target)
        guard()
        (work / ".git/info/attributes").write_text("file filter=other\n")
        with pytest.raises(LgitError, match="private checkout changed"):
            guard()
        with pytest.raises(LgitError, match="private checkout changed"):
            policy(tree)

    with pytest.raises(LgitError, match="private checkout changed"):
        workspace.create_workspace(root, state, plan, initial_checkout=replay)
    work = workspace.workspace_path(state)
    assert (work / ".git/info/attributes").read_text() == "file filter=other\n"
    assert _head(work) == plan.source
    assert not (work / "file").exists()


def test_initial_checkout_checks_conversion_from_previous_candidate(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    _git(root, "switch", "-qc", "intermediate", plan.target)
    (root / ".gitattributes").write_text("future filter=custom\n")
    intermediate = _commit(root, "set a rule for a path not yet present")
    (root / ".gitattributes").unlink()
    (root / "future").write_text("data\n")
    possible_tip = _commit(root, "add that path while removing its rule")
    _git(root, "switch", "-q", "main")

    def replay(work: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> None:
        policy(workspace._tree_id(work, intermediate))
        with pytest.raises(workspace.WorkspaceBlocked, match="future"):
            policy(workspace._tree_id(work, possible_tip))
        # The rejected tree did not advance the policy cursor.
        policy(workspace._tree_id(work, intermediate))

    work = workspace.create_workspace(root, state, plan, initial_checkout=replay)
    assert _head(work) == plan.source
    assert not (work / ".gitattributes").exists() and not (work / "future").exists()


def test_initial_checkout_rejects_intermediate_case_collision(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    _git(root, "config", "core.ignorecase", "true")

    def replay(work: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> None:
        listing = _git(work, "ls-tree", "-z", plan.target)
        meta = listing.rstrip(b"\0").partition(b"\t")[0]
        tree = (
            subprocess.run(
                ["git", "mktree", "-z"], cwd=work, check=True, capture_output=True, input=listing + meta + b"\tFILE\0"
            )
            .stdout.strip()
            .decode()
        )
        with pytest.raises(workspace.WorkspaceBlocked, match="cannot preserve both"):
            policy(tree)

    work = workspace.create_workspace(root, state, plan, initial_checkout=replay)
    assert _head(work) == plan.source
    assert (work / "file").read_bytes() == b"base\n"


def test_initial_checkout_cannot_retry_interrupted_acquisition(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)

    def interrupted(work: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> None:
        policy(workspace._tree_id(work, plan.target))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        workspace.create_workspace(root, state, plan, initial_checkout=interrupted)
    work = workspace.workspace_path(state)
    assert _head(work) == plan.source
    assert {child.name for child in work.iterdir()} == {".git"}
    with pytest.raises(LgitError, match="abort that transaction"):
        workspace.create_workspace(root, state, plan, initial_checkout=interrupted)
    workspace.remove_workspace(root, state)
    assert not work.exists()
    assert (root / "file").read_bytes() == b"base\n"


def test_initial_checkout_never_replaces_changed_source_layers(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    (root / "file").write_bytes(b"staged\n")
    _git(root, "add", "file")

    def replay(work: Path, policy: Callable[[str], None], guard: Callable[[], None]) -> str:
        policy(workspace._tree_id(work, plan.target))
        (root / "file").write_bytes(b"concurrent unstaged\n")
        return plan.target

    with pytest.raises(LgitError, match="source workspace changed"):
        workspace.create_workspace(root, state, plan, initial_checkout=replay)
    assert _head(root) == plan.source
    assert _git(root, "show", ":file") == b"staged\n"
    assert (root / "file").read_bytes() == b"concurrent unstaged\n"


@pytest.mark.parametrize("algorithm", ["sha1", "sha256"])
def test_incremental_case_check_finds_equivalent_names_and_parent_collisions(tmp_path: Path, algorithm: str) -> None:
    _git(tmp_path, "init", "-q", f"--object-format={algorithm}")
    blob = _git(tmp_path, "hash-object", "-w", "/dev/null").strip()

    def tree(*entries: tuple[bytes, bytes, bytes]) -> bytes:
        data = b"".join(mode + b" " + oid + b"\t" + name + b"\0" for mode, oid, name in entries)
        return subprocess.run(
            ["git", "mktree", "-z"], cwd=tmp_path, check=True, capture_output=True, input=data
        ).stdout.strip()

    # Build the objects directly: a folding filesystem cannot host this pair.
    added = "café\n.txt".encode()
    leaves = tree((b"100644 blob", blob, added), (b"100644 blob", blob, "CAFE\u0301\n.txt".encode()))
    parent = tree((b"040000 tree", leaves, b"pkg"), (b"100644 blob", blob, b"other"))
    workspace._check_added_case_paths(tmp_path, parent.decode(), {b"other"})
    with pytest.raises(workspace.WorkspaceBlocked, match="cannot preserve both"):
        workspace._check_added_case_paths(tmp_path, parent.decode(), {b"pkg/" + added})
    clash = tree((b"040000 tree", leaves, b"pkg"), (b"100644 blob", blob, b"PKG"))
    with pytest.raises(workspace.WorkspaceBlocked, match="cannot preserve both 'PKG' and 'pkg'"):
        workspace._check_added_case_paths(tmp_path, clash.decode(), {b"pkg/" + added})


def test_two_three_way_layers_follow_upstream_rename_without_committing_dirt(repo: tuple[Path, Path]) -> None:
    root, state = repo
    base = [f"line {i}\n" for i in range(15)]
    (root / "old").write_text("".join(base))
    (root / "stage-delete").write_text("staged removal\n")
    (root / "work-delete").write_text("unstaged removal\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "old").rename(root / "new")
    upstream = base.copy()
    upstream[14] = "upstream last\n"
    (root / "new").write_text("".join(upstream))
    target = _commit(root, "rename and edit")
    _git(root, "switch", "-q", "main")

    edited = base.copy()
    edited[0] = "staged first\n"
    (root / "old").write_text("".join(edited))
    (root / "old").chmod(0o755)
    (root / "stage-delete").unlink()
    _git(root, "add", "-u")
    edited[7] = "unstaged middle\n"
    (root / "old").write_text("".join(edited))
    (root / "work-delete").unlink()
    (root / "local\nnotes").write_bytes(b"\0user notes")
    (root / "sym").symlink_to("never dereferenced")
    before = (root / ".git/index").read_bytes()
    assert workspace.preflight(root) == "2 staged, 2 unstaged, 2 untracked"
    assert (root / ".git/index").read_bytes() == before
    plan = _plan(root, source, target)
    work = _candidate(root, state, plan)
    _finish(work, state)

    staged = upstream.copy()
    staged[0] = "staged first\n"
    assert _git(work, "show", ":new").decode() == "".join(staged)
    assert _git(work, "show", "HEAD:new").decode() == "".join(upstream)
    assert _git(work, "ls-files", "--stage", "new").startswith(b"100755 ")
    staged[7] = "unstaged middle\n"
    assert (work / "new").read_text() == "".join(staged)
    assert _git(work, "diff", "--cached", "--name-only") == b"new\nstage-delete\n"
    assert _git(work, "diff", "--name-only") == b"new\nwork-delete\n"
    assert (work / "local\nnotes").read_bytes() == b"\0user notes"
    assert (work / "sym").readlink() == Path("never dereferenced")
    assert not (work / ".git/objects/info/alternates").exists()
    status, message = workspace.publish_workspace(root, work, state, plan, CommitConfig())
    assert status == "handoff" and target in message and str(work) in message
    assert _head(root) == source and (root / ".git/index").read_bytes() == before
    assert (root / "old").read_text() == "".join(edited)
    assert (root / "local\nnotes").read_bytes() == b"\0user notes"
    (work / "new").write_text("edited the handed-off checkout\n")
    assert workspace.publish_workspace(root, work, state, plan, CommitConfig())[0] == "stale"
    workspace.remove_workspace(root, state)
    workspace.remove_workspace(root, state)
    assert not work.exists() and _head(root) == source


def test_resolve_both_overlay_conflicts_without_flattening_the_index(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    (root / "file").write_text("original stage\n")
    _git(root, "add", "file")
    (root / "file").write_text("original work\n")
    (root / "notes").write_text("keep me\n")
    work = _candidate(root, state, plan)
    assert not workspace.overlay(work, state, "staged", resume=True)
    assert _git(work, "show", ":2:file") == b"target\n"
    assert _git(work, "show", ":3:file") == b"original stage\n"
    (work / "file").write_text("merged stage\n")
    _git(work, "add", "file")
    assert workspace.overlay(work, state, "staged", resume=True)

    assert not workspace.overlay(work, state, "unstaged", resume=True)
    assert _git(work, "show", ":1:file") == b"original stage\n"
    assert _git(work, "show", ":2:file") == b"merged stage\n"
    assert _git(work, "show", ":3:file") == b"original work\n"
    (work / "file").write_text("merged work\n")
    _git(work, "add", "file")
    assert workspace.overlay(work, state, "unstaged", resume=True)
    assert _git(work, "show", ":file") == b"merged stage\n"
    assert (work / "file").read_text() == "merged work\n"
    assert (work / "notes").read_text() == "keep me\n"
    assert _git(work, "show", "HEAD:file") == b"target\n"
    assert _git(root, "show", ":file") == b"original stage\n"
    assert (root / "file").read_text() == "original work\n"


def test_collision_preserves_exact_untracked_file_even_for_identical_add(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    _git(root, "switch", "-q", "target")
    (root / "collision").write_bytes(b"\0same bytes")
    (root / "directory").write_text("upstream took the directory name\n")
    target = _commit(root, "take two untracked locations")
    _git(root, "switch", "-q", "main")
    (root / "collision").write_bytes(b"\0same bytes")
    (root / "directory").mkdir()
    (root / "directory" / "keep").write_bytes(b"\0child data")
    plan = _plan(root, plan.source, target)
    work = _candidate(root, state, plan)
    assert workspace.overlay(work, state, "staged", resume=False)
    with pytest.raises(workspace.WorkspaceBlocked, match="untracked file collision"):
        workspace.overlay(work, state, "unstaged", resume=False)
    recovery = state / "untracked-recovery"
    assert (recovery / "collision").read_bytes() == b"\0same bytes"
    (recovery / "collision").rename(recovery / "renamed")
    (recovery / "directory").rename(recovery / "relocated")
    assert workspace.overlay(work, state, "unstaged", resume=True)
    assert _git(work, "show", ":collision") == b"\0same bytes"
    assert _git(work, "ls-files", "--others", "-z") == b"relocated/keep\0renamed\0"
    assert (work / "relocated" / "keep").read_bytes() == b"\0child data"
    assert (root / "directory" / "keep").read_bytes() == b"\0child data"


def test_interrupted_overlay_install_and_untracked_restore_resume(
    repo: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, state = repo
    plan = _simple(repo)
    (root / "staged").write_text("staged addition\n")
    _git(root, "add", "staged")
    (root / "staged").write_text("work edit\n")
    (root / "notes").write_text("untracked\n")
    work = _candidate(root, state, plan)
    materialize = workspace._materialize

    def stopped_materialize(*args, **kwargs):
        materialize(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(workspace, "_materialize", stopped_materialize)
        with pytest.raises(KeyboardInterrupt):
            workspace.overlay(work, state, "staged", resume=False)
    assert workspace.overlay(work, state, "staged", resume=True)
    checkout_extra = workspace._checkout_extra

    def stopped_extras(*args, **kwargs):
        checkout_extra(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(workspace, "_checkout_extra", stopped_extras)
        with pytest.raises(KeyboardInterrupt):
            workspace.overlay(work, state, "unstaged", resume=False)
    assert workspace.overlay(work, state, "unstaged", resume=True)
    assert _git(work, "show", ":staged") == b"staged addition\n"
    assert (work / "staged").read_text() == "work edit\n"
    assert (work / "notes").read_text() == "untracked\n"
    assert _head(work) == plan.target


def test_tree_identical_history_moves_only_checked_symbolic_branch(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo, same_tree=True)
    (root / "file").write_text("staged\n")
    _git(root, "add", "file")
    (root / "file").write_text("unstaged\n")
    (root / "extra").write_bytes(b"untracked\0")
    initial_index = (root / ".git/index").read_bytes()
    work = _candidate(root, state, plan)
    _finish(work, state)
    result, detail = workspace.publish_workspace(root, work, state, plan, CommitConfig())
    assert result == "published", detail
    assert _git(root, "symbolic-ref", "HEAD") == b"refs/heads/main\n"
    assert _head(root) == plan.target
    assert (root / ".git/index").read_bytes() == initial_index
    assert (root / "file").read_text() == "unstaged\n"
    assert (root / "extra").read_bytes() == b"untracked\0"
    workspace.remove_workspace(root, state)
    assert _head(root) == plan.target


def test_checked_history_activation_imports_private_commit(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo, same_tree=True)
    work = _candidate(root, state, plan)
    _git(work, "commit", "--amend", "--allow-empty", "-qm", "independent replay result")
    candidate = _head(work)
    with pytest.raises(subprocess.CalledProcessError):
        _git(root, "cat-file", "-e", candidate)
    _finish(work, state)
    status, reason = workspace.publish_workspace(root, work, state, plan, CommitConfig())
    assert status == "published", reason
    assert _head(root) == candidate
    assert _git(root, "show", f"{candidate}:file") == b"base\n"
    assert _git(root, "rev-parse", "target").decode().strip() == plan.target


def test_source_file_race_after_ref_prepare_leaves_branch_unchanged(
    repo: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, state = repo
    plan = _simple(repo, same_tree=True)
    work = _candidate(root, state, plan)
    _finish(work, state)
    capture = workspace._capture

    def raced_capture(directory: Path, **kwargs):
        if kwargs.get("ignore_locks"):
            switched = subprocess.run(
                ["git", "symbolic-ref", "HEAD", "refs/heads/other"], cwd=root, capture_output=True
            )
            assert switched.returncode != 0
            (root / "file").write_text("racing editor\n")
        return capture(directory, **kwargs)

    monkeypatch.setattr(workspace, "_capture", raced_capture)
    assert workspace.publish_workspace(root, work, state, plan, CommitConfig())[0] == "stale"
    assert _head(root) == plan.source
    assert (root / "file").read_text() == "racing editor\n"
    assert not (root / ".git/HEAD.lock").exists()


def test_switch_to_same_oid_after_preflight_cannot_publish_old_branch(
    repo: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, state = repo
    plan = _simple(repo, same_tree=True)
    _git(root, "branch", "other")
    work = _candidate(root, state, plan)
    _finish(work, state)
    publish = workspace._checked_publish

    def switch_first(*args, **kwargs):
        _git(root, "switch", "--quiet", "other")
        return publish(*args, **kwargs)

    monkeypatch.setattr(workspace, "_checked_publish", switch_first)
    assert workspace.publish_workspace(root, work, state, plan, CommitConfig())[0] == "stale"
    assert _git(root, "symbolic-ref", "HEAD") == b"refs/heads/other\n"
    assert _git(root, "rev-parse", "main").decode().strip() == plan.source


def test_publisher_false_receipt_requires_recovery_before_abort(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    work = _candidate(root, state, plan)
    _finish(work, state)
    backend = state / "publisher.py"
    backend.write_text(
        "import json, pathlib, sys\n"
        "op, request_path = sys.argv[1:]\n"
        "request = json.loads(pathlib.Path(request_path).read_text())\n"
        "assert pathlib.Path(request['prepared_index']).is_file()\n"
        "assert pathlib.Path(request['expected_snapshot']).is_file()\n"
        "assert request['must_preserve_ambient_paths']\n"
        "with pathlib.Path('operations').open('a') as log: log.write(op + '\\n')\n"
        "print(json.dumps({'status': 'published' if op == 'publish' else 'not_applied'}))\n"
    )
    config = CommitConfig(rebase_publisher=[sys.executable, str(backend)])
    with pytest.raises(workspace.WorkspaceBlocked, match="journal recovery"):
        workspace.publish_workspace(root, work, state, plan, config)
    assert workspace.workspace_path(state) == work and _head(root) == plan.source
    workspace.remove_workspace(root, state)
    assert (state / "operations").read_text() == "publish\nrecover\n"
    assert not work.exists() and _head(root) == plan.source


@pytest.mark.parametrize("publisher", [False, True])
def test_ignored_live_collision_blocks_publication(repo: tuple[Path, Path], publisher: bool) -> None:
    root, state = repo
    (root / ".gitignore").write_text("/local-cache\n")
    old = _commit(root, "ignore local cache")
    _git(root, "switch", "-qc", "target")
    (root / "local-cache").write_text("tracked upstream\n")
    _git(root, "add", "-f", "local-cache")
    target = _commit(root, "take previously ignored path")
    _git(root, "switch", "-q", "main")
    (root / "local-cache").write_text("kept private locally\n")
    plan = _plan(root, old, target)
    work = _candidate(root, state, plan)
    _finish(work, state)
    config = CommitConfig(rebase_publisher=[sys.executable, "-c", "raise SystemExit(42)"] if publisher else [])
    result, reason = workspace.publish_workspace(root, work, state, plan, config)
    assert result == "handoff" and "ignored live data" in reason
    assert _head(root) == old
    assert (root / "local-cache").read_text() == "kept private locally\n"


def test_clean_live_checkout_publishes_by_native_checkout(repo: tuple[Path, Path]) -> None:
    root, state = repo
    (root / ".gitignore").write_text("/build/\n")
    (root / "edited").write_text("base\n")
    (root / "removed").write_text("gone upstream\n")
    old = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "edited").write_text("target\n")
    (root / "removed").unlink()
    (root / "added").write_text("new\n")
    (root / "added").chmod(0o755)
    target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    (root / "scratch").write_text("untracked notes\n")
    (root / "build").mkdir()
    (root / "build" / "out").write_text("ignored output\n")
    plan = _plan(root, old, target)
    work = _candidate(root, state, plan)
    _finish(work, state)

    status, detail = workspace.publish_workspace(root, work, state, plan, CommitConfig())

    assert (status, detail) == ("published", f"checked out {target} on refs/heads/main")
    assert _git(root, "symbolic-ref", "HEAD") == b"refs/heads/main\n" and _head(root) == target
    assert _git(root, "status", "--porcelain") == b"?? scratch\n"
    assert (root / "edited").read_text() == "target\n" and not (root / "removed").exists()
    assert os.access(root / "added", os.X_OK)
    assert (root / "build" / "out").read_text() == "ignored output\n"


def test_dirty_live_checkout_is_handed_off_untouched(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    (root / "notes").write_text("staged elsewhere\n")
    _git(root, "add", "notes")
    work = _candidate(root, state, plan)
    _finish(work, state)

    status, detail = workspace.publish_workspace(root, work, state, plan, CommitConfig())

    assert status == "handoff" and "staged, unstaged" in detail
    assert _head(root) == plan.source and (root / "file").read_text() == "base\n"
    assert _git(root, "status", "--porcelain") == b"A  notes\n"


class _Crash(Exception):
    """Stands in for a process dying mid-publication."""


def _interrupt_after_checkout(repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, plan: Plan, work: Path) -> None:
    """Let Git install the candidate's index and files, then die before the branch moves."""
    root, state = repo
    checkout = workspace._checkout_trees

    def interrupted(live: Path, before: str, after: str) -> str | None:
        assert checkout(live, before, after) is None
        raise _Crash

    monkeypatch.setattr(workspace, "_checkout_trees", interrupted)
    with pytest.raises(_Crash):
        workspace.publish_workspace(root, work, state, plan, CommitConfig())
    monkeypatch.setattr(workspace, "_checkout_trees", checkout)
    assert _head(root) == plan.source and (root / "file").read_text() == "target\n"


def test_interrupted_checkout_finishes_on_continue_and_keeps_later_edits(
    repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, state = repo
    plan = _simple(repo)
    work = _candidate(root, state, plan)
    _finish(work, state)
    _interrupt_after_checkout(repo, monkeypatch, plan, work)
    lock = root / ".git" / "refs" / "heads" / "main.lock"
    lock.write_text("")
    with pytest.raises(workspace.WorkspaceBlocked, match="retry lgit rebase --continue"):
        workspace.publish_workspace(root, work, state, plan, CommitConfig())
    lock.unlink()
    (root / "file").write_text("edited after the interruption\n")

    status, detail = workspace.publish_workspace(root, work, state, plan, CommitConfig())

    assert status == "published" and "interrupted checkout" in detail
    assert _head(root) == plan.target and _git(root, "status", "--porcelain") == b" M file\n"


def test_abort_restores_the_files_of_an_interrupted_checkout(
    repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, state = repo
    plan = _simple(repo)
    work = _candidate(root, state, plan)
    _finish(work, state)
    _interrupt_after_checkout(repo, monkeypatch, plan, work)

    assert workspace.remove_workspace(root, state) is False

    assert _head(root) == plan.source and (root / "file").read_text() == "base\n"
    assert _git(root, "status", "--porcelain") == b"" and not work.exists()


def test_abort_before_the_candidate_reached_the_live_repository(
    repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, state = repo
    plan = _simple(repo)
    work = _candidate(root, state, plan)
    (work / "file").write_text("private only\n")
    _git(work, "commit", "-qam", "exists only in the private checkout")
    _finish(work, state)

    def crash(*args: object, **kwargs: object) -> tuple[str, str]:
        raise _Crash

    monkeypatch.setattr(workspace, "_checked_publish", crash)
    with pytest.raises(_Crash):
        workspace.publish_workspace(root, work, state, plan, CommitConfig())
    assert json.loads((state / "publication.json").read_text())["state"] == "pending"

    assert workspace.remove_workspace(root, state) is False
    assert _head(root) == plan.source and (root / "file").read_text() == "base\n"


def test_attribute_change_that_filters_unchanged_paths_is_handed_off(
    repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, state = repo
    (root / "asset.bin").write_bytes(_pointer(b"payload"))
    (root / "file").write_text("base\n")
    old = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / ".gitattributes").write_text("*.bin filter=lfs diff=lfs merge=lfs -text\n")
    (root / "file").write_text("target\n")
    target = _commit(root, "track binaries with LFS")
    _git(root, "switch", "-q", "main")
    tripwire = state / "filter-was-executed"
    command = f'"{sys.executable}" -c \'from pathlib import Path; Path("{tripwire}").touch(); raise SystemExit(9)\''
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(state / "gitconfig"))
    for operation in ("clean", "smudge", "process"):
        _git(root, "config", "--global", f"filter.lfs.{operation}", command)
    plan = _plan(root, old, target)
    work = _candidate(root, state, plan)
    _finish(work, state)

    status, detail = workspace.publish_workspace(root, work, state, plan, CommitConfig())

    assert status == "handoff" and "'asset.bin' needs a filter" in detail
    assert _head(root) == old and (root / "file").read_text() == "base\n"
    assert not tripwire.exists()


def test_case_only_rename_publishes_on_a_case_folding_checkout(repo: tuple[Path, Path]) -> None:
    root, state = repo
    (root / "CaseProbe").touch()
    folding = (root / "caseprobe").exists()
    (root / "CaseProbe").unlink()
    if not folding:
        pytest.skip("case-sensitive filesystem")
    (root / "Foo.txt").write_text("same\n")
    old = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    _git(root, "mv", "Foo.txt", "foo.txt")
    target = _commit(root, "lowercase the name")
    _git(root, "switch", "-q", "main")
    plan = _plan(root, old, target)
    work = _candidate(root, state, plan)
    _finish(work, state)

    status, detail = workspace.publish_workspace(root, work, state, plan, CommitConfig())

    assert status == "published", detail
    assert "foo.txt" in os.listdir(root) and _git(root, "status", "--porcelain") == b""


def test_empty_attribute_values_are_read(repo: tuple[Path, Path]) -> None:
    root, _ = repo
    (root / ".gitattributes").write_text("a.txt filter=\n")
    assert workspace_git.read_attrs(root, [b"a.txt"])[b"a.txt"].filter == b""


def test_empty_global_ignore_and_attribute_settings_disable_those_files(repo: tuple[Path, Path]) -> None:
    root, _ = repo
    (root / "file").write_text("base\n")
    _commit(root, "base")
    _git(root, "config", "core.excludesFile", "")
    _git(root, "config", "core.attributesFile", "")
    assert workspace.preflight(root) == "0 staged, 0 unstaged, 0 untracked"


def test_preflight_refuses_redirected_and_locked_source(
    repo: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _ = repo
    _simple(repo)
    with monkeypatch.context() as patch:
        patch.setenv("GIT_INDEX_FILE", str(root / "alternate-index"))
        with pytest.raises(LgitError, match="inherited Git repository/config overrides"):
            workspace.preflight(root)
    locked = root / ".git/index.lock"
    locked.write_bytes(b"another operation owns this")
    with pytest.raises(LgitError, match="active Git operation or lock"):
        workspace.preflight(root)
    assert locked.read_bytes() == b"another operation owns this"


def test_same_volume_reuses_packed_history_with_independent_namespace(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    _git(root, "repack", "-ad")
    packs = sorted((root / ".git/objects/pack").glob("*.pack"))
    assert packs
    work = _candidate(root, state, plan)
    work_packs = {path.name: path for path in (work / ".git/objects/pack").glob("*.pack")}
    assert all(pack.name in work_packs and os.path.samefile(pack, work_packs[pack.name]) for pack in packs)
    for pack in packs:
        pack.unlink()
        pack.with_suffix(".idx").unlink()
    assert _git(work, "show", f"{plan.source}:file") == b"base\n"
    assert _git(work, "show", f"{plan.target}:file") == b"target\n"
    assert not (work / ".git/objects/info/alternates").exists()


def test_capture_skips_stat_clean_bytes_but_detects_same_size_restored_mtime(
    repo: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, state = repo
    plan = _simple(repo)
    _git(root, "update-index", "--refresh")
    capture = workspace.capture_paths

    def track_reads(directory, paths, *args, **kwargs):
        if directory == root:
            inspected.update(paths)
        return capture(directory, paths, *args, **kwargs)

    inspected: set[bytes] = set()
    monkeypatch.setattr(workspace, "capture_paths", track_reads)
    _candidate(root, state, plan)
    assert b"file" not in inspected
    file = root / "file"
    metadata = file.stat()
    file.write_text("edit\n")
    os.utime(file, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    assert not workspace.source_unchanged(root, state)
    assert b"file" in inspected


def test_ignored_nested_attributes_with_restored_mtime_invalidate_handoff(repo: tuple[Path, Path]) -> None:
    root, state = repo
    (root / "nested").mkdir()
    (root / "nested/data.txt").write_bytes(b"nested\n")
    _commit(root, "add nested path")
    plan = _simple(repo)
    (root / ".git/info/exclude").write_bytes(b"nested/.gitattributes\n")
    attributes = root / "nested/.gitattributes"
    attributes.write_bytes(b"data.txt -text\n")
    work = _candidate(root, state, plan)
    _finish(work, state)
    assert workspace.source_unchanged(root, state)
    _edit_without_mtime(attributes, b"data.txt  text\n")
    assert workspace.publish_workspace(root, work, state, plan, CommitConfig())[0] == "stale"
    assert _head(root) == plan.source


def test_prepared_handoff_rejects_private_edit_with_restored_mtime(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    work = _candidate(root, state, plan)
    _finish(work, state)
    _edit_without_mtime(work / "file", b"edited\n")
    status, reason = workspace.publish_workspace(root, work, state, plan, CommitConfig())
    assert status == "stale" and "private prepared candidate" in reason
    assert _head(root) == plan.source
    assert (work / "file").read_bytes() == b"edited\n"


def test_delta_index_preserves_staged_file_directory_swap_and_unstaged_bytes(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo, same_tree=True)
    (root / "file").unlink()
    (root / "file").mkdir()
    nested = root / "file/nested"
    nested.write_bytes(b"staged\n")
    _git(root, "add", "--all")
    nested.write_bytes(b"unstaged\n")
    work = _candidate(root, state, plan)
    _finish(work, state)
    assert _git(work, "show", ":file/nested") == b"staged\n"
    assert (work / "file/nested").read_bytes() == b"unstaged\n"
    assert workspace.publish_workspace(root, work, state, plan, CommitConfig())[0] == "published"
    assert _git(root, "show", ":file/nested") == b"staged\n"
    assert nested.read_bytes() == b"unstaged\n"


def _synthetic_index_stat(root: Path, *paths: bytes) -> None:
    """Make index stats equivalent to a revision checkout, without a mount."""
    index = root / ".git/index"
    raw = bytearray(index.read_bytes())
    signature, version, count = struct.unpack_from(">4sII", raw)
    assert signature == b"DIRC" and version == 2
    offset = 12
    for _ in range(count):
        end = raw.index(0, offset + 62)
        if raw[offset + 62 : end] in paths:
            struct.pack_into(">II", raw, offset, 0, 0)  # ctime
            struct.pack_into(">II", raw, offset + 16, 0, 0)  # device/inode
        offset += (end + 1 - offset + 7) & ~7
    raw[-20:] = hashlib.sha1(raw[:-20]).digest()
    index.write_bytes(raw)


def _mounted_provider(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    changes: list[dict[str, str]],
    *,
    registered: bool = True,
) -> None:
    _git(root, "config", "ovnfs.checkout", root.name)
    _git(root, "config", "core.checkStat", "minimal")
    _git(root, "config", "core.trustctime", "false")
    monkeypatch.setattr(workspace, "_provider_mount", lambda candidate: candidate == root)
    monkeypatch.setattr(workspace, "_provider_argv", lambda: ["/trusted/bin/ovnfs"])

    def provider(directory, argv, json_flag, command, name):
        assert directory == root and argv == ["/trusted/bin/ovnfs"]
        assert json_flag == "--json" and name == root.name
        if command == "ls":
            data = {
                "checkouts": [
                    {
                        "name": name,
                        "source": str(root.parent / "base"),
                        "path": str(root if registered else root.parent / "different-checkout"),
                        "base": "b_test",
                        "git": True,
                    }
                ]
            }
        else:
            assert command == "diff"
            data = {"from": "base", "changes": changes}
        return subprocess.CompletedProcess(argv, 0, json.dumps(data).encode(), b"")

    monkeypatch.setattr(workspace, "_provider", provider)


def _edit_without_mtime(path: Path, data: bytes) -> None:
    stamp = path.stat()
    assert stamp.st_size == len(data)
    path.write_bytes(data)
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def test_managed_capture_uses_provider_delta_but_keeps_real_stat_checks(
    repo: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, state = repo
    for path in ("clean", "managed/file", "inherited", "staged"):
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_bytes(b"base\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "upstream").write_bytes(b"target content\n")
    target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    (root / "staged").write_bytes(b"staged bytes\n")
    _git(root, "add", "staged")
    _git(root, "update-index", "--index-version", "2", "--refresh")
    _synthetic_index_stat(root, b"clean", b"managed/file")
    _edit_without_mtime(root / "managed/file", b"edit\n")
    _edit_without_mtime(root / "inherited", b"dirt\n")
    _mounted_provider(root, monkeypatch, [{"path": "managed", "status": "M"}])
    inspected: set[bytes] = set()
    capture = workspace.capture_paths

    def track_reads(directory, paths, *args, **kwargs):
        if directory == root:
            inspected.update(paths)
        return capture(directory, paths, *args, **kwargs)

    monkeypatch.setattr(workspace, "capture_paths", track_reads)
    assert workspace.preflight(root) == "1 staged, 2 unstaged, 0 untracked"
    work = _candidate(root, state, _plan(root, source, target))
    _finish(work, state)
    assert _git(work, "show", ":staged") == b"staged bytes\n"
    assert _git(work, "show", "HEAD:staged") == b"base\n"
    assert (work / "managed/file").read_bytes() == b"edit\n"
    assert (work / "inherited").read_bytes() == b"dirt\n"
    assert (work / "upstream").read_bytes() == b"target content\n"
    assert inspected == {b"managed/file", b"inherited"}
    # Same provider change set and same stat mtime, but different bytes.
    _edit_without_mtime(root / "managed/file", b"race\n")
    assert not workspace.source_unchanged(root, state)


def test_unregistered_mount_claim_does_not_enable_minimal_git_stat(
    repo: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _ = repo
    (root / "file").write_bytes(b"base\n")
    _commit(root, "base")
    _git(root, "update-index", "--index-version", "2", "--refresh")
    _synthetic_index_stat(root, b"file")
    _edit_without_mtime(root / "file", b"edit\n")
    _mounted_provider(root, monkeypatch, [], registered=False)
    paths: set[bytes] = set()
    assert workspace.preflight(root, dirty_paths=paths) == "0 staged, 1 unstaged, 0 untracked"
    assert paths == {b"file"}


def test_raw_capture_reacquires_once_after_same_inode_materialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "file"
    data = b"materialized body\n"
    path.write_bytes(data)
    inode = path.stat().st_ino
    fstat = os.fstat
    calls = 0

    def materialize(fd):
        nonlocal calls
        info = fstat(fd)
        if info.st_ino != inode:
            return info
        calls += 1
        if calls == 2:
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 10**9))
            info = fstat(fd)
        return info

    monkeypatch.setattr(workspace_git.os, "fstat", materialize)
    bytes_read: dict[bytes, bytes] = {}
    captured = workspace_git.capture_paths(
        tmp_path,
        {b"file": ("", "")},
        "sha1",
        content=bytes_read,
        materializes=True,
    )
    assert calls == 4
    assert bytes_read == {b"file": data}
    assert captured[b"file"][1] == workspace_git.store_bytes(data, "sha1", None)


def test_raced_second_read_cannot_publish_wrong_object(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "file"
    path.write_bytes(b"first\n")
    objects = tmp_path / "objects"
    objects.mkdir()
    oid = workspace_git.store_bytes(b"first\n", "sha1", None)
    store = workspace_git._store_blob

    def race(*args, **kwargs):
        _edit_without_mtime(path, b"raced\n")
        return store(*args, **kwargs)

    monkeypatch.setattr(workspace_git, "_store_blob", race)
    with pytest.raises(LgitError, match="changed during capture"):
        workspace_git.capture_paths(tmp_path, {b"file": ("", "")}, "sha1", objects)
    assert not (objects / oid[:2] / oid[2:]).exists()
    assert path.read_bytes() == b"raced\n"


def test_input_eol_keeps_independent_logical_edits_and_raw_line_endings(repo: tuple[Path, Path]) -> None:
    root, state = repo
    _git(root, "config", "core.autocrlf", "input")
    (root / ".gitattributes").write_bytes(b"* text=auto eol=lf\n")
    (root / "text.txt").write_bytes(b"base\nsecond\n")
    (root / "newline.txt").write_bytes(b"same\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "upstream.txt").write_bytes(b"target added\n")
    target = _commit(root, "upstream")
    _git(root, "switch", "-q", "main")
    (root / "text.txt").write_bytes(b"staged\r\nsecond\r\n")
    _git(root, "add", "text.txt")
    (root / "text.txt").write_bytes(b"staged\r\nunstaged\n")
    (root / "newline.txt").write_bytes(b"same\r\n")
    (root / "untracked.txt").write_bytes(b"must stay\r\nliteral\n")
    _git(root, "status", "--porcelain")
    paths: set[bytes] = set()
    assert workspace.preflight(root, dirty_paths=paths) == "1 staged, 2 unstaged, 1 untracked"
    assert paths == {b"text.txt", b"newline.txt", b"untracked.txt"}
    work = _candidate(root, state, _plan(root, source, target))
    _finish(work, state)
    assert _git(work, "show", ":text.txt") == b"staged\nsecond\n"
    assert (work / "text.txt").read_bytes() == b"staged\r\nunstaged\n"
    assert (work / "newline.txt").read_bytes() == b"same\r\n"
    assert (work / "untracked.txt").read_bytes() == b"must stay\r\nliteral\n"
    assert (work / "upstream.txt").read_bytes() == b"target added\n"
    assert (root / "text.txt").read_bytes() == b"staged\r\nunstaged\n"
    assert not (root / "upstream.txt").exists()


@pytest.mark.parametrize("config", [("true", "native"), ("false", "crlf")])
def test_native_crlf_and_lf_exception_round_trip(repo: tuple[Path, Path], config: tuple[str, str]) -> None:
    root, state = repo
    _git(root, "config", "core.autocrlf", config[0])
    _git(root, "config", "core.eol", config[1])
    (root / ".gitattributes").write_bytes(b"* text=auto\nlf.txt eol=lf\n")
    (root / "normalized.txt").write_bytes(b"base\r\n")
    (root / "lf.txt").write_bytes(b"lf\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "target.txt").write_bytes(b"new\r\n")
    target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    (root / ".gitattributes").write_bytes(b"* text=auto\r\nlf.txt eol=lf\r\n")
    (root / "normalized.txt").write_bytes(b"index\r\n")
    _git(root, "add", "normalized.txt")
    (root / "normalized.txt").write_bytes(b"working\r\n")
    (root / "lf.txt").write_bytes(b"keep LF\n")
    assert workspace.preflight(root) == "1 staged, 2 unstaged, 0 untracked"
    work = _candidate(root, state, _plan(root, source, target))
    _finish(work, state)
    assert _git(work, "show", ":normalized.txt") == b"index\n"
    assert (work / "normalized.txt").read_bytes() == b"working\r\n"
    assert (work / "target.txt").read_bytes() == b"new\r\n"
    assert (work / "lf.txt").read_bytes() == b"keep LF\n"


def test_raw_line_endings_block_overlapping_attribute_change_without_loss(repo: tuple[Path, Path]) -> None:
    root, state = repo
    (root / ".gitattributes").write_bytes(b"* text=auto eol=lf\n")
    (root / "text.txt").write_bytes(b"same\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / ".gitattributes").write_bytes(b"* text=auto eol=lf\ntext.txt eol=crlf\n")
    target = _commit(root, "change checkout representation")
    _git(root, "switch", "-q", "main")
    (root / "text.txt").write_bytes(b"same\r\n")
    work = _candidate(root, state, _plan(root, source, target))
    assert workspace.overlay(work, state, "staged", resume=False)
    with pytest.raises(workspace.WorkspaceBlocked, match="text.txt"):
        workspace.overlay(work, state, "unstaged", resume=False)
    assert _head(root) == source
    assert (root / "text.txt").read_bytes() == b"same\r\n"


def test_private_attribute_policy_cannot_change_after_acquisition(repo: tuple[Path, Path]) -> None:
    root, state = repo
    plan = _simple(repo)
    work = _candidate(root, state, plan)
    (work / ".git" / "info" / "attributes").write_bytes(b"file eol=crlf\n")
    with pytest.raises(workspace.WorkspaceBlocked, match="attributes changed"):
        workspace.check_workspace_replay(work, state)
    assert _head(root) == plan.source
    assert (root / "file").read_bytes() == b"base\n"


@pytest.mark.parametrize("smudged", [False, True])
def test_unrelated_lfs_asset_does_not_execute_drivers_or_overwrite_live_bytes(
    repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, smudged: bool
) -> None:
    root, state = repo
    image = b"\0unchanged LFS payload" * 200
    pointer = _pointer(image)
    (root / ".gitattributes").write_bytes(b"* text=auto eol=lf\n*.bin filter=lfs diff=lfs merge=lfs -text\n")
    (root / "asset.bin").write_bytes(pointer)
    (root / "file").write_bytes(b"base\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "file").write_bytes(b"target\n")
    target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    global_config = state / "gitconfig"
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    tripwire = state / "filter-was-executed"
    command = f'"{sys.executable}" -c \'from pathlib import Path; Path("{tripwire}").touch(); raise SystemExit(9)\''
    for operation in ("clean", "smudge", "process"):
        _git(root, "config", "--global", f"filter.lfs.{operation}", command)
    _git(root, "config", "--global", "filter.lfs.required", "true")
    _git(root, "config", "--global", "merge.lfs.driver", command)
    _git(root, "config", "--global", "diff.lfs.textconv", command)
    if smudged:
        (root / "asset.bin").write_bytes(image)
    plan = _plan(root, source, target)
    assert workspace.preflight(root) == "0 staged, 0 unstaged, 0 untracked"
    work = _candidate(root, state, plan)
    _finish(work, state)
    status, detail = workspace.publish_workspace(root, work, state, plan, CommitConfig())
    assert status == "handoff"
    assert ("retain their original bytes" in detail) == smudged
    assert (work / "asset.bin").read_bytes() == pointer
    assert (root / "asset.bin").read_bytes() == (image if smudged else pointer)
    assert not tripwire.exists()


def test_unchanged_ident_and_encoding_are_safe_when_stat_is_stale(repo: tuple[Path, Path]) -> None:
    root, state = repo
    encoded = "encoded café\n".encode("utf-16-le")
    (root / ".gitattributes").write_bytes(b"encoded -text working-tree-encoding=UTF-16LE\nident ident\n")
    (root / "encoded").write_bytes(encoded)
    (root / "ident").write_bytes(b"$Id$\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "independent").write_bytes(b"target content\n")
    target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    (root / "encoded").unlink()
    (root / "ident").unlink()
    _git(root, "checkout-index", "--force", "encoded", "ident")
    identity = (root / "ident").read_bytes()
    assert identity != b"$Id$\n"
    (root / "encoded").write_bytes(encoded)
    plan = _plan(root, source, target)
    assert workspace.preflight(root) == "0 staged, 0 unstaged, 0 untracked"
    work = _candidate(root, state, plan)
    _finish(work, state)
    assert (work / "encoded").read_bytes() == encoded
    assert (work / "ident").read_bytes() == identity
    assert (root / "encoded").read_bytes() == encoded
    assert (root / "ident").read_bytes() == identity


@pytest.mark.parametrize("adding", [True, False])
def test_canonical_lfs_pointer_add_or_delete(
    repo: tuple[Path, Path],
    adding: bool,
) -> None:
    root, state = repo
    filename = "report.docx"
    pointer = _pointer(b"content never hydrated in the private checkout")
    (root / ".gitattributes").write_bytes(b"*.docx filter=lfs diff=lfs merge=lfs -text\n")
    if not adding:
        (root / filename).write_bytes(pointer)
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    if adding:
        (root / filename).write_bytes(pointer)
    else:
        (root / filename).unlink()
    target = _commit(root, "change pointer path")
    _git(root, "switch", "-q", "main")
    plan = _plan(root, source, target)
    work = _candidate(root, state, plan)
    workspace.check_workspace_replay(work, state, current=True)
    _finish(work, state)
    if adding:
        assert (work / filename).read_bytes() == pointer
        assert not (root / filename).exists()
    else:
        assert not (work / filename).exists()
        assert (root / filename).read_bytes() == pointer


def test_replayed_lfs_cross_directory_rename_pins_source_hydration(repo: tuple[Path, Path]) -> None:
    root, state = repo
    old, new = "math/fonts/example.otf", "tex/fonts/example.otf"
    image = b"OTF\0payload" * 512
    pointer = _pointer(image)
    (root / ".gitattributes").write_bytes(b"*.otf filter=lfs diff=lfs merge=lfs -text\n")
    (root / old).parent.mkdir(parents=True)
    (root / old).write_bytes(pointer)
    source = _commit(root, "base pointer")
    _git(root, "switch", "-qc", "target")
    (root / "independent").write_text("upstream\n")
    target = _commit(root, "independent target")
    _git(root, "switch", "-q", "main")
    (root / old).write_bytes(image)
    plan = _plan(root, source, target)
    work = _candidate(root, state, plan)
    (work / new).parent.mkdir(parents=True)
    _git(work, "mv", old, new)
    _git(work, "commit", "-qm", "replayed pointer move")
    workspace.check_workspace_replay(work, state, current=True)
    _finish(work, state)
    assert (work / new).read_bytes() == pointer
    assert not (work / old).exists()
    assert (root / old).read_bytes() == image
    assert not (root / new).exists()
    assert workspace.source_unchanged(root, state)
    _edit_without_mtime(root / old, b"modified" + image[8:])
    assert not workspace.source_unchanged(root, state)
    with pytest.raises(workspace.WorkspaceBlocked, match="example.otf"):
        workspace.preflight(root)


def test_filtered_target_overlap_blocks_before_overwriting_anything(repo: tuple[Path, Path]) -> None:
    root, state = repo
    (root / ".gitattributes").write_bytes(b"filtered filter=custom\n")
    (root / "filtered").write_bytes(b"base\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "filtered").write_bytes(b"new\n")
    target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    with pytest.raises(workspace.WorkspaceBlocked, match="filtered"):
        workspace.create_workspace(root, state, _plan(root, source, target))
    assert _head(root) == source
    assert (root / "filtered").read_bytes() == b"base\n"


def test_auto_lf_capture_reads_only_the_edit_in_a_clean_tree(
    repo: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, state = repo
    _git(root, "config", "core.autocrlf", "input")
    (root / ".gitattributes").write_bytes(b"* text=auto eol=lf\n")
    for number in range(96):
        (root / f"clean-{number}").write_bytes(f"immutable {number}\n".encode())
    (root / "local").write_bytes(b"base\n")
    (root / "upstream").write_bytes(b"base\n")
    source = _commit(root, "base")
    _git(root, "switch", "-qc", "target")
    (root / "upstream").write_bytes(b"target\n")
    target = _commit(root, "target")
    _git(root, "switch", "-q", "main")
    _git(root, "update-index", "--refresh")
    (root / "local").write_bytes(b"local edit\n")
    original = workspace.capture_paths
    inspected: set[bytes] = set()

    def capture(directory, paths, *args, **kwargs):
        if directory == root:
            inspected.update(paths)
        return original(directory, paths, *args, **kwargs)

    monkeypatch.setattr(workspace, "capture_paths", capture)
    work = _candidate(root, state, _plan(root, source, target))
    _finish(work, state)
    assert (work / "local").read_bytes() == b"local edit\n"
    assert (work / "upstream").read_bytes() == b"target\n"
    assert inspected == {b"local"}


def test_external_commit_remains_available_without_source_object_store(
    repo: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    root, state = repo
    (root / "source").write_text("source\n")
    source = _commit(root, "source")
    external = tmp_path / "external"
    external.mkdir()
    _git(external, "init", "-b", "main", "--quiet")
    _git(external, "config", "user.name", "Test")
    _git(external, "config", "user.email", "test@example.test")
    (external / "remote").write_text("external-only data\n")
    target = _commit(external, "remote only")
    plan = _plan(root, source, target, external.resolve())
    work = _candidate(root, state, plan)
    (external / ".git").rename(external / ".hidden")
    _finish(work, state)
    assert _git(work, "show", f"{target}:remote") == b"external-only data\n"
    assert _head(root) == source


def test_object_sizes_refuses_missing_mistyped_or_expression_objects(repo: tuple[Path, Path]) -> None:
    root, _ = repo
    (root / "a.txt").write_bytes(b"abc")
    commit = _commit(root, "one")
    blob = _git(root, "rev-parse", "HEAD:a.txt").decode().strip()
    assert workspace_git.object_sizes(root, "blob", [blob, blob]) == {blob: 3}
    assert workspace_git.object_sizes(root, "commit", [commit]).keys() == {commit}
    for oid in ("0" * len(blob), commit, "HEAD:a.txt"):
        with pytest.raises(GitError, match="unavailable"):
            workspace_git.object_sizes(root, "blob", [blob, oid])
    with pytest.raises(GitError, match="unavailable"):
        workspace_git.object_sizes(root, "commit", [blob])
