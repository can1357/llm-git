from __future__ import annotations

import os
from pathlib import Path

import pytest
from lgit.errors import LgitError
from lgit.rebase_plan import (
    NativeController,
    NativeReceipt,
    native_action,
    native_candidates,
    plan_rebase,
)

from conftest import git_run

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")


def git(repo: Path, *args: str) -> str:
    return git_run(repo, *args).stdout.strip()


def commit(repo: Path, path: str, text: str, *, message: str | None = None) -> str:
    (repo / path).write_text(text)
    git(repo, "add", "--", path)
    git(repo, "commit", "-m", message or path)
    return git(repo, "rev-parse", "HEAD")


def plan(
    repo: Path,
    where: str,
    *,
    onto: str | None = None,
    reorder: Path | None = None,
    no_merges: bool = False,
    dry_run: bool = False,
):
    return plan_rebase(repo, where, onto=onto, reorder=reorder, no_merges=no_merges, dry_run=dry_run)


def isolation(repo: Path, tmp_path: Path) -> tuple[Path, Path]:
    work = tmp_path / "private $(false); recess"
    state = tmp_path / "state with spaces"
    state.mkdir()
    git(repo, "worktree", "add", "--detach", str(work), "HEAD")
    return work, state


def drive(work, state, planned):
    event = NativeController(work, state, planned).advance(start=True)
    names = []
    while event.kind == "checkpoint":
        assert event.original is not None
        action = native_action(work, state, planned, event.original)
        assert action.expected_parents == action.current_parents
        names.append(action.original)
        assert NativeController(work, state, planned).inspect() == event
        event = NativeController(work, state, planned).advance(start=False)
    assert event.kind == "done", event
    assert NativeController(work, state, planned).inspect() == event
    return names


def test_onto_uses_cut_and_keeps_destination_pinned(repo, tmp_path):
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "base", base)
    a = commit(repo, "a", "not selected\n")
    git(repo, "branch", "cut", a)
    b = commit(repo, "b", "selected\n")
    git(repo, "switch", "-c", "destination", base)
    destination = commit(repo, "dest", "upstream\n")
    git(repo, "switch", "-")
    planned = plan(repo, "refs/heads/cut", onto="destination")
    assert (planned.source, planned.cut, planned.target, planned.commits) == (b, a, destination, (b,))
    git(repo, "branch", "-f", "destination", a)
    work, state = isolation(repo, tmp_path)
    assert drive(work, state, planned) == [b]
    assert git(work, "rev-parse", "HEAD^") == destination
    assert git(work, "ls-tree", "--name-only", "HEAD").splitlines() == ["app.py", "b", "dest"]
    assert git(repo, "rev-parse", "HEAD") == b


def test_noop_and_fast_forward_with_external_checkout(repo, tmp_path):
    source = git(repo, "rev-parse", "HEAD")
    other = tmp_path / "other:checkout"
    git(repo, "clone", "--quiet", str(repo), str(other))
    git(other, "config", "user.name", "Test")
    git(other, "config", "user.email", "test@example.com")
    target = commit(other, "external", "committed\n")
    (other / "external").write_text("uncommitted\n")
    assert plan(repo, source, dry_run=True).action == "noop"
    qualified = plan(repo, f"{other}:HEAD", dry_run=True)
    assert (qualified.source, qualified.cut, qualified.target, qualified.action) == (source, target, target, "ff")
    assert qualified.object_sources == (str(other),)
    assert git_run(repo, "cat-file", "-e", target, check=False).returncode != 0
    git(repo, "fetch", str(other), "HEAD")  # The workspace adapter normally imports the objects.
    work, state = isolation(repo, tmp_path)
    assert drive(work, state, qualified) == []
    assert (work / "external").read_text() == "committed\n"
    assert git(repo, "rev-parse", "HEAD") == source


def test_tracking_dry_run_does_not_fetch_or_update_unselected_ref(repo, tmp_path):
    current = git(repo, "symbolic-ref", "--short", "HEAD")
    source = git(repo, "rev-parse", "HEAD")
    other = tmp_path / "remote"
    git(repo, "clone", "--quiet", str(repo), str(other))
    git(other, "config", "user.name", "Test")
    git(other, "config", "user.email", "test@example.com")
    git(repo, "remote", "add", "up", str(other))
    git(repo, "fetch", "up")
    git(repo, "branch", "--set-upstream-to", f"up/{current}")
    before_fetch_head = (repo / ".git" / "FETCH_HEAD").read_bytes()
    target = commit(other, "new", "new\n")
    git(other, "branch", "unselected", target)
    cached = plan(repo, current, dry_run=True)
    assert cached.target == source and cached.tracking == (f"cached (not fetched): refs/remotes/up/{current}",)
    assert git_run(repo, "cat-file", "-e", target, check=False).returncode != 0
    planned = plan(repo, current)
    assert planned.action == "ff" and planned.target == target
    assert planned.tracking == (f"fetched: refs/remotes/up/{current}",)
    assert (repo / ".git" / "FETCH_HEAD").read_bytes() == before_fetch_head
    assert git_run(repo, "show-ref", "--verify", "refs/remotes/up/unselected", check=False).returncode != 0
    assert git(repo, "rev-parse", "HEAD") == source


def test_hex_named_branch_resolves_as_tracking_ref_not_object(repo, tmp_path):
    source = git(repo, "rev-parse", "HEAD")
    other = tmp_path / "remote"
    git(repo, "clone", "--quiet", str(repo), str(other))
    git(other, "config", "user.name", "Test")
    git(other, "config", "user.email", "test@example.com")
    git(other, "switch", "-c", "feed")
    target = commit(other, "new", "new\n")
    git(repo, "remote", "add", "up", str(other))
    git(repo, "fetch", "up")
    planned = plan(repo, "feed", dry_run=True)
    assert (planned.target, planned.tracking) == (target, ("cached (not fetched): refs/remotes/up/feed",))
    assert plan(repo, source[:8], dry_run=True).target == source


def test_default_merge_replay_keeps_ordered_parents_and_checks_merge(repo, tmp_path):
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "upstream", base)
    left = commit(repo, "left", "left\n")
    git(repo, "switch", "-c", "side", base)
    right = commit(repo, "right", "right\n")
    git(repo, "switch", "-")
    git(repo, "merge", "--no-ff", "-m", "merge side; printf bad", "side")
    merge = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "upstream")
    target = commit(repo, "upstream", "upstream\n")
    git(repo, "switch", "-")
    git(repo, "config", "rebase.updateRefs", "true")
    git(repo, "config", "rebase.autoStash", "true")
    git(repo, "config", "rebase.abbreviateCommands", "true")
    git(repo, "config", "sequence.editor", "touch ../UNTRUSTED_EDITOR")
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    hook = hooks / "pre-rebase"
    hook.write_text("#!/bin/sh\nexit 97\n")
    hook.chmod(0o755)
    git(repo, "config", "core.hooksPath", str(hooks))
    planned = plan(repo, "upstream")
    assert planned.merges == (merge,)
    git(repo, "config", "--unset", "core.hooksPath")
    work, state = isolation(repo, tmp_path)
    git(work, "config", "core.hooksPath", str(hooks))
    assert set(drive(work, state, planned)) == {left, right, merge}
    mapped = native_candidates(state)
    parents = git(work, "rev-list", "--parents", "-n1", "HEAD").split()
    assert parents == [mapped[merge], mapped[left], mapped[right]]
    assert git(work, "rev-parse", f"{mapped[left]}^") == target
    assert git(repo, "rev-parse", "side") == right
    assert not (tmp_path / "UNTRUSTED_EDITOR").exists()


def test_reorder_is_declarative_and_checked_at_each_action(repo, tmp_path):
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "upstream", base)
    first = commit(repo, "one", "one\n", message="exec touch HARMLESS; $(false)")
    second = commit(repo, "two", "two\n")
    original_tree = git(repo, "rev-parse", "HEAD^{tree}")
    order = tmp_path / "order"
    order.write_text(f"exec touch SHOULD_NOT_EXIST\n{first}\n{second}\n")
    with pytest.raises(LgitError, match="full commit OID"):
        plan(repo, "upstream", reorder=order)
    order.write_text(f"{second}\n{second}\n")
    with pytest.raises(LgitError, match="Duplicate"):
        plan(repo, "upstream", reorder=order)
    order.write_text(f"{second}\n{first}\n")
    planned = plan(repo, "upstream", reorder=order, dry_run=True)
    assert planned.pure_reorder and planned.action == "replay"
    work, state = isolation(repo, tmp_path)
    assert drive(work, state, planned) == [second, first]
    assert git(work, "rev-parse", "HEAD^{tree}") == original_tree
    assert git(work, "ls-tree", "--name-only", "HEAD^").splitlines() == ["app.py", "two"]
    assert not (work / "HARMLESS").exists()


def test_conflict_inspection_and_resume_keeps_empty_action(repo, tmp_path):
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "upstream", base)
    first = commit(repo, "app.py", "conflicting topic\n")
    second = commit(repo, "two", "independent\n")
    git(repo, "switch", "upstream")
    upstream = commit(repo, "app.py", "conflicting upstream\n")
    git(repo, "switch", "-")
    planned = plan(repo, "upstream")
    work, state = isolation(repo, tmp_path)
    assert NativeController(work, state, planned).inspect().kind == "not_started"
    event = NativeController(work, state, planned).advance(start=True)
    assert (event.kind, event.original) == ("conflict", first), event
    provenance = native_action(work, state, planned, first)
    assert provenance.original_parents == (base,)
    assert provenance.expected_parents == provenance.current_parents == (upstream,)
    assert NativeController(work, state, planned).advance(start=False) == event
    git(work, "restore", "--source=HEAD", "--staged", "--worktree", "--", "app.py")
    assert NativeController(work, state, planned).inspect().kind == "conflict"
    event = NativeController(work, state, planned).advance(start=False)
    assert (event.kind, event.original) == ("checkpoint", first), event
    assert native_action(work, state, planned, first).disposition == "became-empty"
    event = NativeController(work, state, planned).advance(start=False)
    assert (event.kind, event.original) == ("checkpoint", second), event
    assert NativeController(work, state, planned).advance(start=False).kind == "done"
    assert git(work, "show", "HEAD:app.py") == "conflicting upstream"
    assert set(native_candidates(state)) == {first, second}


def test_merge_conflict_keeps_original_identity_and_actual_other_head(repo, tmp_path):
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "upstream", base)
    left = commit(repo, "app.py", "left\n")
    git(repo, "switch", "-c", "side", base)
    right = commit(repo, "app.py", "right\n")
    git(repo, "switch", "-")
    result = git_run(repo, "merge", "--no-ff", "side", check=False)
    assert result.returncode == 1
    merged = commit(repo, "app.py", "left and right\n", message="combine branches")
    git(repo, "switch", "upstream")
    commit(repo, "upstream", "new base\n")
    git(repo, "switch", "-")

    order = tmp_path / "order"
    order.write_text(f"{merged}\n{left}\n{right}\n")
    with pytest.raises(LgitError, match="before it is replayed"):
        plan(repo, "upstream", reorder=order, dry_run=True)
    with pytest.raises(LgitError, match="full commit OID"):
        plan(repo, "upstream", reorder=order, no_merges=True, dry_run=True)

    planned = plan(repo, "upstream")
    work, state = isolation(repo, tmp_path)
    event = NativeController(work, state, planned).advance(start=True)
    while event.kind == "checkpoint":
        event = NativeController(work, state, planned).advance(start=False)
    assert (event.kind, event.original) == ("conflict", merged), event
    parents = native_action(work, state, planned, merged)
    mapped = native_candidates(state)
    assert parents.original_parents == (left, right)
    assert parents.current_parents == parents.expected_parents == (mapped[left], mapped[right])
    (work / "app.py").write_text("left and right\n")
    git(work, "add", "--", "app.py")
    event = NativeController(work, state, planned).advance(start=False)
    assert (event.kind, event.original) == ("checkpoint", merged), event
    assert NativeController(work, state, planned).advance(start=False).kind == "done"
    assert git(work, "show", "HEAD:app.py") == "left and right"


def test_resume_after_commit_before_native_break_does_not_replay_it(repo, tmp_path):
    git(repo, "branch", "upstream")
    a = commit(repo, "a", "a\n")
    b = commit(repo, "b", "b\n")
    order = tmp_path / "order"
    order.write_text(f"{b}\n{a}\n")
    planned = plan(repo, "upstream", reorder=order)
    work, state = isolation(repo, tmp_path)
    assert NativeController(work, state, planned).advance(start=True).original == b
    original_candidate = git(work, "rev-parse", "HEAD")
    seq = Path(git(work, "rev-parse", "--absolute-git-dir")) / "rebase-merge"
    done, todo = seq / "done", seq / "git-rebase-todo"
    completed = done.read_bytes()
    assert completed.endswith(b"break\n")
    done.write_bytes(completed.removesuffix(b"break\n"))
    todo.write_bytes(b"break\n" + todo.read_bytes())

    recovered = NativeController(work, state, planned).inspect()
    assert (recovered.kind, recovered.original) == ("checkpoint", b)
    next_event = NativeController(work, state, planned).advance(start=False)
    assert (next_event.kind, next_event.original) == ("checkpoint", a)
    assert git(work, "rev-parse", "HEAD^") == original_candidate
    assert native_candidates(state)[b] == original_candidate
    assert NativeController(work, state, planned).advance(start=False).kind == "done"


def test_modified_remaining_todo_cannot_execute_commands(repo, tmp_path):
    git(repo, "branch", "upstream")
    a = commit(repo, "a", "a\n")
    b = commit(repo, "b", "b\n")
    order = tmp_path / "order"
    order.write_text(f"{b}\n{a}\n")
    planned = plan(repo, "upstream", reorder=order)
    work, state = isolation(repo, tmp_path)
    assert NativeController(work, state, planned).advance(start=True).kind == "checkpoint"
    todo = Path(git(work, "rev-parse", "--absolute-git-dir")) / "rebase-merge" / "git-rebase-todo"
    todo.write_bytes(b"exec touch INJECTED\n" + todo.read_bytes())
    event = NativeController(work, state, planned).advance(start=False)
    assert event.kind == "blocked" and "todo differs" in event.detail
    assert not (work / "INJECTED").exists()


@pytest.fixture
def native_checkpoint(repo, tmp_path):
    git(repo, "branch", "upstream")
    first = commit(repo, "first", "first\n")
    second = commit(repo, "second", "second\n")
    order = tmp_path / "order"
    order.write_text(f"{second}\n{first}\n")
    planned = plan(repo, "upstream", reorder=order)
    work, state = isolation(repo, tmp_path)
    controller = NativeController(work, state, planned)
    event = controller.advance(start=True)
    assert (event.kind, event.original) == ("checkpoint", second)
    return work, state, planned, controller, event


def test_native_receipt_requires_exact_head_even_with_same_tree(native_checkpoint):
    work, state, _, controller, event = native_checkpoint
    action = controller.action(event)
    receipt = NativeReceipt(action.original, action.candidate, action.tree, action.current_parents)
    git(work, "commit", "--amend", "-m", "new candidate identity")
    blocked = controller.advance(start=False, verified=receipt)
    assert blocked.kind == "blocked" and "HEAD changed" in blocked.detail
    assert not native_candidates(state)
    amended = controller.action(event)
    assert amended.tree == receipt.tree and amended.candidate != receipt.candidate
    fresh = NativeReceipt(amended.original, amended.candidate, amended.tree, amended.current_parents)
    assert controller.advance(start=False, verified=fresh).kind == "checkpoint"
    assert native_candidates(state) == {amended.original: amended.candidate}


def test_native_receipt_refuses_dirty_path_hidden_by_index_flag(native_checkpoint):
    work, state, _, controller, event = native_checkpoint
    action = controller.action(event)
    receipt = NativeReceipt(action.original, action.candidate, action.tree, action.current_parents)
    git(work, "update-index", "--assume-unchanged", "second")
    (work / "second").write_text("unverified mutation")
    blocked = controller.advance(start=False, verified=receipt)
    assert blocked.kind == "blocked" and "index entries" in blocked.detail
    assert not native_candidates(state)


def test_native_receipt_refuses_index_race_at_continuation(native_checkpoint, monkeypatch):
    work, state, _, controller, event = native_checkpoint
    action = controller.action(event)
    receipt = NativeReceipt(action.original, action.candidate, action.tree, action.current_parents)
    run = controller._git

    def race(*args, **kwargs):
        result = run(*args, **kwargs)
        if args[0] == "status":
            (work / "raced").write_text("added after status")
            git(work, "add", "--", "raced")
        return result

    monkeypatch.setattr(controller, "_git", race)
    blocked = controller.advance(start=False, verified=receipt)
    assert blocked.kind == "blocked" and "changed during its continuation guard" in blocked.detail
    assert not native_candidates(state)


def test_native_restart_refuses_modified_graph(native_checkpoint):
    work, state, planned, _, _ = native_checkpoint
    admin = Path(git(work, "rev-parse", "--absolute-git-dir"))
    todo = admin / "rebase-merge" / "git-rebase-todo"
    injected = "exec touch INJECTED\n"
    todo.write_text(injected + todo.read_text())
    graph = state / "native" / "graph.json"
    script = graph.read_text()
    start = script.index(r"break\n") + len(r"break\n")
    graph.write_text(script[:start] + injected.replace("\n", r"\n") + script[start:])

    event = NativeController(work, state, planned).advance(start=False)
    assert event.kind == "blocked" and "validated graph" in event.detail
    assert not (work / "INJECTED").exists()
