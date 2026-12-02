from __future__ import annotations

import asyncio
from argparse import Namespace
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from lgit import api, compose, git
from lgit.changelog import ChangelogWeaver, stage_changelog_blob
from lgit.compose import ComposeExecutableGroup, ComposeExecutablePlan, ComposeIntentGroup
from lgit.config import CommitConfig
from lgit.errors import GitError, NoChanges, ValidationFailure
from lgit.judgment import Answers, Choice, ChoiceAnswer, Judge, JudgmentRequest
from lgit.mechanical import MECHANICAL_MARKER, HunkJudgments, HunkVerdict
from lgit.models import Scope
from lgit.patch import (
    build_compose_snapshot,
    create_executable_group_patch,
    pin_snapshot_staged_state,
    render_snapshot_diff,
)

_EMPTY_CHANGELOG = "# Changelog\n\n## [Unreleased]\n"


def _changelog(*entries: str) -> str:
    if not entries:
        return _EMPTY_CHANGELOG
    bullets = "\n".join(f"- {entry}" for entry in entries)
    return f"{_EMPTY_CHANGELOG}\n### Added\n\n{bullets}\n"


def _compose_args(repo: Path) -> Namespace:
    return Namespace(
        dir=str(repo),
        preview=False,
        max_commits=None,
        sign=False,
        signoff=False,
        debug_output=None,
    )


async def _prepared_two_group_messages(*args: object) -> list[str]:
    return ["feat: added alpha support", "fix: fixed beta parsing"]


def _prepare_two_group_weave(
    repo: Path,
    run_git: Callable[..., object],
    *,
    authored_entry: str | None = None,
):
    (repo / "CHANGELOG.md").write_text(_EMPTY_CHANGELOG, encoding="utf-8")
    (repo / "a.py").write_text("alpha = 1\n", encoding="utf-8")
    (repo / "b.py").write_text("beta = 1\n", encoding="utf-8")
    run_git(repo, "add", ".")
    run_git(repo, "commit", "-m", "initial")

    (repo / "a.py").write_text("alpha = 2\n", encoding="utf-8")
    (repo / "b.py").write_text("beta = 2\n", encoding="utf-8")
    if authored_entry is not None:
        (repo / "CHANGELOG.md").write_text(_changelog(authored_entry), encoding="utf-8")
    run_git(repo, "add", ".")

    config = CommitConfig()
    target_tree = git.write_real_index_tree(repo)
    weaver = ChangelogWeaver.create(repo, config, target_tree)
    assert weaver is not None
    exclude = weaver.exclude_pathspecs()
    snapshot = pin_snapshot_staged_state(
        build_compose_snapshot(
            git.get_compose_diff(repo, config, target_tree, exclude=exclude),
            git.get_compose_stat(repo, target_tree, exclude=exclude),
        ),
        repo,
        target_tree,
    )
    a_file = snapshot.file_by_path("a.py")
    b_file = snapshot.file_by_path("b.py")
    assert a_file is not None and b_file is not None
    plan = ComposeExecutablePlan(
        groups=(
            ComposeExecutableGroup(
                group_id="G1",
                commit_type="feat",
                scope=None,
                file_ids=(a_file.file_id,),
                rationale="add alpha support",
                dependencies=(),
                hunk_ids=a_file.hunk_ids,
            ),
            ComposeExecutableGroup(
                group_id="G2",
                commit_type="fix",
                scope=None,
                file_ids=(b_file.file_id,),
                rationale="fix beta parsing",
                dependencies=("G1",),
                hunk_ids=b_file.hunk_ids,
            ),
        ),
        dependency_order=(0, 1),
    )
    return snapshot, plan, config, _compose_args(repo), compose.capture_compose_base_state(repo), weaver


def _prepare_flush_guard(
    repo: Path,
    run_git: Callable[..., object],
):
    (repo / "CHANGELOG.md").write_text(_EMPTY_CHANGELOG, encoding="utf-8")
    (repo / "app.py").write_text("value = 1\n", encoding="utf-8")
    run_git(repo, "add", ".")
    run_git(repo, "commit", "-m", "initial")

    target_content = _changelog("Added target capability")
    (repo / "CHANGELOG.md").write_text(target_content, encoding="utf-8")
    run_git(repo, "add", "CHANGELOG.md")
    target_tree = git.write_real_index_tree(repo)
    weaver = ChangelogWeaver.create(repo, CommitConfig(), target_tree)
    assert weaver is not None

    desired_content = _changelog("Added target capability", "Added woven capability")
    state = weaver.boundaries[0]
    state.chain_content = desired_content
    state.worktree_content = desired_content
    return weaver, target_content, desired_content


def _shared_file_diff() -> tuple[str, str]:
    return (
        """diff --git a/src/lib.rs b/src/lib.rs
index 1111111..2222222 100644
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1,3 +1,3 @@
-fn alpha() {
+fn alpha_changed() {
     println!("alpha");
 }
@@ -12,3 +12,3 @@
-fn beta() {
+fn beta_changed() {
     println!("beta");
 }
diff --git a/tests/lib.rs b/tests/lib.rs
index 3333333..4444444 100644
--- a/tests/lib.rs
+++ b/tests/lib.rs
@@ -1,3 +1,4 @@
 fn test_it() {
+    assert!(true);
 }
""",
        " src/lib.rs | 4 ++--\n tests/lib.rs | 1 +\n",
    )


def _build_test_snapshot():
    return build_compose_snapshot(*_shared_file_diff())


def _build_large_snapshot(file_count: int, hunks_per_file: int):
    diff: list[str] = []
    for file_idx in range(file_count):
        path = f"src/module_{file_idx:03}.rs"
        diff.extend(
            [
                f"diff --git a/{path} b/{path}\n",
                "index 1111111..2222222 100644\n",
                f"--- a/{path}\n",
                f"+++ b/{path}\n",
            ]
        )
        for hunk_idx in range(hunks_per_file):
            line_no = hunk_idx * 4 + 1
            diff.extend(
                [
                    f"@@ -{line_no},1 +{line_no},1 @@\n",
                    f"-old_{file_idx}_{hunk_idx}\n",
                    f"+new_{file_idx}_{hunk_idx}\n",
                ]
            )
    return build_compose_snapshot("".join(diff), "")


def _build_multi_area_snapshot():
    diff: list[str] = []
    areas = (
        ("apps/frontend/src/server", 72),
        ("packages/model/src/models", 54),
        ("apps/daemon/src/worker", 43),
        (".github/workflows", 16),
    )
    for prefix, count in areas:
        for file_idx in range(count):
            path = f"{prefix}/file_{file_idx:03}.rs"
            diff.extend(
                [
                    f"diff --git a/{path} b/{path}\n",
                    "index 1111111..2222222 100644\n",
                    f"--- a/{path}\n",
                    f"+++ b/{path}\n",
                    "@@ -1,1 +1,1 @@\n",
                    f"-old_{file_idx}\n",
                    f"+new_{file_idx}\n",
                ]
            )
    return build_compose_snapshot("".join(diff), "")


def _build_shared_intent_plan(snapshot) -> tuple[tuple[ComposeIntentGroup, ...], tuple[int, ...]]:
    source_file = snapshot.file_by_path("src/lib.rs")
    test_file = snapshot.file_by_path("tests/lib.rs")
    assert source_file is not None and test_file is not None
    groups = (
        ComposeIntentGroup(
            group_id="G1",
            commit_type="refactor",
            scope=None,
            file_ids=(source_file.file_id, test_file.file_id),
            rationale="implementation group",
            dependencies=(),
        ),
        ComposeIntentGroup(
            group_id="G2",
            commit_type="refactor",
            scope=None,
            file_ids=(source_file.file_id,),
            rationale="shared file follow-up",
            dependencies=("G1",),
        ),
    )
    return groups, compose.compute_dependency_order(groups)


def test_compose_file_category_treats_prompts_as_functional_source() -> None:
    diff = """diff --git a/prompts/analysis/default.md b/prompts/analysis/default.md
index 1111111..2222222 100644
--- a/prompts/analysis/default.md
+++ b/prompts/analysis/default.md
@@ -1,1 +1,1 @@
-old prompt
+new prompt
diff --git a/system/analysis/default.md b/system/analysis/default.md
index 5555555..6666666 100644
--- a/system/analysis/default.md
+++ b/system/analysis/default.md
@@ -1,1 +1,1 @@
-old system
+new system
diff --git a/README.md b/README.md
index 3333333..4444444 100644
--- a/README.md
+++ b/README.md
@@ -1,1 +1,1 @@
-old docs
+new docs
"""
    snapshot = build_compose_snapshot(diff, "")
    prompt_file = snapshot.file_by_path("prompts/analysis/default.md")
    system_file = snapshot.file_by_path("system/analysis/default.md")
    readme_file = snapshot.file_by_path("README.md")
    assert prompt_file is not None and system_file is not None and readme_file is not None

    assert compose._compose_file_category(prompt_file) == "prompt"
    assert compose._compose_file_category(system_file) == "prompt"
    assert compose._compose_file_category(readme_file) == "docs"

    feat_group = ComposeIntentGroup(
        group_id="G1",
        commit_type="feat",
        scope=None,
        file_ids=(prompt_file.file_id,),
        rationale="prompt behavior change",
        dependencies=(),
    )
    assert compose._group_type_bonus(prompt_file, feat_group) == 10
    assert compose._fallback_commit_type_for_group(snapshot, [], [prompt_file.file_id]).as_str() == "refactor"


def test_execute_compose_with_temp_index_applies_two_group_plan(
    empty_repo: Path,
    run_git: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (empty_repo / "src").mkdir()
    (empty_repo / "src" / "a.rs").write_text("fn a() {}\n", encoding="utf-8")
    (empty_repo / "src" / "b.rs").write_text("fn b() {}\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")
    run_git(empty_repo, "commit", "-m", "initial")
    (empty_repo / "src" / "a.rs").write_text("fn a_changed() {}\n", encoding="utf-8")
    (empty_repo / "src" / "b.rs").write_text("fn b_changed() {}\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")

    diff = git.get_compose_diff(empty_repo)
    stat = git.get_compose_stat(empty_repo)
    snapshot = pin_snapshot_staged_state(build_compose_snapshot(diff, stat), empty_repo)
    a_file = snapshot.file_by_path("src/a.rs")
    b_file = snapshot.file_by_path("src/b.rs")
    assert a_file is not None and b_file is not None
    plan = ComposeExecutablePlan(
        groups=(
            ComposeExecutableGroup(
                group_id="G1",
                commit_type="refactor",
                scope=None,
                file_ids=(a_file.file_id,),
                rationale="change a",
                dependencies=(),
                hunk_ids=a_file.hunk_ids,
            ),
            ComposeExecutableGroup(
                group_id="G2",
                commit_type="refactor",
                scope=None,
                file_ids=(b_file.file_id,),
                rationale="change b",
                dependencies=("G1",),
                hunk_ids=b_file.hunk_ids,
            ),
        ),
        dependency_order=(0, 1),
    )

    async def prepared_messages(*args: object) -> list[str]:
        return ["refactor: change a", "refactor: change b"]

    monkeypatch.setattr(compose, "_prepare_group_messages", prepared_messages)
    args = Namespace(dir=str(empty_repo), preview=False, sign=False)
    base_state = compose.capture_compose_base_state(empty_repo)

    hashes = asyncio.run(compose.execute_compose(snapshot, plan, CommitConfig(), args, base_state))

    assert len(hashes) == 2
    assert git.get_head_hash(empty_repo) == hashes[1]
    assert run_git(empty_repo, "diff", "--cached").stdout.strip() == ""


def test_execute_compose_failure_before_update_ref_preserves_real_index(
    empty_repo: Path,
    run_git: Callable[..., object],
) -> None:
    (empty_repo / "src").mkdir()
    (empty_repo / "src" / "lib.rs").write_text("old\n", encoding="utf-8")
    (empty_repo / "sentinel.txt").write_text("base\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")
    run_git(empty_repo, "commit", "-m", "initial")
    initial_head = git.get_head_hash(empty_repo)

    (empty_repo / "src" / "lib.rs").write_text("changed\n", encoding="utf-8")
    (empty_repo / "sentinel.txt").write_text("base\nstaged sentinel\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")
    staged_before = run_git(empty_repo, "diff", "--cached").stdout
    assert "staged sentinel" in staged_before

    diff = git.get_compose_diff(empty_repo)
    stat = git.get_compose_stat(empty_repo)
    snapshot = pin_snapshot_staged_state(build_compose_snapshot(diff, stat), empty_repo)
    source_file = snapshot.file_by_path("src/lib.rs")
    assert source_file is not None
    plan = ComposeExecutablePlan(
        groups=(
            ComposeExecutableGroup(
                group_id="G1",
                commit_type="fix",
                scope=None,
                file_ids=(source_file.file_id,),
                rationale="unstageable group",
                dependencies=(),
                hunk_ids=("F999-H001",),
            ),
        ),
        dependency_order=(0,),
    )
    args = Namespace(dir=str(empty_repo), preview=False, sign=False)
    base_state = compose.capture_compose_base_state(empty_repo)

    with pytest.raises(ValidationFailure, match="unknown hunk id"):
        asyncio.run(compose.execute_compose(snapshot, plan, CommitConfig(), args, base_state))

    assert git.get_head_hash(empty_repo) == initial_head
    assert run_git(empty_repo, "diff", "--cached").stdout == staged_before


def test_execute_compose_partial_round_keeps_uncovered_changes_staged(
    empty_repo: Path,
    run_git: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (empty_repo / "a.py").write_text("a1\n", encoding="utf-8")
    (empty_repo / "b.py").write_text("b1\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")
    run_git(empty_repo, "commit", "-m", "initial")
    (empty_repo / "a.py").write_text("a1 changed\n", encoding="utf-8")
    (empty_repo / "b.py").write_text("b1 changed\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")

    snapshot = pin_snapshot_staged_state(
        build_compose_snapshot(git.get_compose_diff(empty_repo), git.get_compose_stat(empty_repo)), empty_repo
    )
    a_file = snapshot.file_by_path("a.py")
    assert a_file is not None
    # A first-round plan that covers only a.py; b.py is left uncovered.
    plan = ComposeExecutablePlan(
        groups=(
            ComposeExecutableGroup(
                group_id="G1",
                commit_type="refactor",
                scope=None,
                file_ids=(a_file.file_id,),
                rationale="change a",
                dependencies=(),
                hunk_ids=a_file.hunk_ids,
            ),
        ),
        dependency_order=(0,),
    )

    async def prepared_messages(*args: object) -> list[str]:
        return ["refactor: changed a"]

    monkeypatch.setattr(compose, "_prepare_group_messages", prepared_messages)
    args = Namespace(dir=str(empty_repo), preview=False, sign=False)
    base_state = compose.capture_compose_base_state(empty_repo)

    hashes = asyncio.run(compose.execute_compose(snapshot, plan, CommitConfig(), args, base_state))

    assert len(hashes) == 1
    # b.py's change must remain *staged* (not demoted to an unstaged edit) so the next round
    # consumes it; a.py is committed, so it is no longer staged.
    assert run_git(empty_repo, "diff", "--cached", "--name-only").stdout.split() == ["b.py"]
    assert "b1 changed" in run_git(empty_repo, "diff", "--cached").stdout
    # A follow-up round still sees the leftover instead of stopping early.
    assert "b.py" in git.get_compose_diff(empty_repo)


def test_execute_compose_partial_round_preserves_mid_run_staging(
    empty_repo: Path,
    run_git: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (empty_repo / "a.py").write_text("a1\n", encoding="utf-8")
    (empty_repo / "b.py").write_text("b1\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")
    run_git(empty_repo, "commit", "-m", "initial")
    (empty_repo / "a.py").write_text("a1 changed\n", encoding="utf-8")
    (empty_repo / "b.py").write_text("b1 changed\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")

    snapshot = pin_snapshot_staged_state(
        build_compose_snapshot(git.get_compose_diff(empty_repo), git.get_compose_stat(empty_repo)), empty_repo
    )
    a_file = snapshot.file_by_path("a.py")
    assert a_file is not None
    plan = ComposeExecutablePlan(
        groups=(
            ComposeExecutableGroup(
                group_id="G1",
                commit_type="refactor",
                scope=None,
                file_ids=(a_file.file_id,),
                rationale="change a",
                dependencies=(),
                hunk_ids=a_file.hunk_ids,
            ),
        ),
        dependency_order=(0,),
    )

    async def prepared_messages(*args: object) -> list[str]:
        # Mid-run, after the snapshot was captured, the user stages: an unrelated new file (c.py)
        # and a *newer* edit to a snapshot path (b.py) that the plan does not cover.
        (empty_repo / "c.py").write_text("user mid-run\n", encoding="utf-8")
        (empty_repo / "b.py").write_text("b1 changed even more\n", encoding="utf-8")
        run_git(empty_repo, "add", "c.py", "b.py")
        return ["refactor: changed a"]

    monkeypatch.setattr(compose, "_prepare_group_messages", prepared_messages)
    args = Namespace(dir=str(empty_repo), preview=False, sign=False)
    base_state = compose.capture_compose_base_state(empty_repo)

    hashes = asyncio.run(compose.execute_compose(snapshot, plan, CommitConfig(), args, base_state))

    assert len(hashes) == 1
    # The uncovered b.py stays staged AND the user's mid-run c.py survives.
    assert sorted(run_git(empty_repo, "diff", "--cached", "--name-only").stdout.split()) == ["b.py", "c.py"]
    # Crucially, b.py keeps the user's mid-run content — it is NOT reverted to the snapshot version.
    staged_b = run_git(empty_repo, "diff", "--cached").stdout
    assert "b1 changed even more" in staged_b
    assert "b1 changed\n" not in staged_b


def test_compose_target_tree_excludes_changes_staged_after_invocation(
    empty_repo: Path,
    run_git: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The exact user scenario: stage A,B; run compose; stage C mid-run. Only A,B must be
    # committed, C must stay staged, and the loop must terminate without consuming C.
    (empty_repo / "a.py").write_text("a1\n", encoding="utf-8")
    (empty_repo / "b.py").write_text("b1\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")
    run_git(empty_repo, "commit", "-m", "initial")
    (empty_repo / "a.py").write_text("a1 changed\n", encoding="utf-8")
    (empty_repo / "b.py").write_text("b1 changed\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")

    # Captured once at invocation — exactly what run_compose_mode pins the loop to.
    target_tree = git.write_real_index_tree(empty_repo)
    snapshot = pin_snapshot_staged_state(
        build_compose_snapshot(
            git.get_compose_diff(empty_repo, None, target_tree),
            git.get_compose_stat(empty_repo, target_tree),
        ),
        empty_repo,
        target_tree,
    )
    a_file = snapshot.file_by_path("a.py")
    b_file = snapshot.file_by_path("b.py")
    assert a_file is not None and b_file is not None
    plan = ComposeExecutablePlan(
        groups=(
            ComposeExecutableGroup(
                group_id="G1",
                commit_type="refactor",
                scope=None,
                file_ids=(a_file.file_id, b_file.file_id),
                rationale="change a and b",
                dependencies=(),
                hunk_ids=a_file.hunk_ids + b_file.hunk_ids,
            ),
        ),
        dependency_order=(0,),
    )

    async def prepared_messages(*args: object) -> list[str]:
        # User stages a brand-new C mid-run, after the target tree was captured.
        (empty_repo / "c.py").write_text("c staged later\n", encoding="utf-8")
        run_git(empty_repo, "add", "c.py")
        return ["refactor: changed a and b"]

    monkeypatch.setattr(compose, "_prepare_group_messages", prepared_messages)
    args = Namespace(dir=str(empty_repo), preview=False, sign=False)
    base_state = compose.capture_compose_base_state(empty_repo)

    hashes = asyncio.run(compose.execute_compose(snapshot, plan, CommitConfig(), args, base_state))

    assert len(hashes) == 1
    # The loop's termination check is against the fixed target tree: A,B are committed, so it
    # reports "no changes" and stops — even though C is now staged.
    with pytest.raises(NoChanges):
        git.get_compose_diff(empty_repo, None, target_tree)
    # C is left staged for the user; A,B are committed (no longer staged).
    assert run_git(empty_repo, "diff", "--cached", "--name-only").stdout.split() == ["c.py"]


def test_run_compose_mode_loops_until_staged_diff_empty(monkeypatch: pytest.MonkeyPatch, empty_repo: Path) -> None:
    rounds: list[int] = []

    async def fake_round(
        args: object,
        config: object,
        target_tree: str,
        round_number: int,
        weaver: object | None = None,
    ) -> list[str]:
        rounds.append(round_number)
        return [f"hash{round_number}"]

    # First post-round check still sees changes toward the target tree; the second is clean.
    remaining = iter(["staged diff remains"])

    def fake_diff(*args: object, **kwargs: object) -> str:
        try:
            return next(remaining)
        except StopIteration:
            raise NoChanges("compose") from None

    monkeypatch.setattr(compose.git, "write_real_index_tree", lambda *a, **k: "T0")
    monkeypatch.setattr(compose, "run_compose_round", fake_round)
    monkeypatch.setattr(compose.git, "get_compose_diff", fake_diff)
    args = Namespace(dir=str(empty_repo), preview=False)

    hashes = asyncio.run(compose.run_compose_mode(args, CommitConfig()))

    assert hashes == ["hash1", "hash2"]
    assert rounds == [1, 2]


def test_run_compose_mode_errors_when_a_round_makes_no_progress(
    monkeypatch: pytest.MonkeyPatch, empty_repo: Path
) -> None:
    async def fake_round(
        args: object,
        config: object,
        target_tree: str,
        round_number: int,
        weaver: object | None = None,
    ) -> list[str]:
        return []

    monkeypatch.setattr(compose.git, "write_real_index_tree", lambda *a, **k: "T0")
    monkeypatch.setattr(compose, "run_compose_round", fake_round)
    monkeypatch.setattr(compose.git, "get_compose_diff", lambda *a, **k: "staged diff remains")
    args = Namespace(dir=str(empty_repo), preview=False)

    with pytest.raises(GitError, match="no progress"):
        asyncio.run(compose.run_compose_mode(args, CommitConfig()))


def test_auto_assign_hunks_marks_shared_file_ambiguous() -> None:
    snapshot = _build_test_snapshot()
    intent_groups, _ = _build_shared_intent_plan(snapshot)

    assigned, ambiguous = compose._auto_assign_hunks(snapshot, intent_groups)

    assert len(ambiguous) == 1
    test_file = snapshot.file_by_path("tests/lib.rs")
    assert test_file is not None
    assigned_to_g1 = assigned["G1"]
    assert all(hunk_id in assigned_to_g1 for hunk_id in test_file.hunk_ids)


def test_ambiguous_fallback_merges_and_prunes_empty_group() -> None:
    snapshot = _build_test_snapshot()
    intent_groups, dependency_order = _build_shared_intent_plan(snapshot)
    assigned, ambiguous_files = compose._auto_assign_hunks(snapshot, intent_groups)
    assigned = defaultdict(set, assigned)
    source_file = snapshot.file_by_path("src/lib.rs")
    assert source_file is not None
    hunk_context = compose._ambiguous_hunk_context(ambiguous_files)
    valid_group_ids = {group.group_id for group in intent_groups}

    evaluation = compose._evaluate_binding(
        [
            {"group_id": "G1", "hunk_ids": (source_file.hunk_ids[0], source_file.hunk_ids[1])},
            {"group_id": "G2", "hunk_ids": (source_file.hunk_ids[1],)},
        ],
        hunk_context,
        valid_group_ids,
        snapshot,
    )
    for group_id, hunk_ids in evaluation.assigned.items():
        assigned[group_id].update(hunk_ids)
    group_rank = {intent_groups[idx].group_id: position for position, idx in enumerate(dependency_order)}
    compose._assign_unresolved_hunks(evaluation.unresolved, assigned, ambiguous_files, group_rank)

    executable_plan = compose._finalize_executable_plan(snapshot, intent_groups, assigned)

    assert len(executable_plan.groups) == 1
    assert executable_plan.groups[0].group_id == "G1"
    assert all(hunk_id in executable_plan.groups[0].hunk_ids for hunk_id in source_file.hunk_ids)


def test_validate_executable_plan_rejects_overlap() -> None:
    snapshot = _build_test_snapshot()
    source_file = snapshot.file_by_path("src/lib.rs")
    assert source_file is not None
    executable_plan = ComposeExecutablePlan(
        groups=(
            ComposeExecutableGroup(
                group_id="G1",
                commit_type="refactor",
                scope=None,
                file_ids=(source_file.file_id,),
                rationale="group one",
                dependencies=(),
                hunk_ids=(source_file.hunk_ids[0],),
            ),
            ComposeExecutableGroup(
                group_id="G2",
                commit_type="refactor",
                scope=None,
                file_ids=(source_file.file_id,),
                rationale="group two",
                dependencies=(),
                hunk_ids=(source_file.hunk_ids[0], source_file.hunk_ids[1]),
            ),
        ),
        dependency_order=(0, 1),
    )

    with pytest.raises(ValidationFailure, match="assigned to both"):
        compose._validate_executable_plan(snapshot, executable_plan)


def test_normalize_intent_plan_maps_path_references_to_file_ids() -> None:
    snapshot = _build_test_snapshot()
    planning_index = compose._build_planning_index(snapshot)
    groups = (
        ComposeIntentGroup(
            group_id="G1",
            commit_type="refactor",
            scope=None,
            file_ids=("src/lib.rs", "`tests/lib.rs`"),
            rationale="normalize file references",
            dependencies=(),
        ),
    )

    normalized_groups = compose._normalize_intent_plan(snapshot, planning_index, groups, CommitConfig(), 20)

    assert len(normalized_groups) == 1
    assert normalized_groups[0].file_ids == tuple(file.file_id for file in snapshot.files)


def test_normalize_intent_plan_repairs_missing_files() -> None:
    snapshot = _build_test_snapshot()
    planning_index = compose._build_planning_index(snapshot)
    source_file = snapshot.file_by_path("src/lib.rs")
    test_file = snapshot.file_by_path("tests/lib.rs")
    assert source_file is not None and test_file is not None
    groups = (
        ComposeIntentGroup(
            group_id="G1",
            commit_type="refactor",
            scope=None,
            file_ids=(source_file.file_id,),
            rationale="partial coverage",
            dependencies=(),
        ),
    )

    normalized_groups = compose._normalize_intent_plan(snapshot, planning_index, groups, CommitConfig(), 20)

    assert len(normalized_groups) == 1
    assert source_file.file_id in normalized_groups[0].file_ids
    assert test_file.file_id in normalized_groups[0].file_ids


def test_normalize_intent_plan_drops_placeholder_targets_and_repairs_dependencies() -> None:
    snapshot = _build_multi_area_snapshot()
    planning_index = compose._build_planning_index(snapshot)
    frontend_target = next(target for target in planning_index.targets if target.label.startswith("apps/frontend"))
    model_target = next(target for target in planning_index.targets if target.label.startswith("packages/model"))
    groups = (
        ComposeIntentGroup(
            group_id="G1",
            commit_type="refactor",
            scope=Scope("apps/frontend"),
            file_ids=("G3_PLACEHOLDER", frontend_target.target_id),
            rationale="frontend platform updates",
            dependencies=("group 2", "G1"),
        ),
        ComposeIntentGroup(
            group_id="G2",
            commit_type="refactor",
            scope=Scope("packages/model"),
            file_ids=("UNKNOWN_TARGET", model_target.target_id),
            rationale="model storage updates",
            dependencies=("F5",),
        ),
    )

    normalized_groups = compose._normalize_intent_plan(snapshot, planning_index, groups, CommitConfig(), 20)

    assert len(normalized_groups) == 2
    assert all(file_id.startswith("F") for file_id in normalized_groups[0].file_ids)
    assert "G3_PLACEHOLDER" not in normalized_groups[0].file_ids
    assert "UNKNOWN_TARGET" not in normalized_groups[1].file_ids
    assert normalized_groups[0].dependencies == ("G2",)
    assert normalized_groups[1].dependencies == ()


def test_render_snapshot_summary_keeps_all_hunks_for_small_snapshot() -> None:
    snapshot = _build_test_snapshot()
    summary = compose._render_snapshot_summary(snapshot, [])
    source_file = snapshot.file_by_path("src/lib.rs")
    assert source_file is not None

    assert "# snapshot compacted" not in summary
    for hunk_id in source_file.hunk_ids:
        assert hunk_id in summary


def test_render_snapshot_summary_compacts_large_snapshot() -> None:
    snapshot = _build_large_snapshot(160, 4)
    summary = compose._render_snapshot_summary(snapshot, [])

    assert "# snapshot compacted" in summary
    assert "- F001 src/module_000.rs (+4/-4, 4 hunks)" in summary
    assert "F001-H001" in summary
    assert "F001-H004" in summary
    assert "F001-H002" not in summary
    assert "F001-H003" not in summary
    assert "... 2 more hunks omitted from F001" in summary


def test_build_planning_index_uses_area_targets_for_large_snapshot() -> None:
    snapshot = _build_multi_area_snapshot()
    planning_index = compose._build_planning_index(snapshot)

    assert planning_index.mode == compose.PlanningMode.AREA
    assert len(planning_index.targets) < len(snapshot.files)
    assert any(target.label.startswith("apps/frontend") for target in planning_index.targets)
    assert "planning over" in compose._render_planning_stat(planning_index)


def test_area_planning_stops_at_workstream_boundaries_and_aliases_paths() -> None:
    diff: list[str] = []
    for crate_idx in range(24):
        path = f"crates/crate_{crate_idx:02}/src/lib.rs"
        diff.extend(
            [
                f"diff --git a/{path} b/{path}\n",
                "index 1111111..2222222 100644\n",
                f"--- a/{path}\n",
                f"+++ b/{path}\n",
            ]
        )
        for hunk_idx in range(24):
            line_no = hunk_idx * 2 + 1
            diff.extend(
                [
                    f"@@ -{line_no},1 +{line_no},1 @@\n",
                    f"-old_{crate_idx}_{hunk_idx}\n",
                    f"+new_{crate_idx}_{hunk_idx}\n",
                ]
            )
    snapshot = build_compose_snapshot("".join(diff), "")
    planning_index = compose._build_planning_index(snapshot)

    assert planning_index.mode == compose.PlanningMode.AREA
    assert len(planning_index.targets) == 24
    assert {target.label for target in planning_index.targets} == {
        f"crates/crate_{idx:02}/src/lib.rs" for idx in range(24)
    }
    first_file = snapshot.files[0]
    first_target = next(target for target in planning_index.targets if first_file.file_id in target.file_ids)
    assert planning_index.aliases[first_file.path] == first_target.target_id
    assert planning_index.aliases[first_file.file_id] == first_target.target_id


def test_split_grab_bag_groups_partitions_unrelated_workstreams() -> None:
    paths = [f"crates/workstream_{idx}/src/lib.rs" for idx in range(5)]
    diff = "".join(
        (
            f"diff --git a/{path} b/{path}\n"
            "index 1111111..2222222 100644\n"
            f"--- a/{path}\n"
            f"+++ b/{path}\n"
            "@@ -1,1 +1,1 @@\n"
            "-old\n"
            "+new\n"
        )
        for path in paths
    )
    snapshot = build_compose_snapshot(diff, "")
    group = ComposeIntentGroup(
        "G1",
        "chore",
        Scope("build"),
        tuple(file.file_id for file in snapshot.files),
        "update build configuration",
        (),
    )

    groups = compose._split_grab_bag_groups(snapshot, (group,), 5)

    assert len(groups) == 5
    assert {file_id for item in groups for file_id in item.file_ids} == {file.file_id for file in snapshot.files}
    assert all(
        len(
            {
                snapshot.file_by_id(file_id).path.split("/")[1]
                for file_id in item.file_ids
                if snapshot.file_by_id(file_id) is not None
            }
        )
        == 1
        for item in groups
    )


def _crate_snapshot(paths: Sequence[str]):
    diff = "".join(
        f"diff --git a/{path} b/{path}\nindex 1111111..2222222 100644\n--- a/{path}\n+++ b/{path}\n"
        "@@ -1,1 +1,1 @@\n-old\n+new\n"
        for path in paths
    )
    return build_compose_snapshot(diff, "")


_CROSS_CRATE_FEATURE = (
    "Cargo.lock",
    "crates/cli/tests/data/typed_array_search.js",
    "crates/jit/src/record/typed.rs",
    "crates/objects/src/buffer.rs",
    "crates/vm/src/buffers/typed_array.rs",
    "docs/jit-ir.md",
)


def test_file_mode_plan_keeps_cross_crate_group_whole() -> None:
    snapshot = _crate_snapshot(_CROSS_CRATE_FEATURE)
    raw = {
        "groups": [
            {
                "group_id": "G1",
                "type": "feat",
                "scope": "jit",
                "file_ids": [file.file_id for file in snapshot.files],
                "rationale": "typed-array search intrinsics",
            }
        ]
    }

    groups = compose._analyze_compose_intent_from_mapping(raw, snapshot, CommitConfig(), 32)

    assert [(group.group_id, set(group.file_ids)) for group in groups] == [
        ("G1", {file.file_id for file in snapshot.files})
    ]


def test_split_grab_bag_groups_keeps_rationale_off_test_only_partition() -> None:
    snapshot = _crate_snapshot(_CROSS_CRATE_FEATURE)
    group = ComposeIntentGroup(
        "G1",
        "feat",
        Scope("jit"),
        tuple(file.file_id for file in snapshot.files),
        "typed-array search intrinsics",
        (),
    )

    groups = compose._split_grab_bag_groups(snapshot, (group,), 32)

    primary = next(item for item in groups if item.group_id == "G1")
    assert [snapshot.file_by_id(file_id).path for file_id in primary.file_ids] == ["crates/jit/src/record/typed.rs"]


def test_normalize_intent_plan_expands_area_targets() -> None:
    snapshot = _build_multi_area_snapshot()
    planning_index = compose._build_planning_index(snapshot)
    midpoint = len(planning_index.targets) // 2
    first_group_targets = tuple(target.label for target in planning_index.targets[:midpoint])
    second_group_targets = tuple(target.label for target in planning_index.targets[midpoint:])
    groups = (
        ComposeIntentGroup("G1", "refactor", None, first_group_targets, "frontend and model", ()),
        ComposeIntentGroup("G2", "refactor", None, second_group_targets, "daemon and ci", ()),
    )

    normalized_groups = compose._normalize_intent_plan(snapshot, planning_index, groups, CommitConfig(), 20)

    assert len(normalized_groups) == 2
    assert all(file_id.startswith("F") for group in normalized_groups for file_id in group.file_ids)
    assert first_group_targets != normalized_groups[0].file_ids
    assert len({file_id for group in normalized_groups for file_id in group.file_ids}) == len(snapshot.files)


def test_large_patch_fallback_splits_monolithic_area_plan() -> None:
    snapshot = _build_multi_area_snapshot()
    planning_index = compose._build_planning_index(snapshot)
    monolithic_group = ComposeIntentGroup(
        group_id="G1",
        commit_type="refactor",
        scope=None,
        file_ids=tuple(file.file_id for file in snapshot.files),
        rationale="repo-wide refactor",
        dependencies=(),
    )

    assert compose._should_force_large_patch_fallback(snapshot, planning_index, [monolithic_group], 6)
    fallback_groups = compose._fallback_intent_groups(snapshot, planning_index, 6, CommitConfig())

    assert len(fallback_groups) >= 3
    assert len({file_id for group in fallback_groups for file_id in group.file_ids}) == len(snapshot.files)
    assert any("frontend" in group.rationale for group in fallback_groups)


def test_should_collect_compose_observations_skips_area_mode() -> None:
    snapshot = _build_large_snapshot(160, 4)
    config = CommitConfig(map_reduce_threshold=1_000)
    counter = compose._create_token_counter(config)

    # Large (area-mode) snapshots skip observation collection even though map-reduce would apply.
    assert compose._should_use_map_reduce(snapshot.diff, config, counter)
    collects = not compose._is_large_compose_snapshot(snapshot) and compose._should_use_map_reduce(
        snapshot.diff, config, counter
    )
    assert not collects


def test_compose_analysis_strategy_uses_map_reduce_for_large_diff() -> None:
    config = CommitConfig(map_reduce_threshold=20)
    counter = compose._create_token_counter(config)
    payload = "a" * 200
    diff = f"diff --git a/a.rs b/a.rs\n@@ -0,0 +1 @@\n+{payload}"

    assert compose._compose_analysis_strategy(diff, config, counter) == compose.ComposeAnalysisStrategy.MAP_REDUCE


def test_compose_analysis_strategy_truncates_when_map_reduce_disabled() -> None:
    config = CommitConfig(map_reduce_enabled=False, max_diff_tokens=1, max_diff_length=10_000)
    counter = compose._create_token_counter(config)

    assert compose._compose_truncation_length(config) == 4
    assert (
        compose._compose_analysis_strategy("diff --git a/models.json b/models.json\n+large", config, counter)
        == compose.ComposeAnalysisStrategy.SMART_TRUNCATE
    )


def test_compose_analysis_strategy_keeps_small_group_direct() -> None:
    config = CommitConfig(map_reduce_threshold=1_000, max_diff_tokens=1_000, max_diff_length=10_000)
    counter = compose._create_token_counter(config)

    assert (
        compose._compose_analysis_strategy("diff --git a/a.rs b/a.rs\n+a", config, counter)
        == compose.ComposeAnalysisStrategy.DIRECT
    )


def test_fallback_commit_type_classifies_dependency_files_as_build() -> None:
    diff = """diff --git a/package.json b/package.json
index 1111111..2222222 100644
--- a/package.json
+++ b/package.json
@@ -1,1 +1,1 @@
-{"dependencies": {}}
+{"dependencies": {"x": "1"}}
"""
    snapshot = build_compose_snapshot(diff, "")
    file = snapshot.file_by_path("package.json")
    assert file is not None

    assert compose._fallback_commit_type_for_group(snapshot, [], [file.file_id]).as_str() == "build"


def test_fallback_commit_type_classifies_new_source_workstream_as_feat() -> None:
    diff = """diff --git a/crates/new/src/lib.rs b/crates/new/src/lib.rs
new file mode 100644
index 0000000..2222222
--- /dev/null
+++ b/crates/new/src/lib.rs
@@ -0,0 +1,1 @@
+pub fn added() {}
"""
    snapshot = build_compose_snapshot(diff, "")
    file = snapshot.file_by_path("crates/new/src/lib.rs")
    assert file is not None

    assert compose._fallback_commit_type_for_group(snapshot, [], [file.file_id]).as_str() == "feat"


def test_chunk_ambiguous_files_splits_large_binding_request() -> None:
    ambiguous_files = [
        {
            "file_id": "F001",
            "path": "src/alpha.rs",
            "candidate_group_ids": ("G1", "G2"),
            "hunk_ids": tuple(f"F001-H{idx:03}" for idx in range(1, 71)),
        },
        {
            "file_id": "F002",
            "path": "src/beta.rs",
            "candidate_group_ids": ("G1", "G3"),
            "hunk_ids": tuple(f"F002-H{idx:03}" for idx in range(1, 61)),
        },
        {
            "file_id": "F003",
            "path": "src/gamma.rs",
            "candidate_group_ids": ("G2", "G3"),
            "hunk_ids": tuple(f"F003-H{idx:03}" for idx in range(1, 11)),
        },
    ]

    batches = compose._chunk_ambiguous_files(ambiguous_files)
    total_hunks = sum(len(file["hunk_ids"]) for batch in batches for file in batch)

    assert len(batches) == 2
    assert len(batches[0]) == 1
    assert len(batches[1]) == 2
    assert total_hunks == 140
    assert all(
        len(batch) <= compose.MAX_BIND_FILES_PER_REQUEST
        and sum(len(file["hunk_ids"]) for file in batch) <= compose.MAX_BIND_HUNKS_PER_REQUEST
        for batch in batches
    )


def test_compose_diff_and_stat_exclude_claimed_changelog(
    empty_repo: Path,
    run_git: Callable[..., object],
) -> None:
    (empty_repo / "CHANGELOG.md").write_text(_EMPTY_CHANGELOG, encoding="utf-8")
    (empty_repo / "app.py").write_text("value = 1\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")
    run_git(empty_repo, "commit", "-m", "initial")

    (empty_repo / "CHANGELOG.md").write_text(
        _changelog("Added hand-authored capability"),
        encoding="utf-8",
    )
    (empty_repo / "app.py").write_text("value = 2\n", encoding="utf-8")
    run_git(empty_repo, "add", ".")

    exclude = (":(exclude,top)CHANGELOG.md",)
    diff = git.get_compose_diff(empty_repo, exclude=exclude)
    stat = git.get_compose_stat(empty_repo, exclude=exclude)

    assert "diff --git a/CHANGELOG.md b/CHANGELOG.md" not in diff
    assert "diff --git a/app.py b/app.py" in diff
    assert "CHANGELOG.md" not in stat
    assert "app.py" in stat


def test_changelog_weaver_disabled_does_not_claim_boundary(
    empty_repo: Path,
    run_git: Callable[..., object],
) -> None:
    (empty_repo / "CHANGELOG.md").write_text(_EMPTY_CHANGELOG, encoding="utf-8")
    run_git(empty_repo, "add", "CHANGELOG.md")
    run_git(empty_repo, "commit", "-m", "initial")
    target_tree = git.write_real_index_tree(empty_repo)

    assert ChangelogWeaver.create(empty_repo, CommitConfig(changelog_enabled=False), target_tree) is None


def test_changelog_weaver_skips_changelog_absent_from_target(
    empty_repo: Path,
    run_git: Callable[..., object],
) -> None:
    (empty_repo / "app.py").write_text("value = 1\n", encoding="utf-8")
    run_git(empty_repo, "add", "app.py")
    run_git(empty_repo, "commit", "-m", "initial")
    (empty_repo / "CHANGELOG.md").write_text(_EMPTY_CHANGELOG, encoding="utf-8")
    target_tree = git.write_real_index_tree(empty_repo)

    weaver = ChangelogWeaver.create(empty_repo, CommitConfig(), target_tree)
    exclude = weaver.exclude_pathspecs() if weaver else []

    assert weaver is None
    assert exclude == []


def test_execute_compose_generates_group_changelogs_concurrently_and_weaves_per_group(
    empty_repo: Path,
    run_git: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every group's entries are generated in one parallel wave (each against the round's
    seeded chain, so none sees a sibling's new entry) and reconciled per commit: a repeat
    of a sibling's entry is dropped at weave time, a distinct one is kept."""
    snapshot, plan, config, args, base_state, weaver = _prepare_two_group_weave(empty_repo, run_git)
    started: list[str] = []
    release = asyncio.Event()

    async def fake_run_oneshot(config: CommitConfig, spec: api.OneShotSpec) -> SimpleNamespace:
        assert spec.operation == "synthesis"
        group = "alpha" if "alpha = 2" in spec.user_prompt else "beta"
        started.append(group)
        if len(started) == 2:
            release.set()
        await asyncio.wait_for(release.wait(), timeout=5)
        assert "Added alpha support" not in spec.user_prompt
        entries = ["Added alpha support"] if group == "alpha" else ["Added alpha support", "Added beta parsing"]
        summary = "added alpha support" if group == "alpha" else "fixed beta parsing"
        return SimpleNamespace(
            output={
                "commit": {"type": "feat" if group == "alpha" else "fix", "summary": summary, "details": []},
                "changelogs": [{"path": "CHANGELOG.md", "entries": {"Added": entries}, "revisions": []}],
            },
            text_content="",
        )

    monkeypatch.setattr(api, "run_oneshot", fake_run_oneshot)

    hashes = asyncio.run(compose.execute_compose(snapshot, plan, config, args, base_state, weaver))

    assert len(hashes) == 2 and sorted(started) == ["alpha", "beta"]
    assert run_git(empty_repo, "show", f"{hashes[0]}:a.py").stdout == "alpha = 2\n"
    assert run_git(empty_repo, "show", f"{hashes[0]}:b.py").stdout == "beta = 1\n"
    assert run_git(empty_repo, "show", f"{hashes[1]}:b.py").stdout == "beta = 2\n"
    assert run_git(empty_repo, "show", "-s", "--format=%s", hashes[0]).stdout.strip() == "feat: added alpha support"
    assert run_git(empty_repo, "show", "-s", "--format=%s", hashes[1]).stdout.strip() == "fix: fixed beta parsing"
    first = run_git(empty_repo, "show", f"{hashes[0]}:CHANGELOG.md").stdout
    final = run_git(empty_repo, "show", f"{hashes[1]}:CHANGELOG.md").stdout
    assert first.count("- Added alpha support\n") == 1 and "beta" not in first
    assert final.count("- Added alpha support\n") == 1  # the sibling's repeat was dropped at weave time
    assert final.count("- Added beta parsing\n") == 1
    assert (empty_repo / "CHANGELOG.md").read_text(encoding="utf-8") == final
    assert run_git(empty_repo, "diff", "--cached", "--", "CHANGELOG.md").stdout == ""


def test_shared_compose_keeps_explicit_summary_prompt_policy(
    empty_repo: Path,
    run_git: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot, plan, config, args, base_state, weaver = _prepare_two_group_weave(empty_repo, run_git)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    (prompt_dir / "summary.md").write_text(
        "custom summary policy\n<!-- USER -->\n{{ details }}",
        encoding="utf-8",
    )
    config.prompts_dir = str(prompt_dir)
    monkeypatch.setattr(compose.templates, "_PROMPTS_DIR", prompt_dir)
    summary_calls: list[str] = []

    async def fake_response(config: CommitConfig, spec: api.OneShotSpec) -> SimpleNamespace:
        if spec.operation == "synthesis":
            alpha = "alpha = 2" in spec.user_prompt
            return SimpleNamespace(
                output={
                    "commit": {
                        "type": "feat" if alpha else "fix",
                        "summary": "added alpha support" if alpha else "fixed beta parsing",
                        "details": ["Added alpha support."] if alpha else ["Fixed beta parsing."],
                    },
                    "changelogs": [{"path": "CHANGELOG.md", "entries": {}, "revisions": []}],
                },
                text_content="",
            )
        assert spec.operation == "summary" and spec.system_prompt == "custom summary policy"
        summary = (
            "added alpha support under the custom policy"
            if "alpha" in spec.user_prompt
            else "fixed beta parsing under the custom policy"
        )
        summary_calls.append(summary)
        return SimpleNamespace(output={"summary": summary}, text_content="")

    monkeypatch.setattr(api, "_run_oneshot_response", fake_response)
    hashes = asyncio.run(compose.execute_compose(snapshot, plan, config, args, base_state, weaver))

    assert len(summary_calls) == 2
    assert run_git(empty_repo, "show", "-s", "--format=%s", hashes[0]).stdout.strip() == (
        "feat: added alpha support under the custom policy"
    )
    assert run_git(empty_repo, "show", "-s", "--format=%s", hashes[1]).stdout.strip() == (
        "fix: fixed beta parsing under the custom policy"
    )


def test_execute_compose_seeds_and_protects_authored_changelog_entry(
    empty_repo: Path,
    run_git: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authored = "Added hand-written capability"
    snapshot, plan, config, args, base_state, weaver = _prepare_two_group_weave(
        empty_repo,
        run_git,
        authored_entry=authored,
    )
    calls = 0

    async def fake_run_oneshot(*args: object, **kwargs: object) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            output={"entries": {}},
            text_content=(
                f"<revise>\nOLD: - {authored}\nNEW:\n</revise>\n<exception>attempted authored drop</exception>"
            ),
        )

    monkeypatch.setattr(compose, "_prepare_group_messages", _prepared_two_group_messages)
    monkeypatch.setattr(compose.synthesis, "can_synthesize", lambda config: False)
    monkeypatch.setattr(api, "run_oneshot", fake_run_oneshot)

    hashes = asyncio.run(compose.execute_compose(snapshot, plan, config, args, base_state, weaver))

    assert len(hashes) == 2
    first = run_git(empty_repo, "show", f"{hashes[0]}:CHANGELOG.md").stdout
    final = run_git(empty_repo, "show", f"{hashes[1]}:CHANGELOG.md").stdout
    assert first.count(f"- {authored}") == 1
    assert final.count(f"- {authored}") == 1
    assert (empty_repo / "CHANGELOG.md").read_text(encoding="utf-8") == final
    assert run_git(empty_repo, "diff", "--cached", "--", "CHANGELOG.md").stdout == ""
    assert calls == 2


def test_changelog_weaver_seed_keeps_prior_round_head_content(
    empty_repo: Path,
    run_git: Callable[..., object],
) -> None:
    weaver, _, _ = _prepare_flush_guard(empty_repo, run_git)
    prior_content = _changelog("Added target capability", "Added prior-round capability")
    (empty_repo / "CHANGELOG.md").write_text(prior_content, encoding="utf-8")
    run_git(empty_repo, "add", "CHANGELOG.md")
    run_git(empty_repo, "commit", "-m", "prior round", "--", "CHANGELOG.md")

    with git.TempGitIndex(empty_repo) as index:
        git.read_tree_into_index(index.path, git.get_head_hash(empty_repo), empty_repo)
        weaver.seed_temp_index(empty_repo, index.path)
        seeded = git.run_git(
            ["show", ":CHANGELOG.md"],
            cwd=empty_repo,
            index_file=index.path,
        ).stdout

    assert seeded == prior_content
    assert weaver.boundaries[0].chain_content == prior_content


def test_changelog_weaver_flush_preserves_mid_run_index_staging(
    empty_repo: Path,
    run_git: Callable[..., object],
) -> None:
    weaver, _, _ = _prepare_flush_guard(empty_repo, run_git)
    user_staged = _changelog("Added user-staged capability")
    stage_changelog_blob("CHANGELOG.md", user_staged, empty_repo)

    weaver.flush(empty_repo)

    assert git.run_git(["show", ":CHANGELOG.md"], cwd=empty_repo).stdout == user_staged


def test_changelog_weaver_flush_preserves_mid_run_worktree_edit(
    empty_repo: Path,
    run_git: Callable[..., object],
) -> None:
    weaver, _, desired_content = _prepare_flush_guard(empty_repo, run_git)
    user_worktree = _changelog("Added user worktree capability")
    (empty_repo / "CHANGELOG.md").write_text(user_worktree, encoding="utf-8")

    weaver.flush(empty_repo)

    assert (empty_repo / "CHANGELOG.md").read_text(encoding="utf-8") == user_worktree
    assert git.run_git(["show", ":CHANGELOG.md"], cwd=empty_repo).stdout == desired_content


def test_run_compose_mode_rejects_changelog_only_changeset(
    empty_repo: Path,
    run_git: Callable[..., object],
) -> None:
    (empty_repo / "CHANGELOG.md").write_text(_EMPTY_CHANGELOG, encoding="utf-8")
    run_git(empty_repo, "add", "CHANGELOG.md")
    run_git(empty_repo, "commit", "-m", "initial")
    original_head = git.get_head_hash(empty_repo)
    (empty_repo / "CHANGELOG.md").write_text(
        _changelog("Added hand-authored capability"),
        encoding="utf-8",
    )
    run_git(empty_repo, "add", "CHANGELOG.md")

    with pytest.raises(NoChanges):
        asyncio.run(compose.run_compose_mode(_compose_args(empty_repo), CommitConfig()))

    assert git.get_head_hash(empty_repo) == original_head
    assert run_git(empty_repo, "diff", "--cached", "--name-only").stdout.split() == ["CHANGELOG.md"]


class _ChoiceJudge(Judge):
    """Answers choice questions from a hunk-id→(choice, probability) table, recording requests."""

    def __init__(self, table: dict[str, tuple[str, float]]) -> None:
        super().__init__(base_url="https://judge.test", model="fake", api_key="k")
        self.table = table
        self.requests: list[JudgmentRequest] = []

    async def judge_all(self, operation: str, requests: Sequence[JudgmentRequest]) -> list[Answers | None]:
        self.requests.extend(requests)
        out: list[Answers | None] = []
        for request in requests:
            answers: Answers = {}
            for hunk_id, question in request.questions.items():
                assert isinstance(question, Choice)
                choice, probability = self.table[hunk_id]
                rest = {label: (1 - probability) / max(1, len(question.criteria) - 1) for label in question.criteria}
                rest[choice] = probability
                answers[hunk_id] = ChoiceAnswer(choice, rest, probability)
            out.append(answers)
        return out


def _two_group_plan(snapshot) -> tuple[ComposeIntentGroup, ...]:
    file_ids = tuple(file.file_id for file in snapshot.files)
    return (
        ComposeIntentGroup("G1", "feat", "lib", file_ids, "renamed alpha"),
        ComposeIntentGroup("G2", "test", None, file_ids, "asserted in test_it", dependencies=("G1",)),
    )


def test_bind_with_judge_assigns_confident_choices_and_falls_back_for_the_rest() -> None:
    snapshot = _build_test_snapshot()
    plan = _two_group_plan(snapshot)
    judge = _ChoiceJudge({"F001-H001": ("G1", 0.95), "F001-H002": ("G2", 0.4), "F002-H001": ("G2", 0.9)})

    executable = asyncio.run(compose._bind_compose_plan(snapshot, plan, CommitConfig(), None, judge))

    by_group = {group.group_id: set(group.hunk_ids) for group in executable.groups}
    # F001-H002 was below the confidence floor: deterministic fallback picks the earliest group in order.
    assert by_group == {"G1": {"F001-H001", "F001-H002"}, "G2": {"F002-H001"}}
    assert [request.state["path"] for request in judge.requests] == ["src/lib.rs", "tests/lib.rs"]
    state = judge.requests[0].state
    assert "G1: feat(lib): renamed alpha" in state["planned_commits"]
    assert "### F001-H001" in state["diff"] and "+fn alpha_changed()" in state["diff"]
    question = judge.requests[0].questions["F001-H001"]
    assert isinstance(question, Choice) and set(question.criteria) == {"G1", "G2"}


def test_bind_with_judge_ignores_choices_outside_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = _build_test_snapshot()
    plan = _two_group_plan(snapshot)
    judge = _ChoiceJudge({"F001-H001": ("G1", 0.9), "F001-H002": ("G1", 0.9), "F002-H001": ("G1", 0.9)})
    monkeypatch.setattr(compose, "_request_binding", None)  # the model path must never run with a judge

    executable = asyncio.run(compose._bind_compose_plan(snapshot, plan, CommitConfig(), None, judge))

    assert {group.group_id for group in executable.groups} == {"G1"}
    assert set(executable.groups[0].hunk_ids) == {"F001-H001", "F001-H002", "F002-H001"}


def test_render_snapshot_summary_hides_mechanical_hunks_with_a_note() -> None:
    snapshot = _build_test_snapshot()
    judgments = HunkJudgments(frozenset({"F001-H002", "F002-H001"}), {"F001-H001": "feat"})
    summary = compose._render_snapshot_summary(snapshot, [], judgments)

    assert "- F001-H001 [feat] old:" in summary
    assert "F001-H002" not in summary
    assert "... 1 mechanical follow-through hunks not listed" in summary
    assert "all 1 hunks are mechanical follow-through" in summary


def test_group_patch_analysis_diff_prunes_mechanical_but_stageable_diff_is_intact() -> None:
    snapshot = _build_test_snapshot()
    group = ComposeExecutableGroup(
        group_id="G1",
        commit_type="feat",
        scope=None,
        file_ids=("F001",),
        hunk_ids=("F001-H001", "F001-H002"),
        rationale="renamed",
    )
    judgments = HunkJudgments(frozenset({"F001-H002"}), {"F001-H001": "refactor"})
    patch = create_executable_group_patch(snapshot, group, judgments)

    assert "+fn beta_changed()" in patch.diff and "[judged:" not in patch.diff
    assert "+fn beta_changed()" not in patch.analysis_diff
    assert "@@ -1,3 +1,3 @@ [judged: refactor]\n-fn alpha() {" in patch.analysis_diff
    assert MECHANICAL_MARKER in patch.analysis_diff
    assert create_executable_group_patch(snapshot, group).analysis_diff == patch.diff


def test_classify_hunks_applies_thresholds_and_all_mechanical_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = _build_test_snapshot()
    config = CommitConfig(judgment_api_key="k", mechanical_prune_min_tokens=0)
    judge = Judge(base_url="https://judge.test", model="fake", api_key="k")

    async def all_mechanical(_judge, refs, _config):
        return {ref.key: HunkVerdict(0.99, "refactor", 0.9) for _, hunks in refs for ref in hunks}

    async def mixed(_judge, refs, _config):
        return {
            "F001-H001": HunkVerdict(0.99, "refactor", 0.9),
            "F001-H002": HunkVerdict(0.1, "feat", 0.95),
            "F002-H001": HunkVerdict(0.5, "test", 0.4),
        }

    monkeypatch.setattr(compose, "judge_hunks", all_mechanical)
    assert asyncio.run(compose.classify_hunks(snapshot, judge, config)).mechanical == frozenset()
    monkeypatch.setattr(compose, "judge_hunks", mixed)
    judgments = asyncio.run(compose.classify_hunks(snapshot, judge, config))
    # Mechanical hunks carry no kind hint; low-confidence kinds are dropped.
    assert judgments == HunkJudgments(frozenset({"F001-H001"}), {"F001-H002": "feat"})
    assert not asyncio.run(compose.classify_hunks(snapshot, None, config))
    assert render_snapshot_diff(snapshot, HunkJudgments.EMPTY) == snapshot.diff
    pruned = render_snapshot_diff(snapshot, judgments)
    assert "+fn alpha_changed()" not in pruned
    assert "@@ -12,3 +12,3 @@ [judged: feat]\n-fn beta() {" in pruned
