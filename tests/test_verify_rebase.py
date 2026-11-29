"""Audit real rewritten Git objects without trusting the live worktree or range-diff display."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from lgit.verify_rebase import run_verify_rebase


def git(repo: Path, *args: str, check: bool = True) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True, text=True).stdout.rstrip("\n")


def write(repo: Path, path: str, data: str) -> None:
    (repo / path).write_text(data, encoding="utf-8")


def commit(repo: Path, subject: str, **files: str) -> str:
    for path, data in files.items():
        write(repo, path, data)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", subject, "--allow-empty")
    return git(repo, "rev-parse", "HEAD")


def audit(repo: Path, capsys: pytest.CaptureFixture[str], old: str, **options) -> tuple[int, dict]:
    code = run_verify_rebase(repo, old, json_output=True, **options)
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture(autouse=True)
def stable_author(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_AUTHOR_DATE", "@1000000000 +0000")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "@1000000000 +0000")


@pytest.mark.parametrize("native", [True, False], ids=["reflog", "tracking"])
def test_infer_clean_divergent_replay(repo: Path, capsys: pytest.CaptureFixture[str], native: bool) -> None:
    lines = [f"line {i}" for i in range(24)]
    base = commit(repo, "fixture", notes="\n".join(lines) + "\n")
    git(repo, "switch", "-qc", "upstream")
    onto = commit(repo, "upstream", notes="\n".join([*lines[:-1], "upstream tail"]) + "\n")
    git(repo, "switch", "-qc", "topic", base)
    old = commit(repo, "local", notes="\n".join(["local head", *lines[1:]]) + "\n")
    if native:
        git(repo, "rebase", "upstream")
    else:
        git(repo, "branch", "--set-upstream-to=upstream")
        git(repo, "reset", "--hard", onto)
        git(repo, "cherry-pick", old)
    code, result = audit(repo, capsys, old)
    assert code == 0, result
    assert result["onto"] == onto and result["old_base"] == base
    assert result["onto_source"] == ("matching rebase reflog" if native else "configured upstream")
    assert result["pairs"][0]["old"] == old
    assert git(repo, "show", "HEAD:notes").splitlines() == ["local head", *lines[1:-1], "upstream tail"]


def test_missing_intent_distinguishes_upstreamed_patch_from_loss(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-qc", "topic")
    duplicated = commit(repo, "upstreamed", shared="same\n")
    lost = commit(repo, "lost", local="retain me\n")
    git(repo, "switch", "-qc", "upstream", base)
    onto = commit(repo, "upstream added shared independently", shared="same\n", extra="upstream only\n")
    code, report = audit(repo, capsys, lost, onto=onto)
    assert code == 2
    assert {(i["kind"], i["old"]) for i in report["issues"]} == {
        ("skipped_upstream", duplicated),
        ("missing_commit", lost),
    }


def test_intermediate_clean_sibling_loss_is_not_hidden_by_equal_recovered_tip(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = commit(repo, "fixture", collision="base\n")
    git(repo, "switch", "-qc", "topic")
    first = commit(repo, "first intent", collision="local\n", sibling="keep me\n")
    old = commit(repo, "second intent", second="untouched local change\n")
    git(repo, "switch", "-qc", "destination", base)
    onto = commit(repo, "upstream", collision="upstream\n", carry="upstream-only\n")
    git(repo, "switch", "-qc", "rewritten")
    write(repo, "collision", "upstream + local\n")
    git(repo, "add", "collision")
    git(repo, "commit", "-qC", first)
    bad = git(repo, "rev-parse", "HEAD")
    git(repo, "cherry-pick", old)
    write(repo, "sibling", "keep me\n")
    git(repo, "add", "sibling")
    git(repo, "commit", "--amend", "-q", "--no-edit")
    code, report = audit(repo, capsys, old, onto=onto)
    assert code == 2
    by_kind = {(i["kind"], i["new"], tuple(i["paths"])) for i in report["issues"]}
    assert ("file_drift", bad, ("sibling",)) in by_kind
    assert ("conflict_resolution", bad, ("collision",)) in by_kind
    assert not any("carry" in i["paths"] for i in report["issues"])
    assert git(repo, "show", "HEAD:sibling") == "keep me"


def test_split_intent_is_reported_despite_identical_final_tree(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = git(repo, "rev-parse", "HEAD")
    old = commit(repo, "one logical change", alpha="a\n", beta="b\n")
    git(repo, "switch", "-qc", "split", base)
    commit(repo, "one logical change", alpha="a\n")
    extra = commit(repo, "unannounced split", beta="b\n")
    assert git(repo, "rev-parse", "HEAD^{tree}") == git(repo, "rev-parse", f"{old}^{{tree}}")
    code, report = audit(repo, capsys, old, onto=base)
    assert code == 2
    assert {i["kind"] for i in report["issues"]} == {"extra_commit", "file_drift"}
    assert any(n["kind"] == "possible_split_or_squash" and extra in n["detail"] for n in report["notes"])


def test_conflict_without_clean_drift_is_indeterminate(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = commit(repo, "fixture", shared="base\n")
    old = commit(repo, "local", shared="local\n")
    git(repo, "switch", "-qc", "upstream", base)
    onto = commit(repo, "upstream", shared="upstream\n")
    write(repo, "shared", "both intended edits\n")
    git(repo, "add", "shared")
    git(repo, "commit", "-qC", old)
    code, report = audit(repo, capsys, old, onto=onto)
    assert code == 2 and report["status"] == "indeterminate"
    assert [(i["kind"], i["paths"]) for i in report["issues"]] == [("conflict_resolution", ["shared"])]


@pytest.mark.parametrize("damage", [None, "order", "flatten"])
def test_merge_requires_actual_ordered_parents_even_with_equal_tree_count_and_subject(
    repo: Path, capsys: pytest.CaptureFixture[str], damage: str | None
) -> None:
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-qc", "side")
    side = commit(repo, "side", secondary="side patch\n")
    git(repo, "switch", "-qc", "topic", base)
    main = commit(repo, "first parent", primary="main patch\n")
    git(repo, "merge", "--no-ff", "-qm", "merge side", side)
    old = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-qc", "upstream", base)
    onto = commit(repo, "upstream", upstream="keep this\n")
    git(repo, "switch", "-q", "topic")
    git(repo, "rebase", "--rebase-merges", "upstream")
    correct = git(repo, "rev-parse", "HEAD")
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    first, second = git(repo, "show", "-s", "--format=%P", "HEAD").split()
    new = correct
    if damage == "order":
        new = git(repo, "commit-tree", tree, "-p", second, "-p", first, "-m", "merge side")
    elif damage == "flatten":
        git(repo, "switch", "--detach", "-q", onto)
        git(repo, "cherry-pick", main, side)
        new = git(repo, "commit-tree", tree, "-p", "HEAD", "-m", "merge side")
    code, report = audit(repo, capsys, old, new_tip=new, onto=onto)
    assert git(repo, "rev-parse", f"{new}^{{tree}}") == tree
    assert report["old_count"] == report["new_count"] == 3
    if damage:
        assert code == 2
        issue = next(i for i in report["issues"] if i["kind"] == "merge_parents")
        assert (issue["old"], issue["new"]) == (old, new)
    else:
        assert code == 0, report


def test_repeated_patches_and_empty_intent_are_not_collapsed(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-qc", "topic")
    commit(repo, "repeat", cycle="add the same patch\n")
    (repo / "cycle").unlink()
    commit(repo, "remove")
    commit(repo, "repeat", cycle="add the same patch\n")
    commit(repo, "empty intent")
    old = commit(repo, "empty intent")
    git(repo, "switch", "-qc", "upstream", base)
    onto = commit(repo, "destination", upstream="stay\n")
    git(repo, "switch", "-q", "topic")
    git(repo, "rebase", "--reapply-cherry-picks", "upstream")
    code, report = audit(repo, capsys, old, onto=onto)
    assert code == 0, report
    subjects = [p["subject"] for p in report["pairs"]]
    assert subjects.count("repeat") == subjects.count("empty intent") == 2
    code, report = audit(repo, capsys, old, new_tip="HEAD^", onto=onto)
    assert code == 2
    assert [(i["kind"], i["old"]) for i in report["issues"]] == [("missing_commit", old)]


def test_reorder_requires_both_checkpoint_content_and_exact_endpoint(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = git(repo, "rev-parse", "HEAD")
    a = commit(repo, "make A", one="one\n")
    old = commit(repo, "make B", two="two\n")
    git(repo, "switch", "-qc", "reordered", base)
    git(repo, "cherry-pick", old, a)
    code, report = audit(repo, capsys, old, onto=base, old_base=base)
    assert code == 0 and report["reordered"], report
    write(repo, "two", "unintentionally changed\n")
    git(repo, "add", "two")
    git(repo, "commit", "--amend", "-q", "--no-edit")
    code, report = audit(repo, capsys, old, onto=base)
    assert code == 2 and report["reordered"]
    assert {i["kind"] for i in report["issues"]} == {"file_drift", "endpoint_drift"}


@pytest.mark.parametrize("damage", [None, "category", "multiplicity", "prose"])
def test_changelog_conflict_allows_only_scoped_bullet_order(
    repo: Path, capsys: pytest.CaptureFixture[str], damage: str | None
) -> None:
    def document(added: str, fixed: str = "- Fixed entry\n", prose: str = "Release notes.") -> str:
        return f"# Changelog\n\n{prose}\n\n## [Unreleased]\n\n### Added\n\n{added}\n### Fixed\n\n{fixed}"

    path = "CHANGELOG.md"
    base = commit(repo, "base changelog", **{path: document("- Existing\n")})
    old = commit(repo, "document local behavior", **{path: document("- Existing\n- Local note\n")})
    git(repo, "switch", "-qc", "upstream", base)
    onto = commit(repo, "document upstream behavior", **{path: document("- Existing\n- Upstream note\n")})
    if damage == "category":
        rendered = document("- Existing\n- Upstream note\n", "- Fixed entry\n- Local note\n")
    elif damage == "multiplicity":
        rendered = document("- Existing\n- Local note\n- Upstream note\n- Local note\n")
    elif damage == "prose":
        rendered = document("- Existing\n- Local note\n- Upstream note\n", prose="Lost prose.")
    else:
        rendered = document("- Existing\n- Local note\n- Upstream note\n")
    write(repo, path, rendered)
    git(repo, "add", path)
    git(repo, "commit", "-qC", old)
    code, report = audit(repo, capsys, old, onto=onto)
    if damage:
        assert code == 2
        assert [(i["kind"], i["paths"]) for i in report["issues"]] == [("file_drift", [path])]
    else:
        assert code == 0, report
        assert [(i["kind"], i["paths"]) for i in report["notes"]] == [("changelog_bullet_order", [path])]


@pytest.mark.parametrize("drop_local", [False, True])
def test_audit_proves_distinct_table_keys_but_reports_omitted_row_edit(repo, capsys, drop_local):
    def document(local, upstream):
        return f"| Key | Value |\n| --- | --- |\n| `local` | {local} |\n| `upstream` | {upstream} |\n"

    base = commit(repo, "old actions", **{"actions.md": document("old", "old")})
    old = commit(repo, "update local action", **{"actions.md": document("new", "old")})
    git(repo, "switch", "-qc", "destination", base)
    onto = commit(repo, "update upstream action", **{"actions.md": document("old", "new")})
    write(repo, "actions.md", document("old" if drop_local else "new", "new"))
    git(repo, "add", "actions.md")
    git(repo, "commit", "--allow-empty", "-qC", old)
    code, report = audit(repo, capsys, old, onto=onto, old_base=base)
    if drop_local:
        assert code == 2 and any(i["kind"] == "file_drift" and i["paths"] == ["actions.md"] for i in report["issues"])
    else:
        assert code == 0 and report["status"] == "verified"


def test_ambiguous_boundaries_and_invalid_options_are_distinct(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = git(repo, "rev-parse", "HEAD")
    first = commit(repo, "first", one="one\n")
    git(repo, "switch", "--detach", "-q", base)
    second = commit(repo, "second", two="two\n")
    tree = git(repo, "rev-parse", f"{second}^{{tree}}")
    old = git(repo, "commit-tree", tree, "-p", first, "-p", second, "-m", "criss")
    new = git(repo, "commit-tree", tree, "-p", second, "-p", first, "-m", "cross")
    code, report = audit(repo, capsys, old, new_tip=new)
    assert code == 2 and "--onto" in report["issues"][0]["detail"]
    code, report = audit(repo, capsys, old, new_tip=new, onto=new)
    assert code == 2 and "--old-base" in report["issues"][0]["detail"]
    for options in ({"onto": "no-such-ref"}, {"onto": old, "new_tip": new}, {"old_base": new}, {"new_tip": "missing"}):
        code, report = audit(repo, capsys, old, **options)
        assert code == 1 and report["status"] == "error"
    code, report = audit(repo, capsys, "--all")
    assert code == 1 and "<old-tip>" in report["issues"][0]["detail"]


def test_read_only_during_live_conflict_even_with_git_drivers(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    original = commit(repo, "fixture", conflict="base\n", **{".gitattributes": "*.txt diff=verifybomb\n"})
    git(repo, "switch", "-qc", "topic")
    old = commit(repo, "retained patch", **{"retained.txt": "local\n"})
    git(repo, "switch", "-qc", "audited-onto", original)
    onto = commit(repo, "destination", upstream="stay\n")
    git(repo, "cherry-pick", old)
    new = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-qc", "right", original)
    commit(repo, "right", conflict="right edits\n")
    git(repo, "switch", "-qc", "left", original)
    commit(repo, "left", conflict="left edits\n")
    git(repo, "-c", "rerere.enabled=false", "rebase", "right", check=False)
    assert git(repo, "ls-files", "-u")
    write(repo, "staged", "staged contents\n")
    git(repo, "add", "staged")
    write(repo, "staged", "unstaged contents\n")
    write(repo, "untracked", "user-owned bytes\n")
    git(repo, "config", "diff.external", "touch .diff-ran")
    git(repo, "config", "diff.verifybomb.command", "touch .diff-ran")
    git(repo, "config", "diff.verifybomb.textconv", "touch .textconv-ran")

    def snapshot() -> dict[Path, bytes]:
        return {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}

    before = snapshot()
    code, report = audit(repo, capsys, old, new_tip=new, onto=onto, old_base=original)
    assert code == 0, report
    assert snapshot() == before
