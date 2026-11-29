from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from lgit import cli, git


def test_reserved_commands_still_work_as_commit_message_context() -> None:
    for command in ("resolve", "verify-rebase"):
        assert cli.parse_args(["--", command, "the", "issue"]).context == [command, "the", "issue"]
    assert cli.parse_args(["resolve", "--", "-my file"]).paths == ["-my file"]


@pytest.mark.skipif(os.name != "posix", reason="standalone resolver needs a POSIX checkout")
def test_resolve_cli_previews_then_stages_only_the_selected_conflict(repo: Path, tmp_path: Path, capsys) -> None:
    def run(*args: str) -> str:
        return git.run_git(args, cwd=repo).stdout.strip()

    head = run("symbolic-ref", "--short", "HEAD")
    run("config", "--local", "core.autocrlf", "input")
    (repo / ".gitattributes").write_bytes(b"* text=auto eol=lf\n")
    run("add", ".gitattributes")
    prefix = "# Changelog\n\n## [Unreleased]\n\n### Added\n\n"
    notes = repo / "CHANGELOG.md"
    notes.write_text(prefix + "- Base feature.\n")
    run("add", "CHANGELOG.md")
    run("commit", "-qm", "base notes")
    run("switch", "-qc", "topic")
    notes.write_text(prefix + "- Incoming feature.\n- Base feature.\n")
    run("commit", "-qam", "added incoming feature")
    incoming = run("rev-parse", "HEAD")
    run("switch", "-q", head)
    notes.write_text(prefix + "- Current feature.\n- Base feature.\n")
    run("commit", "-qam", "added current feature")
    original = run("rev-parse", "HEAD")
    assert git.run_git(["merge", "--no-edit", "topic"], cwd=repo, check=False).returncode == 1
    (repo / "app.py").write_text("# staged separately\n")
    run("add", "app.py")
    (repo / "app.py").write_text("# not staged\n")
    snapshot = (repo / ".git/index").read_bytes(), notes.read_bytes()
    config = tmp_path / "test.toml"
    config.write_text('api_key = "!false"\n')
    args = ["resolve", "--dir", str(repo), "--config", str(config)]
    assert cli.main([*args, "--dry-run", "CHANGELOG.md"]) == 0
    preview = capsys.readouterr().out
    assert all(term in preview for term in ("CHANGELOG.md", "Current feature.", "Incoming feature."))
    assert ((repo / ".git/index").read_bytes(), notes.read_bytes()) == snapshot
    assert cli.main([*args, "CHANGELOG.md"]) == 0
    assert not run("ls-files", "-u")
    assert run("rev-parse", "HEAD") == original and run("rev-parse", "MERGE_HEAD") == incoming
    for bullet in ("- Base feature.", "- Current feature.", "- Incoming feature."):
        assert run("show", ":CHANGELOG.md").splitlines().count(bullet) == 1
    assert run("show", ":app.py") == "# staged separately"
    assert (repo / "app.py").read_text() == "# not staged\n"


def test_verify_rebase_cli_reads_objects_not_dirty_checkout_or_model_config(
    repo: Path, tmp_path: Path, monkeypatch, capsys
) -> None:
    def run(*args: str) -> str:
        return git.run_git(args, cwd=repo).stdout.strip()

    base = run("rev-parse", "HEAD")
    (repo / "feature").write_text("feature\n")
    run("add", "feature")
    run("commit", "-qm", "added local feature")
    tip = run("rev-parse", "HEAD")
    (repo / "feature").write_text("in the index\n")
    run("add", "feature")
    (repo / "feature").write_text("not staged\n")
    snapshot = (repo / ".git/index").read_bytes()
    bad_config = tmp_path / "config.toml"
    bad_config.write_text("this is not TOML")
    monkeypatch.setenv("LLM_GIT_CONFIG", str(bad_config))
    assert cli.main(["verify-rebase", tip, "--onto", base, "--old-base", base, "--json", "--dir", str(repo)]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["status"] == "verified" and audit["old_tip"] == audit["new_tip"] == tip
    assert (repo / ".git/index").read_bytes() == snapshot
    assert (repo / "feature").read_text() == "not staged\n"
