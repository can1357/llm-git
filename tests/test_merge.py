from __future__ import annotations

import os
import subprocess
from pathlib import Path

import httpx
import pytest
from lgit import cli, merge
from lgit.merge import PullRequest, parse_github_remote_url


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=check)


def commit_all(repo: Path, subject: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", subject)
    return git(repo, "rev-parse", "HEAD").stdout.strip()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("git@github.com:can1357/llm-git.git", ("can1357", "llm-git")),
        ("ssh://git@github.com/can1357/llm-git.git", ("can1357", "llm-git")),
        ("https://github.com/can1357/llm-git", ("can1357", "llm-git")),
        ("https://token@github.com/can1357/llm-git.git", ("can1357", "llm-git")),
        ("git@gitlab.com:can1357/llm-git.git", None),
        ("/tmp/llm-git.git", None),
        ("https://github.com/only-owner", None),
    ],
)
def test_parse_github_remote_url(url: str, expected: tuple[str, str] | None) -> None:
    assert parse_github_remote_url(url) == expected


def test_parse_github_remote_url_accepts_configured_enterprise_host(monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_API_URL", "https://ghe.example/api/v3")
    assert parse_github_remote_url("git@ghe.example:can1357/llm-git.git") == ("can1357", "llm-git")


def test_pull_request_merge_message() -> None:
    pr = PullRequest(
        number=1251,
        title="fix(archive): bounded names inherited from global tar headers",
        author="author",
    )
    assert pr.merge_message == "Merge #1251: fix(archive): bounded names inherited from global tar headers (@author)"
    assert PullRequest(number=7, title="line one\n  line two").merge_message == "Merge #7: line one line two"


def test_find_associated_pr_returns_exact_commit_match_without_branch_lookup(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "git@github.com:can1357/llm-git.git")
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "topic commit")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith(f"/commits/{sha}/pulls"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 1200,
                        "title": "older open change",
                        "user": {"login": "someone"},
                        "state": "open",
                        "head": {"ref": "other", "sha": "deadbeef"},
                        "updated_at": "2026-12-01T00:00:00Z",
                    },
                    {
                        "number": 1251,
                        "title": "fix(archive): bounded names inherited from global tar headers",
                        "body": "bounds inherited names",
                        "user": {"login": "author"},
                        "state": "closed",
                        "merged_at": "2026-01-01T00:00:00Z",
                        "head": {"ref": "topic", "sha": sha},
                        "updated_at": "2026-01-01T00:00:00Z",
                    },
                ],
            )
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: "secret-token")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "topic", sha, client=client)

    assert pr is not None and pr.number == 1251
    assert pr.merge_message == "Merge #1251: fix(archive): bounded names inherited from global tar headers (@author)"
    assert any(request.headers["Authorization"] == "Bearer secret-token" for request in requests)
    assert len(requests) == 1


def test_find_associated_pr_falls_back_to_branch_when_commit_is_unpushed(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/can1357/llm-git.git")
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "local topic commit")

    def handler(request: httpx.Request) -> httpx.Response:
        if "/commits/" in request.url.path:
            return httpx.Response(422, json={"message": "No commit found"})
        if request.url.path.endswith("/pulls"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 88,
                        "title": "feat: branch fallback",
                        "user": {"login": "branch-author"},
                        "state": "open",
                        "head": {"ref": "topic", "sha": "pushed"},
                        "updated_at": "2026-02-01T00:00:00Z",
                    }
                ],
            )
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "topic", sha, client=client)

    assert pr is not None
    assert pr.merge_message == "Merge #88: feat: branch fallback (@branch-author)"


def test_merge_uses_pr_message_and_forces_merge_commit(repo: Path, monkeypatch) -> None:
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    topic = commit_all(repo, "topic change")
    git(repo, "switch", "-q", base)
    monkeypatch.setattr(
        merge,
        "find_associated_pr",
        lambda work, target, commit: PullRequest(
            number=1251,
            title="fix(archive): bounded names inherited from global tar headers",
            author="author",
        ),
    )

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 0

    parents = git(repo, "rev-list", "--parents", "-n", "1", "HEAD").stdout.split()
    assert len(parents) == 3
    assert parents[2] == topic
    assert (
        git(repo, "log", "-1", "--format=%s").stdout.strip()
        == "Merge #1251: fix(archive): bounded names inherited from global tar headers (@author)"
    )
    assert (repo / "feature.txt").read_text() == "topic\n"
    assert git(repo, "status", "--porcelain").stdout == ""


def test_merge_without_pr_uses_git_default_message_and_skips_when_current(repo: Path) -> None:
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    commit_all(repo, "topic change")
    git(repo, "switch", "-q", base)

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 0
    assert git(repo, "log", "-1", "--format=%s").stdout.strip() == "Merge branch 'topic'"
    head = git(repo, "rev-parse", "HEAD").stdout.strip()

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 0
    assert git(repo, "rev-parse", "HEAD").stdout.strip() == head


def test_merge_falls_back_when_pr_lookup_fails(repo: Path, monkeypatch, capsys) -> None:
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    commit_all(repo, "topic change")
    git(repo, "switch", "-q", base)

    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(merge, "find_associated_pr", unavailable)

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 0
    captured = capsys.readouterr()
    assert "merging without PR metadata" in captured.err
    assert git(repo, "log", "-1", "--format=%s").stdout.strip() == "Merge branch 'topic'"


@pytest.mark.skipif(os.name != "posix", reason="automatic conflict resolution requires POSIX")
def test_merge_auto_resolves_conflicts_and_commits(repo: Path, monkeypatch, capsys) -> None:
    async def unexpected(*args, **kwargs):
        raise AssertionError("deterministic merge resolution must not call an LLM")

    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected)
    notes = repo / "CHANGELOG.md"
    notes.write_text("# Changelog\n\n## [Unreleased]\n\n### Added\n\n- Base feature.\n")
    commit_all(repo, "base changelog")
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    notes.write_text(notes.read_text().replace("- Base", "- Incoming feature.\n- Base"))
    incoming = commit_all(repo, "added incoming feature")
    git(repo, "switch", "-q", base)
    notes.write_text(notes.read_text().replace("- Base", "- Current feature.\n- Base"))
    commit_all(repo, "added current feature")
    pr = PullRequest(
        number=1251,
        title="fix(archive): bounded names inherited from global tar headers",
        author="author",
    )
    monkeypatch.setattr(merge, "find_associated_pr", lambda work, target, commit: pr)

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 0

    result = notes.read_text()
    for bullet in ("- Base feature.", "- Current feature.", "- Incoming feature."):
        assert result.count(bullet) == 1
    parents = git(repo, "rev-list", "--parents", "-n", "1", "HEAD").stdout.split()
    assert len(parents) == 3 and parents[2] == incoming
    assert git(repo, "status", "--porcelain").stdout == ""
    assert git(repo, "log", "-1", "--format=%B").stdout.strip() == pr.merge_message
    assert "Git operation was not continued" not in capsys.readouterr().out


@pytest.mark.skipif(os.name != "posix", reason="automatic conflict resolution requires POSIX")
def test_merge_leaves_unresolvable_conflict_in_progress(repo: Path, monkeypatch, capsys) -> None:
    async def unresolved(stop, conflicts, config, *, intent, require_current=None):
        return [], "needs manual context"

    monkeypatch.setattr("lgit.resolve.worker_resolutions", unresolved)
    (repo / "app.py").write_text("base\n")
    commit_all(repo, "base app")
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "app.py").write_text("incoming\n")
    commit_all(repo, "incoming app")
    git(repo, "switch", "-q", base)
    (repo / "app.py").write_text("current\n")
    head = commit_all(repo, "current app")

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 2

    assert git(repo, "rev-parse", "HEAD").stdout.strip() == head
    assert git(repo, "rev-parse", "--verify", "MERGE_HEAD", check=False).returncode == 0
    assert git(repo, "ls-files", "-u").stdout.strip()
    output = capsys.readouterr().out
    assert "Merge left in progress" in output
    assert "git commit --no-edit --cleanup=strip" in output


def test_find_associated_pr_ignores_stale_closed_branch_pr(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/can1357/llm-git.git")
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "local topic commit")

    def handler(request: httpx.Request) -> httpx.Response:
        if "/commits/" in request.url.path:
            return httpx.Response(422, json={"message": "No commit found"})
        if request.url.path.endswith("/pulls"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 42,
                        "title": "old work",
                        "user": {"login": "old-author"},
                        "state": "closed",
                        "merged_at": "2025-01-01T00:00:00Z",
                        "head": {"ref": "topic", "sha": "old-sha"},
                        "updated_at": "2025-01-01T00:00:00Z",
                    }
                ],
            )
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "topic", sha, client=client)

    assert pr is None


def test_find_associated_pr_uses_direct_branch_remote_owner(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/base/llm-git.git")
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "local topic commit")
    git(repo, "config", "branch.topic.remote", "https://github.com/contributor/llm-git.git")
    git(repo, "config", "branch.topic.merge", "refs/heads/topic")
    seen_heads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/commits/" in request.url.path:
            return httpx.Response(422, json={"message": "No commit found"})
        if request.url.path.endswith("/pulls"):
            head = request.url.params["head"]
            seen_heads.append(head)
            if head == "contributor:topic":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "number": 77,
                            "title": "fix: fork branch",
                            "user": {"login": "contributor"},
                            "state": "open",
                            "head": {"ref": "topic", "sha": "pushed-sha"},
                            "updated_at": "2026-02-01T00:00:00Z",
                        }
                    ],
                )
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "topic", sha, client=client)

    assert pr is not None and pr.number == 77
    assert seen_heads == ["base:topic", "contributor:topic"]


def test_find_associated_pr_queries_tracked_upstream_branch_name(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/can1357/llm-git.git")
    git(repo, "switch", "-qc", "local-topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "local topic commit")
    git(repo, "config", "branch.local-topic.remote", "origin")
    git(repo, "config", "branch.local-topic.merge", "refs/heads/topic")
    seen_heads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/commits/" in request.url.path:
            return httpx.Response(422, json={"message": "No commit found"})
        if request.url.path.endswith("/pulls"):
            head = request.url.params["head"]
            seen_heads.append(head)
            if head == "can1357:topic":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "number": 88,
                            "title": "feat: renamed tracking branch",
                            "user": {"login": "branch-author"},
                            "state": "open",
                            "head": {"ref": "topic", "sha": "pushed-sha"},
                            "updated_at": "2026-02-01T00:00:00Z",
                        }
                    ],
                )
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "local-topic", sha, client=client)

    assert pr is not None and pr.number == 88
    assert seen_heads == ["can1357:local-topic", "can1357:topic"]


def test_find_associated_pr_uses_tracked_pull_ref(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/can1357/llm-git.git")
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "local topic commit")
    git(repo, "config", "branch.topic.remote", "origin")
    git(repo, "config", "branch.topic.merge", "refs/pull/1251/head")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/pulls/1251"):
            return httpx.Response(
                200,
                json={
                    "number": 1251,
                    "title": "fix: tracked pull ref",
                    "user": {"login": "author"},
                    "state": "open",
                    "head": {"ref": "topic", "sha": "pushed-sha"},
                    "updated_at": "2026-02-01T00:00:00Z",
                },
            )
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "topic", sha, client=client)

    assert pr is not None and pr.number == 1251
    assert len(seen) == 1 and seen[0].endswith("/pulls/1251")


@pytest.mark.parametrize(
    "origin_url",
    ["https://gitlab.com/me/llm-git.git", "https://github.com/me/llm-git.git"],
)
def test_find_associated_pr_prefers_upstream_remote(repo: Path, monkeypatch, origin_url: str) -> None:
    git(repo, "remote", "add", "origin", origin_url)
    git(repo, "remote", "add", "upstream", "https://github.com/canonical/llm-git.git")
    (repo / "feature.txt").write_text("feature\n")
    sha = commit_all(repo, "feature")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == f"/repos/canonical/llm-git/commits/{sha}/pulls":
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 501,
                        "title": "feat: canonical pull",
                        "user": {"login": "author"},
                        "state": "open",
                        "head": {"ref": "feature", "sha": sha},
                        "updated_at": "2026-02-01T00:00:00Z",
                    }
                ],
            )
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "HEAD", sha, client=client)

    assert pr is not None and pr.number == 501
    assert seen == [f"/repos/canonical/llm-git/commits/{sha}/pulls"]


def test_github_token_uses_remote_host_and_utf8(monkeypatch) -> None:
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    calls: list[tuple[list[str], dict[str, object]]] = []

    class Result:
        returncode = 0
        stdout = "tok\n"
        stderr = ""

    def fake_run(cmd: list[str], **kwargs: object) -> Result:
        calls.append((cmd, kwargs))
        return Result()

    monkeypatch.setattr(merge.shutil, "which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(merge.subprocess, "run", fake_run)

    assert merge._github_token("ghe.example") == "tok"
    assert calls[0][0] == ["/usr/bin/gh", "auth", "token", "--hostname", "ghe.example"]
    assert calls[0][1]["encoding"] == "utf-8"
    assert calls[0][1]["errors"] == "replace"


def test_github_token_env_variables_are_host_scoped(monkeypatch) -> None:
    monkeypatch.setenv("GH_ENTERPRISE_TOKEN", "enterprise-token")
    monkeypatch.setenv("GH_TOKEN", "public-token")

    assert merge._github_token("ghe.example") == "enterprise-token"
    assert merge._github_token("github.com") == "public-token"


def test_api_base_is_host_scoped(monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_API_URL", "https://ghe.example/api/v3")

    assert merge._api_base_for("github.com") == "https://api.github.com"
    assert merge._api_base_for("ghe.example") == "https://ghe.example/api/v3"
    assert merge._api_base_for("other.example") is None


@pytest.mark.skipif(os.name != "posix", reason="paused rebase setup requires POSIX")
def test_merge_rejects_paused_rebase(repo: Path, capsys) -> None:
    (repo / "app.py").write_text("base\n")
    commit_all(repo, "base app")
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "app.py").write_text("incoming\n")
    commit_all(repo, "incoming app")
    git(repo, "switch", "-q", base)
    (repo / "app.py").write_text("current\n")
    head = commit_all(repo, "current app")
    stopped = git(repo, "rebase", "topic", check=False)
    assert stopped.returncode != 0
    assert (repo / ".git/rebase-merge").is_dir()

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 1

    assert "rebase is already in progress" in capsys.readouterr().err
    assert git(repo, "rev-parse", f"refs/heads/{base}").stdout.strip() == head
    assert git(repo, "rev-parse", "--verify", "MERGE_HEAD", check=False).returncode != 0


@pytest.mark.skipif(os.name != "posix", reason="stash conflict setup requires POSIX")
def test_merge_rejects_existing_unmerged_index(repo: Path, capsys) -> None:
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    commit_all(repo, "topic change")
    git(repo, "switch", "-q", base)
    (repo / "app.py").write_text("stashed\n")
    assert git(repo, "stash", "push", "-qm", "pending").returncode == 0
    (repo / "app.py").write_text("current\n")
    head = commit_all(repo, "current app")
    stopped = git(repo, "stash", "pop", check=False)
    assert stopped.returncode != 0
    assert git(repo, "ls-files", "-u").stdout.strip()

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 1

    assert "unresolved conflicts" in capsys.readouterr().err
    assert git(repo, "rev-parse", "HEAD").stdout.strip() == head
    assert git(repo, "rev-parse", "--verify", "MERGE_HEAD", check=False).returncode != 0


def test_merge_rejects_unknown_target(repo: Path, capsys) -> None:
    assert cli.main(["merge", "does-not-exist", "--dir", str(repo)]) == 1
    assert "unknown revision" in capsys.readouterr().err


@pytest.mark.skipif(os.name != "posix", reason="hook scripts require POSIX")
def test_merge_commit_failure_keeps_merge_in_progress(repo: Path, capsys) -> None:
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    commit_all(repo, "topic change")
    git(repo, "switch", "-q", base)
    hook = repo / ".git/hooks/pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    head = git(repo, "rev-parse", "HEAD").stdout.strip()

    assert cli.main(["merge", "topic", "--dir", str(repo)]) == 1

    err = capsys.readouterr().err
    assert "committing the merge failed" in err
    assert "conflicts resolved" not in err
    assert git(repo, "rev-parse", "HEAD").stdout.strip() == head
    assert git(repo, "rev-parse", "--verify", "MERGE_HEAD", check=False).returncode == 0


def test_merge_resolves_unique_remote_tracking_branch_without_remote_prefix(repo: Path) -> None:
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "farm/abc/topic")
    (repo / "feature.txt").write_text("topic\n")
    topic = commit_all(repo, "topic change")
    git(repo, "switch", "-q", base)
    git(repo, "branch", "-D", "farm/abc/topic")
    git(repo, "remote", "add", "origin", "/no/such/remote")
    git(repo, "update-ref", "refs/remotes/origin/farm/abc/topic", topic)

    assert cli.main(["merge", "farm/abc/topic", "--dir", str(repo)]) == 0

    parents = git(repo, "rev-list", "--parents", "-n", "1", "HEAD").stdout.split()
    assert len(parents) == 3 and parents[2] == topic
    assert (repo / "feature.txt").read_text() == "topic\n"


def test_merge_rejects_ambiguous_remote_tracking_branch(repo: Path, capsys) -> None:
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "farm/abc/topic")
    (repo / "feature.txt").write_text("topic\n")
    topic = commit_all(repo, "topic change")
    git(repo, "switch", "-q", base)
    git(repo, "branch", "-D", "farm/abc/topic")
    git(repo, "remote", "add", "origin", "/no/such/remote")
    git(repo, "remote", "add", "upstream", "/no/such/upstream")
    git(repo, "update-ref", "refs/remotes/origin/farm/abc/topic", topic)
    git(repo, "update-ref", "refs/remotes/upstream/farm/abc/topic", topic)
    head = git(repo, "rev-parse", "HEAD").stdout.strip()

    assert cli.main(["merge", "farm/abc/topic", "--dir", str(repo)]) == 1

    err = capsys.readouterr().err
    assert "ambiguous remote revision" in err
    assert "origin/farm/abc/topic" in err and "upstream/farm/abc/topic" in err
    assert git(repo, "rev-parse", "HEAD").stdout.strip() == head


def test_find_associated_pr_queries_remote_tracking_branch(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/can1357/llm-git.git")
    git(repo, "switch", "-qc", "farm/topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "local topic commit")
    git(repo, "update-ref", "refs/remotes/origin/farm/topic", sha)
    seen_heads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/commits/" in request.url.path:
            return httpx.Response(422, json={"message": "No commit found"})
        if request.url.path.endswith("/pulls"):
            head = request.url.params["head"]
            seen_heads.append(head)
            if head == "can1357:farm/topic":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "number": 91,
                            "title": "fix: remote tracking branch",
                            "user": {"login": "branch-author"},
                            "state": "open",
                            "head": {"ref": "farm/topic", "sha": "pushed-sha"},
                            "updated_at": "2026-02-01T00:00:00Z",
                        }
                    ],
                )
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "refs/remotes/origin/farm/topic", sha, client=client)

    assert pr is not None and pr.number == 91
    assert seen_heads == ["can1357:farm/topic"]


def test_find_associated_pr_uses_destination_remote_for_fork_target(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/org/repo.git")
    git(repo, "remote", "add", "alice", "https://github.com/alice/repo.git")
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "topic commit")
    git(repo, "switch", "-q", base)
    git(repo, "branch", "-D", "topic")
    git(repo, "update-ref", "refs/remotes/alice/topic", sha)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == f"/repos/org/repo/commits/{sha}/pulls":
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 300,
                        "title": "fix: fork target",
                        "user": {"login": "alice"},
                        "state": "open",
                        "head": {"ref": "topic", "sha": sha},
                        "updated_at": "2026-02-01T00:00:00Z",
                    }
                ],
            )
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "refs/remotes/alice/topic", sha, client=client)

    assert pr is not None and pr.number == 300
    assert seen == [f"/repos/org/repo/commits/{sha}/pulls"]


def test_find_associated_pr_uses_destination_remote_for_local_branch_tracking_fork(repo: Path, monkeypatch) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/org/repo.git")
    git(repo, "remote", "add", "alice", "https://github.com/alice/repo.git")
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "topic")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "topic commit")
    git(repo, "config", "branch.topic.remote", "alice")
    git(repo, "config", "branch.topic.merge", "refs/heads/topic")
    git(repo, "switch", "-q", base)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == f"/repos/org/repo/commits/{sha}/pulls":
            return httpx.Response(422, json={"message": "No commit found"})
        if request.url.path == "/repos/org/repo/pulls":
            head = request.url.params["head"]
            if head == "alice:topic":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "number": 301,
                            "title": "fix: local tracking fork",
                            "user": {"login": "alice"},
                            "state": "open",
                            "head": {"ref": "topic", "sha": "pushed-sha"},
                            "updated_at": "2026-02-01T00:00:00Z",
                        }
                    ],
                )
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "topic", sha, client=client)

    assert pr is not None and pr.number == 301
    assert seen == [f"/repos/org/repo/commits/{sha}/pulls", "/repos/org/repo/pulls", "/repos/org/repo/pulls"]


@pytest.mark.parametrize("remote", ["origin", "."])
def test_find_associated_pr_skips_tracked_base_branch_candidate(repo: Path, monkeypatch, remote: str) -> None:
    git(repo, "remote", "add", "origin", "https://github.com/can1357/llm-git.git")
    base = git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    git(repo, "switch", "-qc", "my-fix")
    (repo / "feature.txt").write_text("topic\n")
    sha = commit_all(repo, "topic commit")
    git(repo, "config", "branch.my-fix.remote", remote)
    git(repo, "config", "branch.my-fix.merge", f"refs/heads/{base}")
    git(repo, "switch", "-q", base)
    seen_heads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/commits/" in request.url.path:
            return httpx.Response(422, json={"message": "No commit found"})
        if request.url.path.endswith("/pulls"):
            head = request.url.params["head"]
            seen_heads.append(head)
            if head == f"can1357:{base}":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "number": 999,
                            "title": "wrong base PR",
                            "user": {"login": "someone"},
                            "state": "open",
                            "head": {"ref": base, "sha": "other"},
                            "updated_at": "2026-02-01T00:00:00Z",
                        }
                    ],
                )
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected request: {request.url}")

    monkeypatch.setattr(merge, "_github_token", lambda host: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr = merge.find_associated_pr(repo, "my-fix", sha, client=client)

    assert pr is None
    assert seen_heads == ["can1357:my-fix"]


def test_github_token_prefers_gh_for_enterprise_before_generic_env(monkeypatch) -> None:
    monkeypatch.setenv("GH_TOKEN", "public-token")
    monkeypatch.delenv("GH_ENTERPRISE_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_ENTERPRISE_TOKEN", raising=False)
    calls: list[list[str]] = []

    class Result:
        returncode = 0
        stdout = "enterprise-gh-token\n"
        stderr = ""

    def fake_run(cmd: list[str], **kwargs: object) -> Result:
        calls.append(cmd)
        return Result()

    monkeypatch.setattr(merge.shutil, "which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(merge.subprocess, "run", fake_run)

    assert merge._github_token("ghe.example") == "enterprise-gh-token"
    assert calls == [["/usr/bin/gh", "auth", "token", "--hostname", "ghe.example"]]
