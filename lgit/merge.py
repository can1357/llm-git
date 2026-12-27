"""Merge a branch or commit into the current checkout, using its GitHub pull request metadata."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from . import git, style
from .config import CommitConfig
from .errors import GitError, LgitError
from .rebase_conflicts import unmerged
from .rebase_workspace_git import guard_git_environment
from .resolve import run_resolve

_GITHUB_HOSTS = {"github.com", "www.github.com"}
_SCP_REMOTE = re.compile(r"^(?:[^@/]+@)?(?P<host>[^/:]+):(?P<path>.+)$")
_PULL_REF = re.compile(r"^refs/pull/(\d+)/head$")
_ACTIVE_MARKERS = (
    ("MERGE_HEAD", "a merge"),
    ("CHERRY_PICK_HEAD", "a cherry-pick"),
    ("REVERT_HEAD", "a revert"),
    ("rebase-merge", "a rebase"),
    ("rebase-apply", "a rebase or am session"),
    ("sequencer", "a cherry-pick or revert sequence"),
)


@dataclass(frozen=True, slots=True)
class PullRequest:
    """GitHub pull request metadata used to describe a merge commit."""

    number: int
    title: str
    author: str | None = None
    body: str = ""
    state: str = ""
    merged: bool = False
    head_ref: str = ""
    head_sha: str = ""
    merge_commit_sha: str | None = None
    updated_at: str = ""

    @property
    def merge_message(self) -> str:
        """Return ``Merge #N: title (@author)`` with the title collapsed to one line."""
        title = " ".join(self.title.split())
        author = f" (@{self.author})" if self.author else ""
        return f"Merge #{self.number}: {title}{author}"


@dataclass(frozen=True, slots=True)
class _GitHubRepo:
    host: str
    owner: str
    repo: str
    api_base: str


def _api_base_for(host: str) -> str | None:
    configured = os.environ.get("GITHUB_API_URL", "").strip().rstrip("/")
    if host in _GITHUB_HOSTS:
        if configured:
            configured_host = (urlparse(configured).hostname or "").lower()
            if configured_host in {"api.github.com", "github.com"}:
                return configured
        return "https://api.github.com"
    if configured and (urlparse(configured).hostname or "").lower() == host:
        return configured
    return None


def _parse_github_remote(url: str) -> tuple[str, str, str] | None:
    raw = url.strip()
    if not raw:
        return None
    if "://" in raw:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        path = parsed.path
    else:
        match = _SCP_REMOTE.match(raw)
        if match is None:
            return None
        host = match.group("host").lower()
        path = match.group("path")
    if host == "www.github.com":
        host = "github.com"
    if not host or _api_base_for(host) is None:
        return None
    parts = [part for part in path.strip("/").split("/") if part]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    return (host, owner, repo) if owner and repo else None


def parse_github_remote_url(url: str) -> tuple[str, str] | None:
    """Extract ``(owner, repo)`` from a GitHub remote URL, or return ``None`` for other hosts."""
    parsed = _parse_github_remote(url)
    return (parsed[1], parsed[2]) if parsed is not None else None


def _env_token(names: Sequence[str]) -> str | None:
    for name in names:
        if value := os.environ.get(name, "").strip():
            return value
    return None


def _github_token(host: str) -> str | None:
    github_host = host in _GITHUB_HOSTS
    if github_host:
        if token := _env_token(("GH_TOKEN", "GITHUB_TOKEN")):
            return token
    elif token := _env_token(("GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN")):
        return token
    gh = shutil.which("gh")
    if gh is not None:
        gh_host = "github.com" if github_host else host
        try:
            result = subprocess.run(
                [gh, "auth", "token", "--hostname", gh_host],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
        except OSError, subprocess.SubprocessError:
            result = None
        if result is not None:
            token = result.stdout.strip()
            if result.returncode == 0 and token:
                return token
    if github_host:
        return None
    return _env_token(("GH_TOKEN", "GITHUB_TOKEN"))


def _get_json(client: httpx.Client, url: str, params: dict[str, str | int], token: str | None) -> object:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = client.get(url, params=params, headers=headers)
    response.raise_for_status()
    return response.json()


def _parse_pr(raw: object) -> PullRequest | None:
    if not isinstance(raw, dict):
        return None
    number = raw.get("number")
    title = raw.get("title")
    if not isinstance(number, int) or isinstance(number, bool) or not isinstance(title, str):
        return None
    user = raw.get("user")
    author = user.get("login") if isinstance(user, dict) and isinstance(user.get("login"), str) else None
    raw_head = raw.get("head")
    head = raw_head if isinstance(raw_head, dict) else {}
    ref_value = head.get("ref")
    head_ref = ref_value if isinstance(ref_value, str) else ""
    sha_value = head.get("sha")
    head_sha = sha_value if isinstance(sha_value, str) else ""
    merge_sha = raw.get("merge_commit_sha")
    merge_commit_sha = merge_sha if isinstance(merge_sha, str) else None
    state_value = raw.get("state")
    state = state_value if isinstance(state_value, str) else ""
    body_value = raw.get("body")
    body = body_value if isinstance(body_value, str) else ""
    updated_value = raw.get("updated_at")
    updated_at = updated_value if isinstance(updated_value, str) else ""
    merged = bool(raw.get("merged_at")) or raw.get("merged") is True
    return PullRequest(
        number=number,
        title=title,
        author=author,
        body=body,
        state=state,
        merged=merged,
        head_ref=head_ref,
        head_sha=head_sha,
        merge_commit_sha=merge_commit_sha,
        updated_at=updated_at,
    )


def _parse_prs(raw: object) -> list[PullRequest]:
    if not isinstance(raw, list):
        return []
    return [pr for item in raw if (pr := _parse_pr(item)) is not None]


def _matches_commit(pr: PullRequest, commit: str) -> bool:
    return bool(commit) and commit in {pr.head_sha, pr.merge_commit_sha}


def _pr_score(pr: PullRequest, commit: str) -> tuple[int, int, str]:
    exact = 2 if _matches_commit(pr, commit) else 1
    state = 3 if pr.state == "open" else 2 if pr.merged else 1 if pr.state == "closed" else 0
    return exact, state, pr.updated_at


def _select_pr(prs: Sequence[PullRequest], commit: str) -> PullRequest | None:
    return max(prs, key=lambda pr: _pr_score(pr, commit), default=None)


def _exact_pr(prs: Sequence[PullRequest], commit: str) -> PullRequest | None:
    return _select_pr([pr for pr in prs if _matches_commit(pr, commit)], commit)


def _current_branch(work: Path) -> str | None:
    result = git.run_git(["symbolic-ref", "--quiet", "--short", "HEAD"], cwd=work, check=False)
    branch = result.stdout.strip()
    return branch if result.returncode == 0 and branch else None


def _config_value(work: Path, key: str) -> str | None:
    result = git.run_git(["config", "--get", key], cwd=work, check=False)
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


def _remote_names(work: Path) -> list[str]:
    result = git.run_git(["remote"], cwd=work, check=False)
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _remote_url(work: Path, remote: str) -> str | None:
    result = git.run_git(["remote", "get-url", remote], cwd=work, check=False)
    url = result.stdout.strip()
    return url if result.returncode == 0 and url else None


def _is_direct_remote(value: str) -> bool:
    return "://" in value or bool(_SCP_REMOTE.match(value))


def _remote_value_url(work: Path, remote: str) -> str | None:
    if _is_direct_remote(remote):
        return remote
    return _remote_url(work, remote)


def _split_remote_ref(refname: str, remotes: list[str]) -> tuple[str | None, str] | None:
    for remote in sorted(remotes, key=len, reverse=True):
        prefix = remote + "/"
        if refname.startswith(prefix):
            branch = refname[len(prefix) :]
            return (remote, branch) if branch else None
    if "/" in refname:
        _, branch = refname.split("/", 1)
        return None, branch
    return (None, refname) if refname else None


def _local_branch_for_target(work: Path, target: str) -> str | None:
    if target in {"HEAD", "@"}:
        return _current_branch(work)
    if target.startswith("refs/heads/"):
        branch = target.removeprefix("refs/heads/")
        return branch or None
    local = git.run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{target}"], cwd=work, check=False)
    return target if local.returncode == 0 else None


def _target_remote_name(work: Path, target: str, remotes: list[str]) -> str | None:
    if target.startswith("refs/remotes/"):
        split = _split_remote_ref(target.removeprefix("refs/remotes/"), remotes)
        return split[0] if split is not None else None
    tracking = git.run_git(["show-ref", "--verify", "--quiet", f"refs/remotes/{target}"], cwd=work, check=False)
    if tracking.returncode != 0:
        return None
    split = _split_remote_ref(target, remotes)
    return split[0] if split is not None else None


def _local_branch_candidates(work: Path, branch: str) -> list[tuple[str | None, str]]:
    remote = _config_value(work, f"branch.{branch}.remote")
    remote_hint = remote if remote and remote != "." else None
    candidates = [(remote_hint, branch)]
    merge_ref = _config_value(work, f"branch.{branch}.merge")
    if remote != "." and merge_ref and merge_ref.startswith("refs/heads/"):
        upstream = merge_ref.removeprefix("refs/heads/")
        if upstream and upstream != branch and upstream != _current_branch(work):
            candidates.append((remote_hint, upstream))
    return candidates


def _target_branches(work: Path, target: str, remotes: list[str]) -> list[tuple[str | None, str]]:
    if target.startswith("refs/remotes/"):
        split = _split_remote_ref(target.removeprefix("refs/remotes/"), remotes)
        return [split] if split is not None else []
    branch = _local_branch_for_target(work, target)
    if branch is not None:
        return _local_branch_candidates(work, branch)
    tracking = git.run_git(["show-ref", "--verify", "--quiet", f"refs/remotes/{target}"], cwd=work, check=False)
    if tracking.returncode == 0:
        split = _split_remote_ref(target, remotes)
        return [split] if split is not None else []
    return []


def _tracked_pr_number(work: Path, target: str) -> int | None:
    if match := _PULL_REF.match(target):
        return int(match.group(1))
    branch = _local_branch_for_target(work, target)
    if branch is None:
        return None
    merge_ref = _config_value(work, f"branch.{branch}.merge")
    if merge_ref and (match := _PULL_REF.match(merge_ref)):
        return int(match.group(1))
    return None


def _branch_owners(work: Path, base_owner: str, remote_hint: str | None, branch: str) -> list[str]:
    owners = [base_owner]
    remote = remote_hint
    if remote is None:
        configured = _config_value(work, f"branch.{branch}.remote")
        if configured and configured != ".":
            remote = configured
    if remote is not None:
        parsed = _parse_github_remote(_remote_value_url(work, remote) or "")
        if parsed is not None and parsed[1] not in owners:
            owners.append(parsed[1])
    return owners


def _record_remote(candidate: str | None, named: list[str], direct: list[str]) -> None:
    if not candidate or candidate == ".":
        return
    target = direct if _is_direct_remote(candidate) else named
    if candidate not in target:
        target.append(candidate)


def _github_context(work: Path, target: str, remotes: list[str]) -> _GitHubRepo | None:
    named: list[str] = []
    direct: list[str] = []
    if "upstream" in remotes:
        _record_remote("upstream", named, direct)
    current = _current_branch(work)
    if current:
        _record_remote(_config_value(work, f"branch.{current}.remote"), named, direct)
    if "origin" in remotes:
        _record_remote("origin", named, direct)
    _record_remote(_target_remote_name(work, target, remotes), named, direct)
    target_branch = _local_branch_for_target(work, target)
    if target_branch:
        _record_remote(_config_value(work, f"branch.{target_branch}.remote"), named, direct)
    for remote in sorted(remotes):
        _record_remote(remote, named, direct)
    seen: set[str] = set()
    for candidate in (*named, *direct):
        if candidate in seen:
            continue
        seen.add(candidate)
        url = _remote_value_url(work, candidate)
        parsed = _parse_github_remote(url or "")
        if parsed is None:
            continue
        host, owner, repo = parsed
        api_base = _api_base_for(host)
        if api_base is not None:
            return _GitHubRepo(host=host, owner=owner, repo=repo, api_base=api_base)
    return None


def _pulls_for_commit(
    client: httpx.Client, base: str, slug: tuple[str, str], commit: str, token: str | None
) -> list[PullRequest]:
    owner, repo = slug
    try:
        raw = _get_json(
            client,
            f"{base}/repos/{owner}/{repo}/commits/{commit}/pulls",
            {"per_page": 100},
            token,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {404, 422}:
            return []
        raise
    return _parse_prs(raw)


def _pull_by_number(
    client: httpx.Client, base: str, slug: tuple[str, str], number: int, token: str | None
) -> PullRequest | None:
    owner, repo = slug
    try:
        raw = _get_json(
            client,
            f"{base}/repos/{owner}/{repo}/pulls/{number}",
            {},
            token,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {404, 422}:
            return None
        raise
    return _parse_pr(raw)


def _pulls_for_branch(
    client: httpx.Client,
    base: str,
    slug: tuple[str, str],
    work: Path,
    owner: str,
    remote: str | None,
    branch: str,
    token: str | None,
) -> list[PullRequest]:
    repo_owner, repo = slug
    pulls: list[PullRequest] = []
    for head_owner in _branch_owners(work, owner, remote, branch):
        try:
            raw = _get_json(
                client,
                f"{base}/repos/{repo_owner}/{repo}/pulls",
                {"head": f"{head_owner}:{branch}", "state": "all", "per_page": 100},
                token,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {404, 422}:
                continue
            raise
        pulls.extend(_parse_prs(raw))
    return pulls


def _branch_pr_is_relevant(pr: PullRequest, branch: str, commit: str) -> bool:
    if _matches_commit(pr, commit):
        return True
    return pr.state == "open" and pr.head_ref == branch


def find_associated_pr(
    work: Path,
    target: str,
    commit: str,
    *,
    client: httpx.Client | None = None,
) -> PullRequest | None:
    """Find the GitHub pull request associated with ``target``/``commit``, or return ``None``."""
    remotes = _remote_names(work)
    repo = _github_context(work, target, remotes)
    if repo is None:
        return None
    slug = (repo.owner, repo.repo)
    branches = _target_branches(work, target, remotes)
    tracked_pr = _tracked_pr_number(work, target)
    token = _github_token(repo.host)
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=10.0, follow_redirects=True)
    try:
        if tracked_pr is not None:
            direct = _pull_by_number(client, repo.api_base, slug, tracked_pr, token)
            if direct is not None:
                return direct
        commit_prs = _pulls_for_commit(client, repo.api_base, slug, commit, token)
        exact = _exact_pr(commit_prs, commit)
        if exact is not None:
            return exact
        branch_prs: list[PullRequest] = []
        branch_error: httpx.HTTPError | None = None
        for remote_hint, branch in branches:
            try:
                found = _pulls_for_branch(
                    client,
                    repo.api_base,
                    slug,
                    work,
                    repo.owner,
                    remote_hint,
                    branch,
                    token,
                )
            except httpx.HTTPError as exc:
                branch_error = exc
                continue
            branch_prs.extend(pr for pr in found if _branch_pr_is_relevant(pr, branch, commit))
        if not commit_prs and not branch_prs and branch_error is not None:
            raise branch_error
        unique = {pr.number: pr for pr in (*commit_prs, *branch_prs)}
        return _select_pr(list(unique.values()), commit)
    finally:
        if owns_client:
            client.close()


def _worktree_root(root: Path) -> Path:
    result = git.run_git(["rev-parse", "--show-toplevel"], cwd=root)
    return Path(result.stdout.strip()).resolve()


def _rev_parse(work: Path, name: str) -> str | None:
    result = git.run_git(["rev-parse", "--verify", "--quiet", f"{name}^{{commit}}"], cwd=work, check=False)
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


def _resolve_target(work: Path, target: str) -> tuple[str, str] | None:
    """Resolve a revision directly, or an unambiguous remote-tracking branch without its remote prefix."""
    if sha := _rev_parse(work, target):
        return sha, target
    matches = []
    for remote in sorted(_remote_names(work)):
        refname = f"refs/remotes/{remote}/{target}"
        result = git.run_git(["show-ref", "--verify", "--quiet", refname], cwd=work, check=False)
        if result.returncode == 0:
            matches.append(refname)
    if len(matches) > 1:
        names = ", ".join(ref.removeprefix("refs/remotes/") for ref in sorted(matches))
        raise LgitError(f"ambiguous remote revision {target!r}; matches: {names}")
    if len(matches) == 1 and (sha := _rev_parse(work, matches[0])):
        return sha, matches[0]
    return None


def _is_ancestor(work: Path, ancestor: str, descendant: str) -> bool:
    result = git.run_git(["merge-base", "--is-ancestor", ancestor, descendant], cwd=work, check=False)
    return result.returncode == 0


def _ensure_merge_ready(work: Path) -> None:
    gitdir = git.get_git_dir(work)
    for name, label in _ACTIVE_MARKERS:
        if (gitdir / name).exists():
            raise LgitError(f"{label} is already in progress; finish or abort it first")
    if unmerged(work):
        raise LgitError("the index has unresolved conflicts; resolve or abort them first")


def _lookup_pr(work: Path, target: str, commit: str) -> PullRequest | None:
    try:
        return find_associated_pr(work, target, commit)
    except (httpx.HTTPError, OSError, ValueError) as exc:
        style.warn(f"could not look up associated PR ({exc}); merging without PR metadata")
        return None


def _resolution_context(work: Path, target: str, pr: PullRequest | None) -> str:
    branch = _current_branch(work) or "HEAD"
    parts = [f"merge {target} into {branch}"]
    if pr is not None:
        parts.append(f"GitHub PR #{pr.number}: {pr.title}")
        body = " ".join(pr.body.split())
        if body:
            parts.append(body[:2000])
    return " - ".join(parts)[:8000]


async def run_merge(root: Path, config: CommitConfig, *, target: str) -> int:
    """Merge ``target`` into the current checkout and commit it, auto-resolving conflicts when possible.

    Exit 2 leaves the merge in progress with unresolved paths.
    """
    guard_git_environment()
    if not target or target.startswith("-"):
        raise LgitError(f"invalid merge target: {target!r}")
    work = _worktree_root(root)
    _ensure_merge_ready(work)
    resolved = _resolve_target(work, target)
    if resolved is None:
        raise LgitError(f"unknown revision: {target}")
    target_sha, merge_ref = resolved
    head_sha = _rev_parse(work, "HEAD")
    if head_sha is None:
        raise LgitError("HEAD does not point to a commit")
    if _is_ancestor(work, target_sha, head_sha):
        print(f"Already up to date: {target} is already merged.")
        return 0
    pr = _lookup_pr(work, merge_ref, target_sha)
    message = pr.merge_message if pr is not None else None
    merge_args = ["merge", "--no-ff", "--no-commit", "--no-edit"]
    if message is not None:
        merge_args.extend(["-m", message])
    merge_args.extend(["--", merge_ref])
    result = git.run_git(merge_args, cwd=work, check=True, allow_exit_codes=(1,))
    if _rev_parse(work, "MERGE_HEAD") is None:
        if result.returncode == 0:
            output = (result.stdout or result.stderr).strip()
            print(output or "Already up to date.")
            return 0
        detail = (result.stderr or result.stdout).strip()
        raise LgitError(f"merge failed: {detail}")
    manual_hint = "Resolve them, stage the files, and run 'git commit --no-edit --cleanup=strip'"
    if unmerged(work):
        if os.name != "posix":
            print("Conflicts need manual resolution; automatic resolution requires a POSIX checkout.")
            print(f"{manual_hint} (or 'git merge --abort').")
            return 2
        context = _resolution_context(work, target, pr)
        rc = await run_resolve(work, config, paths=(), dry_run=False, context=context, announce=False)
        if rc != 0 or unmerged(work):
            print("Merge left in progress with unresolved conflicts.")
            print(f"{manual_hint} (or 'git merge --abort').")
            return rc if rc != 0 else 2
    try:
        git.run_git(["commit", "--no-edit", "--cleanup=strip"], cwd=work)
    except GitError as exc:
        raise LgitError(f"committing the merge failed; merge is still in progress: {exc}") from exc
    commit = _rev_parse(work, "HEAD") or ""
    subject = git.run_git(["log", "-1", "--format=%s"], cwd=work).stdout.strip()
    suffix = f": {subject}" if subject else ""
    print(style.success(f"{style.icons.SUCCESS} Merged {target} as {commit[:8]}{suffix}"))
    return 0
