"""The public command must leave the user's checkout usable at every return boundary."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from lgit.cli import main
from lgit.rebase_types import Resolution
from lgit.rebase_workspace import workspace_path
from lgit.rebase_workspace_git import import_objects

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.rstrip("\n")


def commit(repo: Path, subject: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", subject)
    return git(repo, "rev-parse", "HEAD")


def command(repo: Path, *args: str) -> int:
    return main(["rebase", *args, "--dir", str(repo)])


def pending(repo: Path) -> tuple[Path, Path]:
    (directory,) = (repo / ".git/llm-git/rebase").glob("*/transaction.json")
    return directory.parent, workspace_path(directory.parent)


@pytest.fixture(autouse=True)
def forbid_model_traffic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def unexpected(*args, **kwargs):
        raise AssertionError("a deterministic rebase must not call an LLM or judge")

    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected)
    monkeypatch.setenv("LGIT_REBASE_ISOLATION", "independent")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("LLM_GIT_CONFIG", raising=False)


def test_plan_only_does_not_even_create_transaction_or_refresh_remote(repo: Path) -> None:
    git(repo, "update-ref", "refs/remotes/nowhere/main", "HEAD")
    git(repo, "remote", "add", "nowhere", "/no/such/remote")
    original = (repo / ".git/index").read_bytes()
    (repo / "app.py").write_text("not yet staged\n")
    assert command(repo, "nowhere/main", "--dry-run") == 0
    assert not (repo / ".git/FETCH_HEAD").exists()
    assert not (repo / ".git/llm-git/rebase").exists()
    assert (repo / ".git/index").read_bytes() == original
    assert command(repo, "HEAD") == 0
    assert (repo / "app.py").read_text() == "not yet staged\n"


@pytest.mark.parametrize("remote", [False, True])
def test_dirty_external_filter_blocks_before_replay_or_remote_ref_update(
    repo: Path, capsys: pytest.CaptureFixture[str], remote: bool
) -> None:
    (repo / ".gitattributes").write_text("asset filter=external\n")
    (repo / "asset").write_text("stored bytes\n")
    source = commit(repo, "base asset")
    branch = git(repo, "symbolic-ref", "--short", "HEAD")
    git(repo, "switch", "-qc", "destination")
    (repo / "upstream").write_text("incoming\n")
    commit(repo, "incoming change")
    git(repo, "switch", "-q", branch)
    git(repo, "remote", "add", "mirror", str(repo))
    tracking = "refs/remotes/mirror/destination"
    git(repo, "update-ref", tracking, source)
    (repo / "asset").write_text("locally edited bytes\n")
    index = (repo / ".git/index").read_bytes()

    assert command(repo, tracking if remote else "refs/heads/destination") == 2
    assert "blocked before replay" in capsys.readouterr().out
    assert git(repo, "rev-parse", tracking) == source
    assert git(repo, "rev-parse", "HEAD") == source
    assert (repo / ".git/index").read_bytes() == index
    assert (repo / "asset").read_text() == "locally edited bytes\n"
    assert not list((repo / ".git/llm-git/rebase").glob("*/transaction.json"))


def test_ff_keeps_partial_staging_untracked_and_ref_until_publication(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    branch = git(repo, "symbolic-ref", "--short", "HEAD")
    lines = [f"line {i}\n" for i in range(20)]
    file = repo / "notes"
    file.write_text("".join(lines))
    old = commit(repo, "base notes")
    git(repo, "switch", "-qc", "destination")
    upstream = [*lines]
    upstream[19] = "upstream\n"
    file.write_text("".join(upstream))
    new = commit(repo, "edited tail upstream")
    git(repo, "switch", "-q", branch)
    lines[0] = "staged\n"
    file.write_text("".join(lines))
    git(repo, "add", "notes")
    lines[8] = "unstaged\n"
    file.write_text("".join(lines))
    (repo / "scratch").write_bytes(b"untracked\0")
    before = git(repo, "status", "--porcelain")
    assert command(repo, "destination", "--dry-run") == 0
    preview = capsys.readouterr().out
    assert "1 potential dirty overlaps" in preview and "'notes'" in preview

    assert command(repo, "destination") == 2
    journal, work = pending(repo)
    assert git(repo, "rev-parse", "HEAD") == old
    assert git(repo, "status", "--porcelain") == before
    assert file.read_text() == "".join(lines)
    assert git(work, "rev-parse", "HEAD") == new
    upstream[0] = "staged\n"
    assert git(work, "show", ":notes") + "\n" == "".join(upstream)
    upstream[8] = "unstaged\n"
    assert (work / "notes").read_text() == "".join(upstream)
    assert (work / "scratch").read_bytes() == b"untracked\0"
    assert command(repo, "--continue", journal.name) == 2

    capsys.readouterr()
    file.write_text("new user edit during handoff\n")
    assert command(repo, "--continue") == 2
    assert "stale [" in capsys.readouterr().out
    assert command(repo, "--abort", journal.name) == 0
    assert not work.exists()
    assert git(repo, "rev-parse", "HEAD") == old
    assert file.read_text() == "new user edit during handoff\n"


def test_native_replay_resolves_additive_release_notes_without_a_model(repo: Path) -> None:
    notes = repo / "CHANGELOG.md"
    notes.write_text("# Changelog\n\n## [Unreleased]\n\n### Added\n\n- Base feature.\n")
    commit(repo, "base changelog")
    branch = git(repo, "symbolic-ref", "--short", "HEAD")
    git(repo, "switch", "-qc", "destination")
    notes.write_text(notes.read_text().replace("- Base", "- Upstream feature.\n- Base"))
    dest = commit(repo, "added upstream feature")
    git(repo, "switch", "-q", branch)
    notes.write_text(notes.read_text().replace("- Base", "- Local feature.\n- Base"))
    original = commit(repo, "added local feature")

    assert command(repo, "destination") == 0
    assert git(repo, "rev-parse", "HEAD^") == dest and git(repo, "rev-parse", "HEAD") != original
    result = notes.read_text()
    for bullet in ("Base feature.", "Upstream feature.", "Local feature."):
        assert result.count(bullet) == 1
    assert git(repo, "status", "--porcelain") == ""
    assert not list((repo / ".git/llm-git/rebase").glob("*/transaction.json"))


def test_private_worker_keeps_independent_success_across_pending_resume(repo: Path, monkeypatch) -> None:
    branch = git(repo, "symbolic-ref", "--short", "HEAD")
    paths = [repo / "a.txt", repo / "b.txt"]
    for path in paths:
        path.write_text("base\n")
    commit(repo, "base text")
    git(repo, "switch", "-qc", "destination")
    for path in paths:
        path.write_text("upstream\n")
    destination = commit(repo, "upstream text")
    git(repo, "switch", "-q", branch)
    for path in paths:
        path.write_text("local\n")
    original = commit(repo, "local text")

    async def partial(stop, conflicts, config, *, intent):
        assert {c.path for c in conflicts} == {b"a.txt", b"b.txt"}
        return [Resolution(b"a.txt", "100644", b"independent result\n", driver="model")], "b.txt needs context"

    monkeypatch.setattr("lgit.rebase.worker_resolutions", partial)
    assert command(repo, "destination") == 2
    journal, work = pending(repo)
    assert git(work, "rev-parse", "HEAD") == destination
    assert git(work, "show", ":a.txt") == "independent result"
    assert git(repo, "rev-parse", "HEAD") == original

    async def unresolved(stop, conflicts, config, *, intent):
        assert [c.path for c in conflicts] == [b"b.txt"]
        return [], "still needs context"

    monkeypatch.setattr("lgit.rebase.worker_resolutions", unresolved)
    assert command(repo, "--continue", journal.name) == 2
    assert git(work, "show", ":a.txt") == "independent result"
    assert git(work, "rev-parse", "HEAD") == destination
    assert command(repo, "--abort", journal.name) == 0


def test_onto_retains_and_distinguishes_an_explicitly_selected_upstream_commit(repo: Path) -> None:
    cut = git(repo, "rev-parse", "HEAD")
    (repo / "shared").write_text("both branches\n")
    shared = commit(repo, "common commit inside the explicit range")
    branch = git(repo, "symbolic-ref", "--short", "HEAD")
    git(repo, "switch", "-qc", "new-base")
    (repo / "upstream").write_text("from new base\n")
    target = commit(repo, "new base only")
    git(repo, "switch", "-q", branch)
    (repo / "local").write_text("from branch\n")
    old = commit(repo, "local only")
    # Staged work keeps the result in a handoff, where its checkpoints can be inspected.
    (repo / "wip").write_text("in progress\n")
    git(repo, "add", "wip")

    assert command(repo, cut, "--onto", "new-base") == 2
    journal, work = pending(repo)
    assert git(work, "rev-parse", "HEAD~2") == target
    assert git(work, "rev-parse", "HEAD^1^{tree}") == git(work, "rev-parse", f"{target}^{{tree}}")
    assert json.loads((journal / "checkpoints" / f"{shared}.json").read_bytes())["disposition"] == "already-upstream"
    assert (work / "local").read_text() == "from branch\n"
    assert git(repo, "rev-parse", "HEAD") == old
    assert command(repo, "--abort") == 0


def _destination(repo: Path, changes: dict[str, str]) -> str:
    branch = git(repo, "symbolic-ref", "--short", "HEAD")
    git(repo, "switch", "-qc", "destination")
    for path, data in changes.items():
        (repo / path).write_text(data)
    target = commit(repo, "upstream changes")
    git(repo, "switch", "-q", branch)
    return target


def test_object_series_retains_intermediate_trees_and_dirty_layers(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notes = "# Changelog\n\n## [Unreleased]\n\n### Added\n\n- Base.\n"
    (repo / "CHANGELOG.md").write_text(notes)
    (repo / "draft").write_text("base\n")
    base = commit(repo, "base with notes")
    target = _destination(repo, {"CHANGELOG.md": notes.replace("- Base.", "- Upstream.\n- Base.")})
    (repo / "feature").write_text("one\n")
    one = commit(repo, "first feature")
    (repo / "CHANGELOG.md").write_text(notes.replace("- Base.", "- Local.\n- Base."))
    two = commit(repo, "documented feature")
    git(repo, "commit", "--allow-empty", "-qm", "retained marker")
    empty = git(repo, "rev-parse", "HEAD")
    (repo / "feature").write_text("two\n")
    old = commit(repo, "revised feature")

    (repo / "draft").write_text("staged\n")
    git(repo, "add", "draft")
    (repo / "draft").write_text("unstaged\n")
    (repo / "scratch").write_bytes(b"\0private note")
    live_index = (repo / ".git/index").read_bytes()
    assert command(repo, target) == 2
    journal, work = pending(repo)
    proof = json.loads((journal / "object-replay/series.json").read_bytes())
    assert proof["order"] == [one, two, empty, old]
    commits = git(work, "rev-list", "--reverse", f"{target}..HEAD").splitlines()
    assert proof["candidates"] == commits and proof["tip"] == commits[-1]
    a, b, c, d = commits
    assert git(work, "show", f"{a}:feature") == "one"
    assert git(work, "show", f"{a}:CHANGELOG.md") == git(repo, "show", f"{target}:CHANGELOG.md")
    assert git(work, "show", f"{b}:CHANGELOG.md").splitlines()[-3:] == ["- Upstream.", "- Local.", "- Base."]
    assert git(work, "rev-parse", f"{b}^{{tree}}") == git(work, "rev-parse", f"{c}^{{tree}}")
    assert git(work, "show", f"{d}:feature") == "two"
    for path in (work, repo):
        assert git(path, "show", ":draft") == "staged"
        assert (path / "draft").read_text() == "unstaged\n"
        assert (path / "scratch").read_bytes() == b"\0private note"
    assert (repo / ".git/index").read_bytes() == live_index and git(repo, "rev-parse", "HEAD") == old

    # Make the handoff's commit objects available to a read-only audit; neither
    # checkout is switched and its staged and unstaged edits remain untouched.
    import_objects(work, repo, [d, f"^{target}", f"^{old}"])
    capsys.readouterr()
    assert main(["verify-rebase", old, "--new-tip", d, "--dir", str(repo), "--json"]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["old_base"] == base and audit["onto"] == target
    assert [(pair["new"], pair["evidence"]) for pair in audit["pairs"]] == [
        (oid, "private checkpoint map") for oid in commits
    ]
    assert command(repo, "--abort", journal.name) == 0


def test_late_unproved_pick_restarts_native_and_can_resume(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (repo / "decision").write_text("base\n")
    commit(repo, "base decision")
    target = _destination(repo, {"decision": "upstream\n"})
    for name in ("first", "second"):
        (repo / name).write_text(name + "\n")
        commit(repo, name)
    (repo / "decision").write_text("feature\n")
    last = commit(repo, "incompatible decision")

    async def ask_at_conflict(stop, conflicts, config, *, intent):
        assert stop.original == last and [c.path for c in conflicts] == [b"decision"]
        return [], "choose the decision"

    monkeypatch.setattr("lgit.rebase.worker_resolutions", ask_at_conflict)
    assert command(repo, target) == 2
    journal, work = pending(repo)
    assert not (journal / "object-replay").exists()
    assert git(work, "log", "--reverse", "--format=%s", f"{target}..HEAD").splitlines() == ["first", "second"]
    assert git(work, "show", ":2:decision") == "upstream" and git(work, "show", ":3:decision") == "feature"
    (work / "decision").write_text("resolved\n")
    git(work, "add", "decision")
    assert git(repo, "rev-parse", "HEAD") == last
    assert command(repo, "--continue", journal.name) == 0
    assert git(repo, "log", "--reverse", "--format=%s", f"{target}..HEAD").splitlines() == [
        "first",
        "second",
        "incompatible decision",
    ]
    assert git(repo, "show", "HEAD:decision") == "resolved" and (repo / "decision").read_text() == "resolved\n"
    assert git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize("trusted", [False, True], ids=["manifest", "registered-check"])
def test_public_replay_stops_at_a_bad_intermediate_even_when_the_tip_is_good(
    repo: Path, tmp_path: Path, trusted: bool
) -> None:
    target = _destination(repo, {"upstream": "keep\n"})
    path = repo / ("gate" if trusted else "package.json")
    good, bad = ("ready", "blocked") if trusted else ('{"version":1}', '{"version":')
    path.write_text(good)
    commit(repo, "valid first")
    path.write_text(bad)
    middle = commit(repo, "invalid middle")
    path.write_text(good)
    old = commit(repo, "valid tip")
    args: list[str] = []
    if trusted:
        conf = tmp_path / "checks.toml"
        argv = [
            sys.executable,
            "-c",
            "from pathlib import Path; raise SystemExit(17 if Path('gate').read_text()=='blocked' else 0)",
        ]
        conf.write_text(
            f'[[rebase_checks]]\nrepo={json.dumps(str(repo))}\nname="gate"\npaths=["gate"]\nargv={json.dumps(argv)}\n'
        )
        args = ["--config", str(conf)]

    assert command(repo, target, *args) == 2
    journal, work = pending(repo)
    assert not (journal / "object-replay").exists()
    assert git(work, "show", "-s", "--format=%s", "HEAD") == "invalid middle"
    assert git(repo, "rev-parse", "HEAD") == old and (work / path.name).read_text() == bad
    failed = json.loads((journal / "checkpoints" / f"{middle}.json").read_bytes())
    assert not failed["passed"]
    if trusted:
        assert failed["checks"][0]["status"] == 17
    assert command(repo, "--abort", journal.name) == 0


def test_pure_reorder_publishes_tree_identical_history_without_touching_ambient_edits(
    repo: Path, tmp_path: Path
) -> None:
    base = git(repo, "rev-parse", "HEAD")
    (repo / "one").write_text("one\n")
    one = commit(repo, "first")
    (repo / "two").write_text("two\n")
    two = commit(repo, "second")
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    order = tmp_path / "order"
    order.write_text(f"{two}\n{one}\n")
    (repo / "one").write_text("unstaged\n")
    (repo / "temp").write_text("untracked\n")
    assert command(repo, base, "--reorder", str(order)) == 0
    assert git(repo, "rev-parse", "HEAD^{tree}") == tree
    assert git(repo, "log", "-2", "--format=%s").splitlines() == ["first", "second"]
    assert (repo / "one").read_text() == "unstaged\n"
    assert (repo / "temp").read_text() == "untracked\n"
    assert git(repo, "diff", "--cached", "--name-only") == ""


def test_case_folded_untracked_collision_can_be_renamed_and_resumed(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git(repo, "config", "core.ignorecase", "true")
    target = _destination(repo, {"README.txt": "upstream\n"})
    (repo / "local").write_text("local\n")
    commit(repo, "local")
    (repo / "readme.txt").write_text("mine\n")

    assert command(repo, target) == 2
    assert "untracked file collision: 'readme.txt'" in capsys.readouterr().out
    journal, work = pending(repo)
    recovery = journal / "untracked-recovery"
    (recovery / "readme.txt").rename(recovery / "readme-mine.txt")
    command(repo, "--continue", journal.name)
    assert "collision" not in capsys.readouterr().out
    assert (work / "readme-mine.txt").read_text() == "mine\n"
    assert git(work, "show", "HEAD:README.txt") == "upstream"
    assert command(repo, "--abort", journal.name) == 0


def test_ignored_check_output_does_not_block_dirty_restoration(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / ".gitignore").write_text("cache/\n")
    (repo / "gate").write_text("base\n")
    commit(repo, "base")
    target = _destination(repo, {"upstream": "keep\n"})
    (repo / "gate").write_text("local\n")
    commit(repo, "local")
    (repo / "gate").write_text("unstaged\n")
    (repo / "scratch").write_text("untracked\n")
    conf = tmp_path / "checks.toml"
    argv = [sys.executable, "-c", "import pathlib; pathlib.Path('cache').mkdir(); pathlib.Path('cache/out').touch()"]
    conf.write_text(
        f'[[rebase_checks]]\nrepo={json.dumps(str(repo))}\nname="gate"\npaths=["gate"]\nargv={json.dumps(argv)}\n'
    )

    command(repo, target, "--config", str(conf))
    out = capsys.readouterr().out
    assert "changed outside" not in out and "untracked inventory" not in out
    journal, work = pending(repo)
    assert (work / "cache/out").exists()
    assert (work / "gate").read_text() == "unstaged\n" and (work / "scratch").read_text() == "untracked\n"
    assert (journal / "prepared.json").exists()
    assert command(repo, "--abort", journal.name) == 0


def test_failed_overlay_consumption_revalidates_the_resolution(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / "notes").write_text("a\nb\nc\n")
    commit(repo, "base notes")
    target = _destination(repo, {"notes": "a\nupstream\nc\n"})
    (repo / "local").write_text("local\n")
    commit(repo, "local")
    (repo / "notes").write_text("a\nmine\nc\n")

    async def ask(stop, conflicts, config, *, intent):
        return [], "decide notes"

    monkeypatch.setattr("lgit.rebase.worker_resolutions", ask)
    assert command(repo, target) == 2
    journal, work = pending(repo)
    (work / "notes").write_text("a\nresolved\nc\n")
    git(work, "add", "notes")
    (work / "stray").write_text("out of scope\n")
    assert command(repo, "--continue", journal.name) == 2
    assert "out-of-scope private changes" in capsys.readouterr().out

    (work / "stray").unlink()
    (work / "notes").write_text("a\n<<<<<<< ours\nmine\n=======\nupstream\n>>>>>>> theirs\nc\n")
    git(work, "add", "notes")
    assert command(repo, "--continue", journal.name) == 2
    assert "introduced unresolved conflict markers" in capsys.readouterr().out

    (work / "notes").write_text("a\nresolved\nc\n")
    git(work, "add", "notes")
    command(repo, "--continue", journal.name)
    assert "blocked" not in capsys.readouterr().out
    assert (work / "notes").read_text() == "a\nresolved\nc\n"
    assert command(repo, "--abort", journal.name) == 0


def test_source_change_during_checkout_creation_leaves_no_transaction(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lgit import rebase

    target = _destination(repo, {"upstream": "incoming\n"})
    (repo / "local").write_text("local\n")
    commit(repo, "local")
    create = rebase.create_workspace

    def moved(root, *args, **kwargs):
        git(root, "commit", "--allow-empty", "-qm", "concurrent")
        return create(root, *args, **kwargs)

    monkeypatch.setattr("lgit.rebase.create_workspace", moved)
    assert command(repo, target) != 0
    assert not list((repo / ".git/llm-git/rebase").glob("*/transaction.json"))

    monkeypatch.setattr("lgit.rebase.create_workspace", create)
    assert command(repo, target) == 0
    assert git(repo, "log", "--format=%s", f"{target}..HEAD").splitlines() == ["concurrent", "local"]


def test_abort_after_interrupted_publication_reports_the_published_result(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from lgit import rebase

    target = _destination(repo, {"upstream": "incoming\n"})
    (repo / "local").write_text("local\n")
    commit(repo, "local")
    publish = rebase.publish_workspace

    class Interrupted(BaseException):
        pass

    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        raise Interrupted

    monkeypatch.setattr("lgit.rebase.publish_workspace", interrupted)
    with pytest.raises(Interrupted):
        command(repo, target)
    published = git(repo, "rev-parse", "HEAD")
    assert git(repo, "rev-parse", "HEAD^") == target
    capsys.readouterr()

    assert command(repo, "--abort") == 0
    assert "already published" in capsys.readouterr().out
    assert git(repo, "rev-parse", "HEAD") == published
