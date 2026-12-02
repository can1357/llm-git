from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from lgit import resolve, resolve_install
from lgit.config import CommitConfig
from lgit.errors import LgitError
from lgit.rebase_config import parse_rebase_drivers
from lgit.rebase_types import Resolution

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")


def _git(work: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=work, capture_output=True, check=check)


def _commit(work: Path, text: bytes, paths: tuple[str, ...], subject: str) -> str:
    for name in paths:
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text)
    _git(work, "add", "--", *paths)
    _git(work, "commit", "-qm", subject)
    return _git(work, "rev-parse", "HEAD").stdout.decode().strip()


def _stop(work: Path, operation: str, paths: tuple[str, ...] = ("note.txt",)) -> tuple[bytes, dict[str, bytes]]:
    _git(work, "branch", "-M", "current")
    _git(work, "config", "merge.conflictStyle", "diff3")
    _commit(work, b"base\n", paths, "base notes")
    if operation in {"stash apply", "stash pop"}:
        for name in paths:
            (work / name).write_bytes(b"incoming\n")
        _git(work, "stash", "push", "-qm", "pending notes")
        _commit(work, b"current\n", paths, "current notes")
        stopped = _git(work, *operation.split(), check=False)
    elif operation == "revert":
        target = _commit(work, b"incoming\n", paths, "change notes")
        _commit(work, b"current\n", paths, "current notes")
        stopped = _git(work, "revert", "--no-edit", target, check=False)
    else:
        _git(work, "switch", "-qc", "incoming")
        target = _commit(work, b"incoming\n", paths, "incoming notes")
        _git(work, "switch", "-q", "current")
        _commit(work, b"current\n", paths, "current notes")
        if operation == "merge":
            stopped = _git(work, "merge", "--no-edit", target, check=False)
        elif operation == "rebase":
            stopped = _git(work, "rebase", target, check=False)
        else:
            stopped = _git(work, "cherry-pick", target, check=False)
    assert stopped.returncode == 1, stopped.stderr
    assert _git(work, "ls-files", "-u", "-z").stdout
    admin = work / ".git"
    sequencer = {
        name: (admin / name).read_bytes()
        for name in ("MERGE_HEAD", "REBASE_HEAD", "rebase-merge/done", "CHERRY_PICK_HEAD", "REVERT_HEAD", "refs/stash")
        if (admin / name).is_file()
    }
    return _git(work, "rev-parse", "HEAD").stdout, sequencer


async def _solve(stop, conflicts, config, *, intent, require_current):
    return [Resolution(c.path, "100644", b"kept both decisions\n", driver="model") for c in conflicts], None


@pytest.mark.parametrize("operation", ["merge", "rebase", "cherry-pick", "revert", "stash apply", "stash pop"])
def test_resolve_native_stop_never_advances(repo, operation, monkeypatch, capsys):
    head, sequencer = _stop(repo, operation)
    monkeypatch.setattr(resolve, "worker_resolutions", _solve)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 0
    assert _git(repo, "ls-files", "-u", "-z").stdout == b""
    assert _git(repo, "show", ":note.txt").stdout == b"kept both decisions\n"
    assert (repo / "note.txt").read_bytes() == b"kept both decisions\n"
    assert _git(repo, "rev-parse", "HEAD").stdout == head
    for name, original in sequencer.items():
        assert (repo / ".git" / name).read_bytes() == original
    if operation.startswith("stash"):
        assert "unknown operation" in capsys.readouterr().out
        assert _git(repo, "stash", "list").stdout


def test_preview_and_literal_directory_from_subdirectory(repo, monkeypatch, capsys):
    _stop(repo, "merge", ("unit/-draft.txt", "unit/deep/a.txt", "other.txt"))
    (repo / "app.py").write_text("staged\n")
    _git(repo, "add", "--", "app.py")
    (repo / "app.py").write_text("unstaged\n")
    (repo / "local.tmp").write_text("untracked\n")
    index = repo / ".git/index"
    initial = index.read_bytes(), index.stat().st_mtime_ns

    def no_model(*args, **kwargs):
        pytest.fail("preview contacted model or resolved credentials")

    monkeypatch.setattr(resolve, "worker_resolutions", no_model)
    monkeypatch.setattr(CommitConfig, "resolve_secrets", no_model)
    assert (
        asyncio.run(resolve.run_resolve(repo / "unit", CommitConfig(), paths=("-draft.txt", "deep"), dry_run=True)) == 0
    )
    output = capsys.readouterr().out
    assert "unit/-draft.txt" in output and "unit/deep/a.txt" in output and "other.txt" not in output
    assert all(word in output for word in ("base", "current", "incoming", "changed", "pending"))
    assert (index.read_bytes(), index.stat().st_mtime_ns) == initial
    assert not (repo / ".git/llm-git").exists()
    with pytest.raises(LgitError, match="escapes"):
        asyncio.run(resolve.run_resolve(repo / "unit", CommitConfig(), paths=("../../outside.txt",)))
    with pytest.raises(LgitError, match="literal selector"):
        asyncio.run(resolve.run_resolve(repo / "unit", CommitConfig(), paths=("*.txt",)))
    monkeypatch.setattr(resolve, "worker_resolutions", _solve)
    assert asyncio.run(resolve.run_resolve(repo / "unit/deep", CommitConfig(), paths=("../-draft.txt", "."))) == 0
    assert {p.partition(b"\t")[2] for p in _git(repo, "ls-files", "-uz").stdout.split(b"\0") if p} == {b"other.txt"}
    assert _git(repo, "show", ":app.py").stdout == b"staged\n"
    assert (repo / "app.py").read_bytes() == b"unstaged\n"
    assert (repo / "local.tmp").read_bytes() == b"untracked\n"


def test_crlf_worktree_gets_rendered_bytes_while_resolution_stages_canonical_lf(repo, monkeypatch):
    (repo / ".gitattributes").write_bytes(b"note.txt text eol=crlf\n")
    _git(repo, "add", ".gitattributes")
    _git(repo, "commit", "-qm", "use CRLF on checkout")
    head, _ = _stop(repo, "merge")
    monkeypatch.setattr(resolve, "worker_resolutions", _solve)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 0
    assert _git(repo, "show", ":note.txt").stdout == b"kept both decisions\n"
    assert (repo / "note.txt").read_bytes() == b"kept both decisions\r\n"
    assert _git(repo, "diff", "--exit-code", "--", "note.txt").returncode == 0
    assert _git(repo, "rev-parse", "HEAD").stdout == head


def test_diff_driver_and_unset_encoding_do_not_block_resolution(repo, monkeypatch):
    (repo / ".gitattributes").write_bytes(b"note.txt diff=python -working-tree-encoding\n")
    _git(repo, "add", ".gitattributes")
    _git(repo, "commit", "-qm", "diff driver")
    head, _ = _stop(repo, "merge")
    monkeypatch.setattr(resolve, "worker_resolutions", _solve)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 0
    assert _git(repo, "show", ":note.txt").stdout == b"kept both decisions\n"
    assert _git(repo, "rev-parse", "HEAD").stdout == head


def test_accepts_non_utf8_filename_literally(repo, monkeypatch):
    name = os.fsdecode(b"note-\xff.txt")
    try:
        (repo / name).touch()
    except OSError as exc:
        pytest.skip(f"filesystem does not support non-UTF-8 names: {exc}")
    _stop(repo, "merge", (name, "other.txt"))
    monkeypatch.setattr(resolve, "worker_resolutions", _solve)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig(), paths=(name,))) == 0
    assert _git(repo, "show", f":{name}").stdout == b"kept both decisions\n"
    assert b"other.txt" in _git(repo, "ls-files", "-uz").stdout


@pytest.mark.parametrize("edit", ["side selection", "partial", "absent", "mode"])
def test_work_already_underway_is_not_staged(repo, monkeypatch, edit):
    _stop(repo, "merge")
    path = repo / "note.txt"
    if edit == "side selection":
        path.write_bytes(_git(repo, "show", ":2:note.txt").stdout)
    elif edit == "partial":
        path.write_bytes(path.read_bytes().replace(b"current\n", b"manual while markers remain\n"))
    elif edit == "mode":
        path.chmod(0o755)
    else:
        path.unlink()
    index = (repo / ".git/index").read_bytes()
    expected = (path.read_bytes(), path.stat().st_mode) if path.exists() else None

    def no_model(*args, **kwargs):
        pytest.fail("manual work reached the model")

    monkeypatch.setattr(resolve, "worker_resolutions", no_model)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 2
    assert ((path.read_bytes(), path.stat().st_mode) if path.exists() else None) == expected
    assert (repo / ".git/index").read_bytes() == index


@pytest.mark.parametrize("race", ["bytes", "mode", "parent", "selected index", "operation", "index lock"])
def test_inflight_changes_are_never_overwritten(repo, tmp_path, monkeypatch, race):
    head, _ = _stop(repo, "merge", ("nested/note.txt",))
    path = repo / "nested/note.txt"
    external = tmp_path / "outside"
    external.mkdir()
    (external / "note.txt").write_bytes(b"outside\n")
    original = path.read_bytes()
    expected = original

    async def interleave(stop, conflicts, config, *, intent, require_current):
        nonlocal expected
        if race in {"bytes", "selected index"}:
            expected = b"user edit while worker was running\n"
            path.write_bytes(expected)
            if race == "selected index":
                _git(repo, "add", "--", "nested/note.txt")
        elif race == "mode":
            path.chmod(0o755)
        elif race == "parent":
            (repo / "nested").rename(repo / "moved")
            (repo / "nested").symlink_to(external, target_is_directory=True)
            expected = b"outside\n"
        elif race == "operation":
            (repo / ".git/MERGE_HEAD").unlink()
        else:
            (repo / ".git/index.lock").write_bytes(b"competitor")
        return await _solve(stop, conflicts, config, intent=intent, require_current=require_current)

    monkeypatch.setattr(resolve, "worker_resolutions", interleave)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 2
    assert path.read_bytes() == expected
    assert _git(repo, "rev-parse", "HEAD").stdout == head
    if race == "selected index":
        assert _git(repo, "show", ":nested/note.txt").stdout == expected
    else:
        assert b"nested/note.txt" in _git(repo, "ls-files", "-uz").stdout
    if race == "parent":
        assert (repo / "moved/note.txt").read_bytes() == original
        assert (external / "note.txt").read_bytes() == b"outside\n"
    if race == "index lock":
        assert (repo / ".git/index.lock").read_bytes() == b"competitor"


def test_unrelated_concurrent_staging_is_retained(repo, monkeypatch):
    _stop(repo, "merge")

    async def interleave(stop, conflicts, config, *, intent, require_current):
        (repo / "app.py").write_bytes(b"concurrent staged contents\n")
        _git(repo, "add", "--", "app.py")
        (repo / "app.py").write_bytes(b"concurrent worktree edit\n")
        return await _solve(stop, conflicts, config, intent=intent, require_current=require_current)

    monkeypatch.setattr(resolve, "worker_resolutions", interleave)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 0
    assert _git(repo, "show", ":app.py").stdout == b"concurrent staged contents\n"
    assert (repo / "app.py").read_bytes() == b"concurrent worktree edit\n"


def test_worktree_move_lost_race_restores_competing_file(repo, monkeypatch):
    _stop(repo, "merge")
    monkeypatch.setattr(resolve, "worker_resolutions", _solve)
    original_rename = os.rename
    injected = False

    def race(source, dest, **kwargs):
        nonlocal injected
        if dest == b"old" and not injected:
            injected = True
            (repo / "note.txt").write_bytes(b"last instant edit\n")
        return original_rename(source, dest, **kwargs)

    monkeypatch.setattr(resolve_install.os, "rename", race)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 2
    assert injected
    assert (repo / "note.txt").read_bytes() == b"last instant edit\n"
    assert b"note.txt" in _git(repo, "ls-files", "-uz").stdout
    assert not (repo / ".git/index.lock").exists()


def test_independent_success_survives_process_death_and_rerun(repo, monkeypatch):
    _stop(repo, "merge", ("a.txt", "b.txt"))
    original_b = (repo / "b.txt").read_bytes()

    async def partial(stop, conflicts, config, *, intent, require_current):
        return [Resolution(b"a.txt", "100644", b"independent result\n", driver="model")], "b needs context"

    monkeypatch.setattr(resolve, "worker_resolutions", partial)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 2
    assert _git(repo, "show", ":a.txt").stdout == b"independent result\n"
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio, os, sys
from pathlib import Path
from lgit import resolve, resolve_install
from lgit.config import CommitConfig
from lgit.rebase_types import Resolution
async def solve(stop, conflicts, config, *, intent, require_current):
    assert [c.path for c in conflicts] == [b"b.txt"]
    return [Resolution(b"b.txt", "100644", b"interrupted candidate\\n", driver="model")], None
orig = os.link
def crash(src, dest, **kw):
    result = orig(src, dest, **kw)
    if src == b"new" and dest == b"b.txt":
        os._exit(73)
    return result
resolve.worker_resolutions = solve
resolve_install.os.link = crash
raise SystemExit(asyncio.run(resolve.run_resolve(Path(sys.argv[1]), CommitConfig())))
""",
            str(repo),
        ],
        capture_output=True,
        check=False,
    )
    assert child.returncode == 73, child.stderr
    assert (repo / "b.txt").read_bytes() == b"interrupted candidate\n"
    assert (repo / ".git/index.lock").exists()

    async def resume(stop, conflicts, config, *, intent, require_current):
        assert [c.path for c in conflicts] == [b"b.txt"]
        assert (repo / "b.txt").read_bytes() == original_b
        assert intent == "keep both"
        return await _solve(stop, conflicts, config, intent=intent, require_current=require_current)

    monkeypatch.setattr(resolve, "worker_resolutions", resume)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig(), context="keep both")) == 0
    assert _git(repo, "show", ":a.txt").stdout == b"independent result\n"
    assert _git(repo, "show", ":b.txt").stdout == b"kept both decisions\n"
    assert not list(repo.glob(".lgit-resolve-*"))
    assert not (repo / ".git/index.lock").exists()


def test_conflicting_symlink_remains_unmerged_and_untouched(repo, monkeypatch):
    link = repo / "where"
    _git(repo, "branch", "-M", "current")
    for branch, target in (("current", "base"), ("incoming", "incoming"), ("current", "local")):
        if branch == "incoming":
            _git(repo, "switch", "-qc", branch)
        elif target == "local":
            _git(repo, "switch", "-q", branch)
        link.unlink(missing_ok=True)
        link.symlink_to(target)
        _git(repo, "add", "--", "where")
        _git(repo, "commit", "-qm", target)
    assert _git(repo, "merge", "incoming", check=False).returncode == 1
    original = os.readlink(link)

    def no_model(*args, **kwargs):
        pytest.fail("symlink must never reach a text worker")

    monkeypatch.setattr(resolve, "worker_resolutions", no_model)
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 2
    assert os.readlink(link) == original
    assert b"where" in _git(repo, "ls-files", "-uz").stdout


def test_filter_decline_does_not_invoke_clean_or_smudge(repo, tmp_path, monkeypatch):
    _commit(repo, b"note.txt filter=unsafe\n", (".gitattributes",), "attributes")
    _stop(repo, "merge")
    sentinel = tmp_path / "called"
    for direction in ("clean", "smudge", "process"):
        _git(repo, "config", f"filter.unsafe.{direction}", f"touch '{sentinel}'; cat")

    def no_model(*args, **kwargs):
        pytest.fail("filtered file reached the model")

    monkeypatch.setattr(resolve, "worker_resolutions", no_model)
    index = (repo / ".git/index").read_bytes()
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig(), dry_run=True)) == 0
    assert asyncio.run(resolve.run_resolve(repo, CommitConfig())) == 2
    assert not sentinel.exists()
    assert (repo / ".git/index").read_bytes() == index


def test_authorized_binary_add_add_generator_is_confined_to_selected_paths(repo, monkeypatch):
    if not (sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file()) and not shutil.which("bwrap"):
        pytest.skip("offline producer sandbox is not installed")
    _git(repo, "branch", "-M", "current")
    _commit(repo, b"artifact.json -text -diff -merge\n", (".gitattributes",), "binary attributes")
    _commit(repo, b"printf 'derived\\n' >artifact.json\n", ("build.sh",), "generator")
    _git(repo, "switch", "-qc", "incoming")
    _commit(repo, b"incoming\0artifact", ("artifact.json",), "incoming artifact")
    _git(repo, "switch", "-q", "current")
    _commit(repo, b"current\0artifact", ("artifact.json",), "current artifact")
    assert _git(repo, "merge", "incoming", check=False).returncode == 1
    artifact = (repo / "artifact.json").read_bytes()
    (repo / "app.py").write_bytes(b"unrelated manual work\n")
    dirty = _git(repo, "show", ":app.py").stdout
    entry = {
        "repo": str(repo),
        "argv": ["/bin/sh", "build.sh"],
        "sources": ["build.sh"],
        "outputs": ["artifact.json"],
        "allow_repo_code": True,
    }

    def no_model(*args, **kwargs):
        pytest.fail("declared generated artifact reached arbitrary model editing")

    monkeypatch.setattr(resolve, "worker_resolutions", no_model)
    default = CommitConfig(rebase_drivers=parse_rebase_drivers({"generators": [entry]}))
    assert asyncio.run(resolve.run_resolve(repo, default)) == 2
    config = CommitConfig(rebase_drivers=parse_rebase_drivers({"generators": [{**entry, "phases": ["resolve"]}]}))
    assert asyncio.run(resolve.run_resolve(repo, config, paths=("artifact.json",))) == 2
    assert (repo / "artifact.json").read_bytes() == artifact
    assert asyncio.run(resolve.run_resolve(repo, config, paths=("artifact.json", "build.sh"))) == 0
    assert _git(repo, "show", ":artifact.json").stdout == b"derived\n"
    assert (repo / "artifact.json").read_bytes() == b"derived\n"
    assert _git(repo, "show", ":app.py").stdout == dirty
    assert (repo / "app.py").read_bytes() == b"unrelated manual work\n"
