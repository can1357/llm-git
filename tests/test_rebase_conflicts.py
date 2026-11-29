from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from lgit import git
from lgit.errors import LgitError
from lgit.rebase_conflicts import apply_resolutions, stage_zero, unmerged
from lgit.rebase_journal import ConflictReceipt
from lgit.rebase_types import Plan, Resolution, Stop


def make_stop(
    repo: Path, tmp_path: Path, path: bytes, versions: tuple[bytes | None, bytes | None, bytes | None]
) -> Stop:
    head = git.get_head_hash(repo)
    entries = bytearray(b"0 " + b"0" * len(head) + b"\t" + path + b"\0")
    for slot, raw in enumerate(versions, 1):
        if raw is not None:
            oid = git.hash_blob(raw, repo)
            entries.extend(f"100644 {oid} {slot}\t".encode() + path + b"\0")
    git.run_git_bytes(["update-index", "-z", "--index-info"], cwd=repo, input_bytes=bytes(entries))
    state = tmp_path / "rx"
    state.mkdir(exist_ok=True)
    return Stop(repo, state, Plan(head, head, head, (), (), (), False, False, "replay"), "replay", head, unmerged(repo))


@pytest.mark.skipif(os.name == "nt", reason="Windows worktrees do not permit arbitrary Git byte names")
@pytest.mark.parametrize("path", [b"line\n\t.bin", b"line\n\xff\t.bin"])
def test_markerless_byte_path_resolved_without_touching_another_staged_file(
    repo: Path, tmp_path: Path, path: bytes
) -> None:
    before = (repo / "app.py").read_bytes()
    stop = make_stop(repo, tmp_path, path, (b"base\0", b"left\0", b"right\0"))
    (c,) = stop.conflicts
    assert c.path == path and c.incoming
    edit = Resolution(path, c.incoming.mode, oid=c.incoming.oid, driver="approved")
    try:
        (repo / os.fsdecode(path)).write_bytes(b"left\0")
    except OSError as exc:
        if exc.errno != errno.EILSEQ:
            raise
        # Filesystems such as APFS cannot materialize this valid index path. The writer
        # must leave its unmerged stages intact, not transcode it to a different filename.
        with pytest.raises(LgitError):
            apply_resolutions(stop, [edit])
        assert unmerged(repo) == stop.conflicts
        assert (repo / "app.py").read_bytes() == before
        return
    receipt = ConflictReceipt.open(stop)
    apply_resolutions(stop, [edit])
    receipt.note(stop, [edit])
    receipt.finish(Stop(repo, stop.state_dir, stop.plan, stop.phase, stop.original, unmerged(repo)))
    assert not unmerged(repo)
    assert (repo / os.fsdecode(path)).read_bytes() == b"right\0"
    assert stage_zero(repo, {path})[path] == c.incoming
    assert (repo / "app.py").read_bytes() == before


def test_stale_preimage_and_unrelated_manual_staging_cannot_be_advanced(repo: Path, tmp_path: Path) -> None:
    stop = make_stop(repo, tmp_path, b"scope.txt", (b"a\n", b"b\n", b"c\n"))
    ConflictReceipt.open(stop)
    (repo / "app.py").write_text("unrelated\n")
    git.run_git(["add", "app.py"], cwd=repo)
    with pytest.raises(LgitError, match="outside the pending conflict"):
        ConflictReceipt.open(stop)
    (repo / "scope.txt").write_text("user resolution\n")
    git.run_git(["add", "scope.txt"], cwd=repo)
    with pytest.raises(LgitError, match="preimage changed"):
        apply_resolutions(stop, [Resolution(b"scope.txt", "100644", b"stale worker reply\n")])
    assert git.run_git(["show", ":scope.txt"], cwd=repo).stdout == "user resolution\n"


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX symlinks")
def test_resolution_cannot_follow_a_worktree_symlink_ancestor(repo: Path, tmp_path: Path) -> None:
    path = b"nested/file"
    stop = make_stop(repo, tmp_path, path, (b"base", b"one", b"two"))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_bytes(b"original")
    (repo / "nested").symlink_to(outside, target_is_directory=True)
    with pytest.raises(LgitError, match="symlink ancestor"):
        apply_resolutions(stop, [Resolution(path, "100644", b"new")])
    assert (outside / "file").read_bytes() == b"original"
    assert unmerged(repo) == stop.conflicts


def test_dirty_overlay_accepts_delete_vs_unchanged_but_not_unresolved_markers(repo: Path, tmp_path: Path) -> None:
    stop = make_stop(repo, tmp_path, b"note", (b"old\n", b"edit\n", None))
    assert stop.conflicts[0].incoming is None
    with pytest.raises(LgitError, match="markers"):
        apply_resolutions(stop, [Resolution(b"note", "100644", b"<<<<<<< ours\nedit\n=======\n>>>>>>> theirs\n")])
    assert unmerged(repo) == stop.conflicts
    (repo / "note").write_text("edit\n")
    apply_resolutions(stop, [Resolution(b"note", None, driver="authorized deletion")])
    assert not (repo / "note").exists()
    assert not unmerged(repo)
    assert not stage_zero(repo, {b"note"})
