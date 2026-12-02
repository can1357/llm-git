import os
import subprocess
from pathlib import Path

import pytest
from lgit.rebase_workspace_git import seed_objects

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")


def git(root: Path, *args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], cwd=root, input=data, capture_output=True, check=True).stdout


def test_seed_keeps_borrowed_history_and_local_loose_blobs_after_source_removal(repo: Path, tmp_path: Path) -> None:
    git(repo, "repack", "-adq")
    head = git(repo, "rev-parse", "HEAD").strip().decode()
    borrowed, intermediate, owned = (tmp_path / name for name in ("borrowed", "intermediate", "owned"))
    for root in (borrowed, intermediate, owned):
        root.mkdir()
        git(root, "init", "--bare", "-q")
    for borrower, pool in ((intermediate, repo / ".git"), (borrowed, intermediate)):
        (borrower / "objects/info/alternates").write_text(
            os.path.relpath(pool / "objects", borrower / "objects") + "\n"
        )
    local = git(borrowed, "hash-object", "-w", "--stdin", data=b"staged only\x00").strip().decode()
    assert seed_objects(borrowed / "objects", owned / "objects")
    for original in (borrowed / "objects", intermediate / "objects", repo / ".git/objects"):
        original.rename(original.with_name("old-objects"))
    assert git(owned, "show", f"{head}:app.py") == (repo / "app.py").read_bytes()
    assert git(owned, "cat-file", "blob", local) == b"staged only\x00"
    assert not (owned / "objects/info/alternates").exists()


def test_remote_alternates_do_not_become_authority_for_private_replay(repo: Path, tmp_path: Path) -> None:
    private = tmp_path / "private"
    private.mkdir()
    git(private, "init", "--bare", "-q")
    (repo / ".git/objects/info/http-alternates").write_text("https://example.invalid/objects\n")
    assert not seed_objects(repo / ".git/objects", private / "objects")
    assert not (private / "objects/info/http-alternates").exists()
