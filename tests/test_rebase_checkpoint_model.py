"""Review committed checkpoints through the real one-shot provider transport."""

from __future__ import annotations

import asyncio
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from lgit.config import CommitConfig
from lgit.rebase_checkpoint_model import review_checkpoint
from lgit.rebase_oracle import Ledger, check_ruling_index, check_rulings, path_id
from lgit.rebase_types import Plan, Stage

from test_rebase_workers import Provider, _content, _git, _oracle

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")

_PATH = b"a.txt"
_FID = path_id(_PATH)
_REASON = "Replay lost the original endpoint contract"


def _checkpoint(tmp_path: Path, *, mixed: bool = False, deleted: bool = False) -> tuple[Path, Path, Plan, str]:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    _git(work, "init", "-q")
    _git(work, "config", "user.name", "Checkpoint Test")
    _git(work, "config", "user.email", "checkpoint@example.invalid")
    _git(work, "config", "commit.gpgsign", "false")
    path = work / "a.txt"
    path.write_text(_content("base endpoint", "base tail"))
    (work / "b.txt").write_text("old sibling contract\n")
    _git(work, "add", ".")
    _git(work, "commit", "-qm", "Original parent")
    base = _git(work, "rev-parse", "HEAD").stdout.strip()
    if mixed:
        path.write_text(_content("base endpoint", "independent upstream tail"))
    (work / "upstream.txt").write_text("independent upstream file\n")
    _git(work, "add", ".")
    _git(work, "commit", "-qm", "Rebased parent")
    target = _git(work, "rev-parse", "HEAD").stdout.strip()
    _git(work, "checkout", "-q", "--detach", base)
    if deleted:
        path.unlink()
    else:
        path.write_text(_content("original endpoint", "base tail"))
    (work / "b.txt").write_text("new sibling contract\n")
    _git(work, "add", "-A")
    _git(work, "commit", "-qm", "Own the endpoint contract and related sibling")
    original = _git(work, "rev-parse", "HEAD").stdout.strip()
    _git(work, "checkout", "-q", "--detach", target)
    _git(work, "cherry-pick", original)  # Native Git reports no conflict.
    path.write_text(_content("drifted endpoint", "independent upstream tail" if mixed else "base tail"))
    _git(work, "add", "a.txt")
    _git(work, "commit", "-q", "--amend", "--no-edit")
    return work, state, Plan(original, base, target, (original,), (), (), True, False, "replay"), original


def _rule(request: dict[str, Any], *, text: str | None, choice: str | None = None) -> Any:
    (family,) = request["families"]
    watcher = {"op": "contains", "text": text} if text is not None else {"op": "missing"}
    return _oracle(
        request,
        [
            {
                "key": family["key"],
                "status": "rule",
                "decision": "The pinned action owns the reviewed endpoint contract",
                "required": ["Follow the scoped endpoint ownership"],
                "forbidden": [],
                "scope": [_FID],
                "evidence_refs": [_FID],
                "watchers": [{"file_id": _FID, **watcher}],
                **({"choices": {_FID: choice}} if choice else {}),
            }
        ],
    )


@pytest.mark.parametrize("op", ["take_projection", "keep", "delete"])
def test_review_exact_checkpoint_projection_without_a_worker(tmp_path: Path, op: str) -> None:
    work, state, plan, original = _checkpoint(tmp_path, deleted=op == "delete")
    head = _git(work, "rev-parse", "HEAD").stdout.strip()
    old_oid = _git(work, "rev-parse", f"{original}:a.txt").stdout.strip() if op == "take_projection" else None
    current_oid = _git(work, "rev-parse", "HEAD:a.txt").stdout.strip()

    def respond(request: dict[str, Any]) -> Any:
        action = request["current_action_and_parent_map"]
        assert action["verification_reason"] == _REASON
        assert action["committed_projections"] == {
            "checkpoint": head,
            "original_action": original,
            "original_parent_1": plan.cut,
            "rebased_parent_1": plan.target,
        }
        file = request["evidence_delta"][_FID]
        assert file["projections"]["checkpoint"]["oid"] == current_oid
        sibling = request["evidence_delta"][path_id(b"b.txt")]
        assert "+new sibling contract" in sibling["original_delta_excerpt"]
        choice = "keep" if op == "keep" else "original_action"
        assert choice in file["oracle_choices"]
        text = {"take_projection": "original endpoint", "keep": "drifted endpoint", "delete": None}[op]
        return _rule(request, text=text, choice=choice)

    with Provider(respond).config() as config:
        resolutions, reason = asyncio.run(
            review_checkpoint(work, state, plan, original, [_PATH], _REASON, config, intent="")
        )
    assert reason is None
    (result,) = resolutions
    assert result.path == _PATH and result.expected == Stage("100644", current_oid)
    assert (result.mode, result.oid, result.data) == (
        None if op == "delete" else "100644",
        current_oid if op == "keep" else old_oid,
        None,
    )
    assert _git(work, "status", "--porcelain").stdout == ""
    assert _git(work, "rev-parse", "HEAD").stdout.strip() == head


@pytest.mark.parametrize("off_scope", [False, True])
def test_checkpoint_worker_can_mix_scoped_content_but_cannot_rewrite_upstream_tail(
    tmp_path: Path, off_scope: bool
) -> None:
    work, state, plan, original = _checkpoint(tmp_path, mixed=True)
    current_oid = _git(work, "rev-parse", "HEAD:a.txt").stdout.strip()

    def respond(request: dict[str, Any]) -> Any:
        if "families" in request:
            return _rule(request, text="adapted endpoint")
        (file,) = request["files"]
        (region,) = file["regions"]
        assert region["slices"] == {
            "base": "base endpoint\n",
            "current": "drifted endpoint\n",
            "incoming": "original endpoint\n",
        }
        return {"edits": {"independent-upstream-tail" if off_scope else region["id"]: {"text": "adapted endpoint\n"}}}

    with Provider(respond).config() as config:
        edits, reason = asyncio.run(review_checkpoint(work, state, plan, original, [_PATH], _REASON, config, intent=""))
    if off_scope:
        assert not edits and reason and "outside" in reason
        assert not Ledger(state).rules()
    else:
        assert reason is None
        (edit,) = edits
        assert edit.expected == Stage("100644", current_oid)
        assert edit.data == _content("adapted endpoint", "independent upstream tail").encode()
    assert (work / "a.txt").read_text() == _content("drifted endpoint", "independent upstream tail")


def _last_writer(tmp_path: Path) -> tuple[Path, Path, Plan, str, str, str]:
    work, state, plan, original = _checkpoint(tmp_path)
    checkpoint = _git(work, "rev-parse", "HEAD").stdout.strip()
    _git(work, "checkout", "-q", "--detach", original)
    (work / "a.txt").write_text(_content("released endpoint", "base tail"))
    _git(work, "add", "--", "a.txt")
    _git(work, "commit", "-qm", "Later action establishes release behavior")
    source = _git(work, "rev-parse", "HEAD").stdout.strip()
    wanted = _git(work, "rev-parse", f"{source}:a.txt").stdout.strip()
    _git(work, "checkout", "-q", "--detach", checkpoint)
    plan = replace(plan, source=source, commits=(original, source), order=(source, original), pure_reorder=True)
    return work, state, plan, original, checkpoint, wanted


@pytest.mark.parametrize("confirm", [True, False])
def test_last_writer_confirmation_binds_the_exact_blob_without_another_worker(tmp_path: Path, confirm: bool) -> None:
    work, state, plan, original, checkpoint, wanted = _last_writer(tmp_path)

    def respond(request: dict[str, Any]) -> Any:
        fact = request["evidence_delta"][_FID]
        assert fact["oracle_choices"] == ["reorder_tip"] and fact["projections"]["reorder_tip"]["oid"] == wanted
        assert request["endpoint_confirmation"]["entries"][_FID] == {"mode": "100644", "oid": wanted}
        return {"confirm": True} if confirm else {"confirm": False, "question": "Does this writer own the endpoint?"}

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(review_checkpoint(work, state, plan, original, [_PATH], _REASON, config, intent=""))
    assert len(provider.requests) == 1
    if confirm:
        assert not reason and len(edits) == 1 and edits[0].oid == wanted and edits[0].data is None
        editable: set[bytes] = set()
        (violation,) = check_rulings(work, state, original, checkpoint, failed_paths=editable)
        assert "exact endpoint" in violation and not editable
        assert check_rulings(work, state, original, plan.source) == []
        assert check_rulings(work, state, plan.order[0], checkpoint) == []
        _git(work, "rm", "--cached", "--", "a.txt")
        assert check_ruling_index(work, state) == []
    else:
        assert not edits and reason and "Does this writer own" in reason


def test_pure_reorder_tip_projection_requires_a_crossed_path_and_its_last_writer(tmp_path: Path) -> None:
    work, state, plan, original, checkpoint, wanted = _last_writer(tmp_path)

    def respond(request: dict[str, Any]) -> Any:
        (family,) = request["families"]
        other = path_id(b"b.txt")
        evidence = request["evidence_delta"]
        restore = "reorder_tip"
        assert evidence[_FID]["projections"]["reorder_tip"]["oid"] == wanted
        assert restore in evidence[_FID]["oracle_choices"]
        assert "reorder_tip" not in evidence[other]["projections"]
        assert restore not in evidence[other]["oracle_choices"]
        if feedback := request.get("correction"):
            listed = ", ".join(evidence[_FID]["oracle_choices"])
            assert feedback == f"{family['key']}: choices.{_FID}: choose one listed role: {listed}"
            choice = restore
        else:
            choice = "take_stage"
        return _oracle(
            request,
            [
                {
                    "key": family["key"],
                    "status": "rule",
                    "decision": "Restore the released endpoint at its last replayed writer",
                    "required": ["Retain the pinned release endpoint"],
                    "forbidden": [],
                    "scope": [_FID, other],
                    "evidence_refs": [_FID],
                    "watchers": [{"file_id": _FID, "op": "contains", "text": "released endpoint"}],
                    "choices": {_FID: choice, other: "keep"},
                    "reorder_restore": [{"file_id": _FID, "owner": original}],
                }
            ],
        )

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(
            review_checkpoint(work, state, plan, original, [_PATH, b"b.txt"], _REASON, config, intent="")
        )
    assert reason is None and len(provider.requests) == 2
    assert {edit.path: edit.oid for edit in edits} == {
        _PATH: wanted,
        b"b.txt": _git(work, "rev-parse", "HEAD:b.txt").stdout.strip(),
    }
    assert _git(work, "rev-parse", "HEAD").stdout.strip() == checkpoint


def test_checkpoint_retries_only_its_rejected_region_under_the_same_ruling(tmp_path: Path) -> None:
    work, state, plan, original = _checkpoint(tmp_path)
    region_id = ""

    def respond(request: dict[str, Any]) -> Any:
        nonlocal region_id
        if "families" in request:
            return _rule(request, text="adapted endpoint")
        (file,) = request["files"]
        (region,) = file["regions"]
        if not region_id:
            region_id = region["id"]
            return {"edits": {region_id: {"text": "wrong endpoint\n"}}}
        assert region["id"] == region_id
        (failed_id,) = request["validation_feedback"]
        assert failed_id == region_id and "required ruling watcher" in request["validation_feedback"][failed_id]
        return {"edits": {region_id: {"text": "adapted endpoint\n"}}}

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(review_checkpoint(work, state, plan, original, [_PATH], _REASON, config, intent=""))
        assert reason is None
        (edit,) = edits
        assert edit.data == _content("adapted endpoint", "base tail").encode()
    assert len(provider.requests) == 3
    assert len(Ledger(state).rules()) == 1


def test_checkpoint_need_user_stays_scoped_and_resumes_with_context(tmp_path: Path) -> None:
    work, state, plan, original = _checkpoint(tmp_path)
    question = "Which endpoint should the released client retain?"

    def respond(request: dict[str, Any]) -> Any:
        if not request["authorized_context"]:
            (family,) = request["families"]
            return _oracle(request, [{"key": family["key"], "status": "need_user", "question": question}])
        assert request["previous_user_questions"][0]["question"] == question
        return _rule(request, text="original endpoint", choice="original_action")

    def review(config: CommitConfig, intent: str = "") -> Any:
        return asyncio.run(review_checkpoint(work, state, plan, original, [_PATH], _REASON, config, intent=intent))

    provider = Provider(respond)
    with provider.config() as config:
        pending = review(config)
        assert not pending[0] and pending[1] and question in pending[1]
        assert review(config) == pending
        edits, reason = review(config, "The released client still uses the original endpoint")
    assert edits and reason is None
    assert len(provider.requests) == 2


@pytest.mark.parametrize("change", ["worktree", "index", "head"])
def test_checkpoint_discards_oracle_reply_if_preimage_changes_during_await(tmp_path: Path, change: str) -> None:
    work, state, plan, original = _checkpoint(tmp_path)

    def respond(request: dict[str, Any]) -> Any:
        if change == "head":
            _git(work, "commit", "-qm", "Unexpected clean checkpoint", "--allow-empty")
        else:
            (work / "a.txt").write_text("changed during the request\n")
            if change == "index":
                _git(work, "add", "a.txt")
        return _rule(request, text="original endpoint", choice="original_action")

    with Provider(respond).config() as config:
        edits, reason = asyncio.run(review_checkpoint(work, state, plan, original, [_PATH], _REASON, config, intent=""))
    assert not edits and reason and "changed" in reason
    assert not Ledger(state).rules()


def test_checkpoint_cannot_accept_a_new_ruling_that_overwrites_a_previous_watcher(tmp_path: Path) -> None:
    work, state, plan, original = _checkpoint(tmp_path)

    def respond(request: dict[str, Any]) -> Any:
        if request["authorized_context"]:
            assert request["accepted_rulings"][0]["watchers"][0]["text"] == "original endpoint"
            return _rule(request, text="drifted endpoint", choice="keep")
        return _rule(request, text="original endpoint", choice="original_action")

    with Provider(respond).config() as config:
        edits, reason = asyncio.run(review_checkpoint(work, state, plan, original, [_PATH], _REASON, config, intent=""))
        assert edits and reason is None
        edits, reason = asyncio.run(
            review_checkpoint(
                work, state, plan, original, [_PATH], _REASON, config, intent="Consider retaining the drift"
            )
        )
    assert not edits and reason and "contradicts required watcher" in reason
    (previous_rule,) = Ledger(state).rules()
    assert previous_rule["watchers"][0]["text"] == "original endpoint"
