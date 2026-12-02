"""Model-tier behavior through real, local one-shot HTTP and private Git fixtures."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from base64 import b64encode
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from lgit import api, git
from lgit.config import CommitConfig
from lgit.rebase_oracle import Evidence, Ledger, ProtocolError, check_rulings, path_id
from lgit.rebase_producers import RecordCollision, RecordValue
from lgit.rebase_regions import checkpoint_regions
from lgit.rebase_reorder import ReorderEvidence, collect_reorder_evidence
from lgit.rebase_types import Conflict, Plan, Resolution, Stage, Stop
from lgit.rebase_workers import EditUnit, TextFilePacket, _verify_reply_watchers, resolve_records, resolve_workers

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")


def _git(root: Path, *args: str, check: bool = True) -> git.GitResult:
    return git.run_git(
        ["-c", "core.hooksPath=/dev/null", "-c", "rerere.enabled=false", "-c", "merge.conflictStyle=diff3", *args],
        cwd=root,
        check=check,
    )


def _commit(root: Path, message: str) -> str:
    _git(root, "add", "--", "a.txt", *(["b.txt"] if (root / "b.txt").is_file() else []))
    _git(root, "commit", "-q", "-m", message)
    return _git(root, "rev-parse", "HEAD").stdout.strip()


_MIDDLE = "".join(f"unrelated context line {i}\n" for i in range(12))


def _content(first: str, final: str) -> str:
    return first + "\n" + _MIDDLE + final + "\n"


def _fixture(
    tmp_path: Path,
    *,
    double: bool = False,
    delete_current: bool = False,
    versions: tuple[str, str, str] | None = None,
    merge_style: str = "diff3",
) -> tuple[Stop, str]:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    _git(work, "init", "-q")
    _git(work, "config", "user.name", "Rebase Test")
    _git(work, "config", "user.email", "rebase@example.invalid")
    _git(work, "config", "commit.gpgsign", "false")
    _git(work, "config", "core.autocrlf", "false")
    base_text, current_text, incoming_text = versions or (
        _content("default option", "base tail"),
        _content("rebased option", "base tail"),
        _content("incoming option", "incoming tail"),
    )
    files = [work / "a.txt", *([work / "b.txt"] if double else [])]
    for file in files:
        file.write_text(base_text)
    base = _commit(work, "original base")
    for file in files:
        if delete_current:
            file.unlink()
        else:
            file.write_text(current_text)
    target = _commit(work, "new base opinion")
    _git(work, "checkout", "-q", "--detach", base)
    for file in files:
        file.write_text(incoming_text)
    old = _commit(work, "original action has independently evidenced scope")
    (work / "a.txt").write_text(_content("later old action", "incoming tail"))
    later = _commit(work, "old later action")
    _git(work, "checkout", "-q", "--detach", target)
    assert _git(work, "-c", f"merge.conflictStyle={merge_style}", "cherry-pick", old, check=False).returncode != 0
    stages: dict[bytes, list[Stage | None]] = {}
    rows = git.run_git_bytes(["ls-files", "-u", "-z"], cwd=work).stdout.rstrip(b"\0").split(b"\0")
    for row in rows:
        meta, path = row.split(b"\t", 1)
        mode, oid, number = meta.decode().split()
        stages.setdefault(path, [None, None, None])[int(number) - 1] = Stage(mode, oid)
    conflicts = tuple(Conflict(path, *items) for path, items in stages.items())
    plan = Plan(later, base, target, (old, later), (), (), True, False, "replay")
    return Stop(work, state, plan, "replay", old, conflicts), later


class Provider:
    def __init__(self, respond: Callable[[dict[str, Any]], Any], *, simultaneous: int = 0) -> None:
        self.respond = respond
        self.barrier = threading.Barrier(simultaneous) if simultaneous else None
        self.requests: list[dict[str, Any]] = []
        self.connections: set[int] = set()
        self.prefixes: list[str] = []
        self.lock = threading.Lock()
        self.errors: list[Exception] = []

    @contextmanager
    def config(self) -> Iterator[CommitConfig]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                try:
                    assert self.path == "/v1/chat/completions"
                    body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                    text = body["messages"][-1]["content"]
                    prefix, _, delta = text.rpartition("\n\n")
                    data = json.loads(delta)
                    with owner.lock:
                        owner.connections.add(self.client_address[1])
                        idx = len(owner.requests)
                        owner.requests.append(data)
                        if prefix:
                            owner.prefixes.append(prefix)
                    if owner.barrier is not None and idx < owner.barrier.parties:
                        owner.barrier.wait(3)
                    result = owner.respond(data)
                    if isinstance(result, tuple):
                        result, finish_reason = result
                    else:
                        finish_reason = "stop"
                    content = result if isinstance(result, str) else json.dumps(result)
                    payload = json.dumps(
                        {
                            "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": 21,
                                "completion_tokens": 5,
                                "prompt_tokens_details": {"cached_tokens": 7},
                            },
                        }
                    ).encode()
                    status = 200
                except Exception as exc:
                    owner.errors.append(exc)
                    payload, status = b"fixture assertion failed", 500
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                yield CommitConfig(
                    api_base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    cache_enabled=False,
                    rebase_parallelism=2,
                    max_retries=1,
                    request_timeout_secs=4,
                    connect_timeout_secs=2,
                )
            finally:
                server.shutdown()
                thread.join()
        assert not self.errors


def _local(packet: dict[str, Any], *, off_marker: bool = False) -> dict[str, Any]:
    return {
        "edits": {
            region["id"]: {"text": "contract retained\n" if region["kind"] == "conflict" else "adapted tail\n"}
            for file in packet["files"]
            for region in file["regions"]
            if region["kind"] == "conflict" or (off_marker and region["kind"] == "projected")
        }
    }


def _question(family: str) -> dict[str, Any]:
    return {
        "ask": {
            "family": family,
            "question": f"Which {family} contract should survive?",
            "options": ["current authority", "incoming authority"],
        }
    }


def _oracle(request: dict[str, Any], outcomes: list[Any]) -> dict[str, Any]:
    return {"dossier_id": request["dossier_id"], "ledger_revision": request["ledger_revision"], "outcomes": outcomes}


def _rules(request: dict[str, Any]) -> dict[str, Any]:
    outcomes = []
    for family in request["families"]:
        outcomes.append(
            {
                "key": family["key"],
                "status": "rule",
                "decision": "Retain the shared contract",
                "required": ["Preserve both obligations"],
                "forbidden": ["Drop the current obligation"],
                "scope": family["members"],
                "evidence_refs": family["evidence_refs"],
                "watchers": [
                    {"file_id": fid, "op": "contains", "text": "contract retained\n"} for fid in family["members"]
                ],
            }
        )
    return _oracle(request, outcomes)


def test_real_transport_batches_files_then_checks_later_clean_action(tmp_path: Path) -> None:
    stop, later = _fixture(tmp_path, double=True)
    ruled = threading.Barrier(2)

    def respond(data: dict[str, Any]) -> Any:
        if "families" in data:
            assert len(data["families"]) == 1
            assert len(data["families"][0]["members"]) == 2
            assert len(data["families"][0]["questions"]) == 2
            assert any(later == row["oid"] for rows in data["future_relevant_actions"].values() for row in rows)
            return _rules(data)
        if rules := data["context"]["active_rulings"]:
            (file,) = data["files"]
            assert set(rules[0]["scope"]) == {path_id(b"a.txt"), path_id(b"b.txt")}
            assert file["id"] in rules[0]["scope"]
            ruled.wait(3)
            return _local(data, off_marker=True)
        return _question("common contract")

    provider = Provider(respond, simultaneous=2)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="preserve both"))
    assert reason is None
    assert {edit.path: edit.data for edit in edits} == {
        b"a.txt": _content("contract retained", "adapted tail").encode(),
        b"b.txt": _content("contract retained", "adapted tail").encode(),
    }
    assert len(provider.requests) == 5
    assert len(provider.connections) == 2
    assert len(Ledger(stop.state_dir).rules()) == 1
    assert b"<<<<<<<" in (stop.work / "a.txt").read_bytes()  # coordinator owns staging; proposed edits did not write
    for edit in edits:
        assert edit.data is not None
        (stop.work / edit.path.decode()).write_bytes(edit.data)
    accepted = _commit(stop.work, "accepted scoped resolution")
    assert not check_rulings(stop.work, stop.state_dir, stop.original or "", accepted)
    (stop.work / "a.txt").write_text(_content("later regression", "adapted tail"))
    clean = _commit(stop.work, "clean later regression")
    (failure,) = check_rulings(stop.work, stop.state_dir, later, clean)
    assert "a.txt" in failure and "contract retained" in failure


@pytest.mark.parametrize("fixed", [True, False])
def test_oracle_reply_gets_one_controller_authored_correction(tmp_path: Path, fixed: bool) -> None:
    stop, _ = _fixture(tmp_path)
    corrections: list[str] = []

    def respond(packet: dict[str, Any]) -> Any:
        if "families" in packet:
            answer = _rules(packet)
            if correction := packet.get("correction"):
                corrections.append(correction)
                if fixed:
                    return answer
            answer["outcomes"] *= 2
            return answer
        return _local(packet, off_marker=True) if packet["context"]["active_rulings"] else _question("shared contract")

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="preserve both"))
    (family,) = {request["families"][0]["key"] for request in provider.requests if "families" in request}
    assert corrections == [f"outcomes must hold exactly one object per family key: {family}"]
    if fixed:
        assert reason is None and edits
    else:
        assert not edits and reason and "Rebase oracle stopped: outcomes must hold" in reason
        assert not Ledger(stop.state_dir).rules()


@pytest.mark.parametrize("malformation", ["outside", "unknown", "duplicate-json", "side"])
def test_worker_fails_closed_without_oracle_for_malformed_or_out_of_scope_output(
    tmp_path: Path, malformation: str
) -> None:
    stop, _ = _fixture(tmp_path)
    original = (stop.work / "a.txt").read_bytes()

    def respond(packet: dict[str, Any]) -> Any:
        output = _local(packet)
        if malformation == "duplicate-json":
            return '{"edits":{},' + json.dumps(output)[1:]
        if malformation == "outside":
            output["edits"]["clean-line-7"] = {"text": "off-region\n"}
        elif malformation == "unknown":
            output["edits"]["region-unknown"] = "current"
        else:
            (alias,) = output["edits"]
            output["edits"][alias] = "stage-3"
        return output

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert not edits and reason and "worker stopped" in reason.lower()
    assert len(provider.requests) == (2 if malformation in {"side", "duplicate-json"} else 1)
    assert (stop.work / "a.txt").read_bytes() == original
    assert not (stop.state_dir / "model-ledger").exists()


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_reply_envelope_correction_after_a_ruling_keeps_its_constraints(tmp_path: Path, finish_reason: str) -> None:
    stop, _ = _fixture(tmp_path)

    def respond(packet: dict[str, Any]) -> Any:
        if "families" in packet:
            return _rules(packet)
        ruling = packet["context"]["active_rulings"]
        if not ruling:
            return _question("option selection")
        if feedback := packet.get("validation_feedback"):
            if finish_reason == "length":
                assert feedback["reply"].startswith("reply: output hit the token limit")
            else:
                assert (
                    feedback["reply"] == "edits: expected a JSON object keyed by the listed region aliases (not a list)"
                )
            assert ruling[0]["watchers"][0]["text"] == "contract retained\n"
            return _local(packet)
        response = _local(packet)
        if finish_reason == "stop":
            response["edits"] = [{"region_id": next(iter(response["edits"])), "text": "contract retained\n"}]
        return response, finish_reason

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert reason is None and len(provider.requests) == 4
    (result,) = edits
    assert result.data == _content("contract retained", "incoming tail").encode()


def test_end_of_file_replacement_keeps_the_final_newline(tmp_path: Path) -> None:
    stop, _ = _fixture(
        tmp_path,
        versions=(
            _content("base option", "base option"),
            _content("current option", "current option"),
            _content("incoming option", "incoming option"),
        ),
    )
    feedback: list[str] = []

    def respond(packet: dict[str, Any]) -> Any:
        output = _local(packet)
        if reply := packet.get("validation_feedback"):
            feedback.extend(reply.values())
            return output
        *_, last = output["edits"]
        output["edits"][last] = {"text": "contract retained"}
        return output

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert reason is None and feedback == ["replacement must keep the file's final newline"]
    (result,) = edits
    assert result.data == _content("contract retained", "contract retained").encode()


def test_region_retry_keeps_other_regions_and_returns_an_independent_file(tmp_path: Path) -> None:
    stop, _ = _fixture(
        tmp_path,
        double=True,
        versions=(
            _content("base option", "base option"),
            _content("current option", "current option"),
            _content("incoming option", "incoming option"),
        ),
    )
    rejected = ""
    rejected_lines: list[int] = []
    giving_up = True

    def respond(packet: dict[str, Any]) -> Any:
        nonlocal rejected
        (file,) = packet["files"]
        output = _local(packet)
        if file["id"] == path_id(b"b.txt"):
            assert "validation_feedback" not in packet
            return output
        if not rejected:
            _, rejected = output["edits"]
            rejected_lines.extend(file["regions"][1]["candidate_lines"])
            output["edits"][rejected] = {"text": "é" * 6_001}
        else:
            (region,) = file["regions"]
            assert region["candidate_lines"] == rejected_lines
            if giving_up:
                assert region["id"] == rejected
                assert packet["validation_feedback"][rejected] == "text: 12002 UTF-8 bytes; maximum 12000"
                output["edits"] = {}
            else:
                assert "validation_feedback" not in packet
        return output

    provider = Provider(respond)
    first, second = stop.conflicts
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
        assert reason and "missing required region" in reason
        (independent,) = edits
        assert independent.path == second.path and independent.data is not None
        assert b"<<<<<<<" in (stop.work / "a.txt").read_bytes()
        path = stop.work / "b.txt"
        path.write_bytes(independent.data)
        _git(stop.work, "add", "--", "b.txt")
        count = len(provider.requests)
        giving_up = False
        resumed = replace(stop, conflicts=(first,))
        edits, reason = asyncio.run(resolve_workers(resumed, resumed.conflicts, config, intent=""))
    assert reason is None
    (resolved,) = edits
    assert resolved.path == first.path
    assert resolved.data == _content("contract retained", "contract retained").encode()
    assert count == 3 and len(provider.requests) == 4


@pytest.mark.parametrize("line_count", [860, 1650])
def test_large_files_use_local_regions_and_a_bounded_pinned_lookup(tmp_path: Path, line_count: int) -> None:
    middle = "".join(f"stable unrelated line {index:04d} {'x' * 36}\n" for index in range(line_count))
    base = "base option\n" + middle + "const remoteApi = stable;\nbase tail\n"
    current = "current remoteApi option\n" + middle + "const remoteApi = stable;\nbase tail\n"
    incoming = "incoming option\n" + middle + "const remoteApi = stable;\nincoming remoteApi tail\n"
    stop, _ = _fixture(tmp_path, versions=(base, current, incoming))

    def respond(packet: dict[str, Any]) -> Any:
        (file,) = packet["files"]
        assert len(json.dumps(packet).encode()) < 7_000
        assert len(file["regions"]) == 2 and "candidate" not in file
        assert "stable unrelated line 0450" not in json.dumps(packet)
        if fact := packet["context"]["additional_evidence"]:
            assert fact["result"]["matches"] == [{"line": line_count + 1, "text": "const remoteApi = stable;"}]
            return _local(packet, off_marker=True)
        return {
            "ask": {
                "family": "caller API",
                "question": "What is the pinned declaration for remoteApi?",
                "lookup": {"op": "find_symbol", "oid": file["stages"][0]["oid"], "symbol": "remoteApi"},
            }
        }

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert reason is None and len(provider.requests) == 2
    (edit,) = edits
    assert edit.data == ("contract retained\n" + middle + "const remoteApi = stable;\nadapted tail\n").encode()


def test_authorized_oversized_ownership_lookup_escalates_without_resending_the_blob(tmp_path: Path) -> None:
    large_line = "unrelated " + ("z" * 11_000) + "\n"
    versions = tuple(first + "\n" + large_line + _MIDDLE + "tail\n" for first in ("base", "upstream", "local"))
    stop, _ = _fixture(tmp_path, versions=versions)

    def respond(packet: dict[str, Any]) -> Any:
        if "families" in packet:
            (family,) = packet["families"]
            assert family["questions"][0]["required_lookup"]["op"] == "read_blob"
            assert large_line.strip() not in json.dumps(packet)
            return _rules(packet)
        if packet["context"]["active_rulings"]:
            return _local(packet)
        (file,) = packet["files"]
        return {
            "ask": {
                "family": "ownership",
                "question": "Which action owns the local contract?",
                "options": ["feature owns it", "migration owns it"],
                "lookup": {"op": "read_blob", "oid": file["stages"][1]["oid"], "start": 1, "end": 2},
            }
        }

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="preserve the API boundary"))
    assert reason is None and len(provider.requests) == 3
    (resolved,) = edits
    assert resolved.data == b"contract retained\n" + large_line.encode() + _MIDDLE.encode() + b"tail\n"


def test_merge_style_conflicts_include_a_proven_ancestor_slice(tmp_path: Path) -> None:
    stop, _ = _fixture(tmp_path, merge_style="merge")
    assert b"|||||||" not in (stop.work / "a.txt").read_bytes()

    def respond(packet: dict[str, Any]) -> Any:
        (file,) = packet["files"]
        (marked,) = [region for region in file["regions"] if region["required"]]
        assert marked["slices"] == {
            "base": "default option\n",
            "current": "rebased option\n",
            "incoming": "incoming option\n",
        }
        return {"edits": {marked["id"]: "base"}}

    with Provider(respond).config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert reason is None
    (edit,) = edits
    assert edit.data == _content("default option", "incoming tail").encode()


_ROSTER_PREFIX = 'login-order "openai" \\\n\t"kept"'
_ROSTER_SUFFIX = ' "onward" \\\n\t"trailer"\n'
_ROSTER_CURRENT = ' "up\\"stream"'
_ROSTER_INCOMING = ' "in\\\\coming"'


@pytest.mark.parametrize("choice", ["current_then_incoming", "incoming_then_current"])
def test_transport_orders_same_gap_roster_insertions_without_regenerating_text(tmp_path: Path, choice: str) -> None:
    base, current, incoming = (
        _ROSTER_PREFIX + inserted + _ROSTER_SUFFIX for inserted in ("", _ROSTER_CURRENT, _ROSTER_INCOMING)
    )
    stop, _ = _fixture(tmp_path, versions=(base, current, incoming))
    prior: dict[str, Any] = {}

    def respond(packet: dict[str, Any]) -> Any:
        if prior:
            return prior
        (file,) = packet["files"]
        (region,) = file["regions"]
        assert choice in region["choices"]
        prior["edits"] = {region["id"]: choice}
        return prior

    provider = Provider(respond)
    with provider.config() as config:
        initial = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
        assert asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="")) == initial
        assert len(provider.requests) == 1
        stale, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="New ordering intent"))
    assert initial[1] is None
    (resolved,) = initial[0]
    order = (
        (_ROSTER_CURRENT, _ROSTER_INCOMING)
        if choice == "current_then_incoming"
        else (_ROSTER_INCOMING, _ROSTER_CURRENT)
    )
    assert resolved.data == (_ROSTER_PREFIX + "".join(order) + _ROSTER_SUFFIX).encode()
    assert not stale and reason and "unknown or stale region" in reason
    assert len(provider.requests) == 2


@pytest.mark.parametrize(
    ("base", "current", "incoming"),
    [
        ("one two three\n", "one current two three\n", "one incoming three\n"),
        ("one two three\n", "one current two three\n", "one two incoming three\n"),
        ("one two three\n", "one " + "é" * 1500 + " two three\n", "one incoming two three\n"),
    ],
    ids=("replacement", "different-gap", "truncated"),
)
def test_transport_rejects_unproven_insertion_orders(tmp_path: Path, base: str, current: str, incoming: str) -> None:
    stop, _ = _fixture(tmp_path, versions=(base, current, incoming))

    def respond(packet: dict[str, Any]) -> Any:
        (file,) = packet["files"]
        (region,) = file["regions"]
        assert not {"current_then_incoming", "incoming_then_current"}.intersection(region["choices"])
        return {"edits": {region["id"]: "current_then_incoming"}}

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert not edits and reason and "insertion order is not authorized" in reason
    assert len(provider.requests) == 2
    assert not (stop.state_dir / "worker-regions").exists()


def test_chunked_regions_preserve_crlf_and_a_missing_final_newline(tmp_path: Path) -> None:
    def text(side: str) -> str:
        return (
            "".join(
                f"{side} {index}\r\n" + "".join(f"unsigned separator {index}:{line}\r\n" for line in range(9))
                for index in range(15)
            )
            + "fixed final line"
        )

    base, current, incoming = (text(side) for side in ("base", "current", "incoming"))
    stop, _ = _fixture(tmp_path, versions=(base, current, incoming))

    def respond(packet: dict[str, Any]) -> Any:
        (file,) = packet["files"]
        return {"edits": {region["id"]: "current" for region in file["regions"] if region["required"]}}

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert reason is None and len(provider.requests) == 2
    (edit,) = edits
    assert edit.data == current.encode()


def test_stale_candidate_stops_before_feedback_or_region_persistence(tmp_path: Path) -> None:
    stop, _ = _fixture(tmp_path)

    def respond(packet: dict[str, Any]) -> Any:
        (stop.work / "a.txt").write_text("manual edit during the request\n")
        return {"edits": {}}

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert not edits and reason and "preimage changed" in reason
    assert len(provider.requests) == 1
    assert not (stop.state_dir / "worker-regions").exists()


def test_selected_worker_scope_does_not_authorize_other_unmerged_paths(tmp_path: Path) -> None:
    stop, _ = _fixture(
        tmp_path,
        double=True,
        versions=(
            _content("default option", "base tail"),
            _content("current option", "base tail"),
            _content("local option", "independent tail"),
        ),
    )

    def respond(packet: dict[str, Any]) -> Any:
        (file,) = packet["files"]
        assert file["id"] == path_id(b"b.txt")
        assert path_id(b"a.txt") not in packet["allowed_read_files"]
        assert all(region["kind"] == "conflict" for region in file["regions"])
        return _local(packet)

    with Provider(respond).config() as config:
        selected = next(c for c in stop.conflicts if c.path == b"b.txt")
        edits, reason = asyncio.run(resolve_workers(stop, [selected], config, intent="Only the selected path"))
    assert reason is None
    (edit,) = edits
    assert edit.path == b"b.txt" and edit.data == _content("contract retained", "independent tail").encode()


def test_need_user_persists_two_family_batch_and_context_resumes_without_rediscovery(tmp_path: Path) -> None:
    stop, _ = _fixture(tmp_path, double=True)

    def respond(data: dict[str, Any]) -> Any:
        if "families" in data:
            assert len(data["families"]) == 2
            if data["authorized_context"] == "":
                assert not data["previous_user_questions"]
                return _oracle(
                    data,
                    [
                        {"key": f["key"], "status": "need_user", "question": f"Choose for {f['contract']}"}
                        for f in data["families"]
                    ],
                )
            assert len(data["previous_user_questions"]) == 2
            return _rules(data)
        if data["context"]["active_rulings"]:
            return _local(data)
        return _question(data["files"][0]["display_path"].strip("'"))

    # The stable wire prefix is also checked separately from the changing request on a resumed batch.
    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
        assert edits == [] and reason and "Choose for a.txt" in reason and "Choose for b.txt" in reason
        saved_dossier = (stop.state_dir / "rebase-dossier.json").read_text()
        count = len(provider.requests)
        assert asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="")) == ([], reason)
        assert len(provider.requests) == count
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="Keep the shared contract"))
    assert reason is None and len(edits) == 2
    assert "families" in provider.requests[count]
    assert (stop.state_dir / "rebase-dossier.json").read_text() == saved_dossier
    assert len(provider.prefixes) == 2 and provider.prefixes[0] == provider.prefixes[1]
    assert [entry["revision"] for entry in Ledger(stop.state_dir).entries] == [1, 2]


def test_pending_contract_survives_installation_of_an_independent_group(tmp_path: Path) -> None:
    stop, _ = _fixture(tmp_path, double=True)
    question = "Which released default must remain active?"

    def respond(data: dict[str, Any]) -> Any:
        if "families" in data:
            (family,) = data["families"]
            assert family["members"] == [path_id(b"a.txt")]
            if not data["authorized_context"]:
                return _oracle(data, [{"key": family["key"], "status": "need_user", "question": question}])
            assert data["previous_user_questions"] == [{"key": family["key"], "question": question}]
            return _rules(data)
        (file,) = data["files"]
        if file["id"] == path_id(b"b.txt") or data["context"]["active_rulings"]:
            return _local(data)
        return _question("released default")

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
        assert reason and question in reason
        (edit,) = edits
        assert edit.path == b"b.txt" and edit.data is not None
        (stop.work / "b.txt").write_bytes(edit.data)
        _git(stop.work, "add", "--", "b.txt")
        resumed = replace(stop, conflicts=tuple(conflict for conflict in stop.conflicts if conflict.path != edit.path))
        assert asyncio.run(resolve_workers(resumed, resumed.conflicts, config, intent="")) == ([], reason)
        assert len(provider.requests) == 3
        edits, reason = asyncio.run(
            resolve_workers(resumed, resumed.conflicts, config, intent="Preserve the released default")
        )
    assert reason is None and [item.path for item in edits] == [b"a.txt"]
    assert len(provider.requests) == 5


@pytest.mark.parametrize("authorized", [True, False])
def test_worker_lookup_is_limited_to_one_read_only_evidence_round(tmp_path: Path, authorized: bool) -> None:
    stop, _ = _fixture(tmp_path)

    def respond(packet: dict[str, Any]) -> Any:
        if fact := packet["context"]["additional_evidence"]:
            assert fact["result"]["lines"] == "default option\n"
            return _local(packet)
        return {
            "ask": {
                "family": "baseline",
                "question": "What was the default?",
                "lookup": {
                    "op": "read_blob",
                    "oid": packet["files"][0]["stages"][0]["oid"] if authorized else "HEAD",
                    "start": 0,
                    "end": 1,
                },
            }
        }

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    if authorized:
        assert len(edits) == 1 and reason is None and len(provider.requests) == 2
    else:
        assert not edits and reason and "missing authorized context" in reason and len(provider.requests) == 1
        assert not (stop.state_dir / "rebase-dossier.json").exists()
    evidence = Evidence.gather(stop, [b"a.txt"])
    with pytest.raises(ProtocolError, match="unsupported"):
        evidence.lookup({"op": "shell", "command": "touch unexpected"}, {path_id(b"a.txt")})
    with pytest.raises(ProtocolError, match="unauthorized"):
        evidence.lookup(
            {"op": "diff", "old": stop.head, "new": stop.plan.source, "files": [path_id(b"../outside")]},
            {path_id(b"a.txt")},
        )
    assert not (stop.work / "unexpected").exists()


def test_normalized_collision_transmits_only_bound_presence_and_choices(tmp_path: Path) -> None:
    stop, _ = _fixture(tmp_path)
    collision = RecordCollision(
        "normalized-key",
        b"a.txt",
        ("provider", "model", "field"),
        RecordValue(True, None),
        RecordValue(False),
        RecordValue(True, 42),
    )

    def respond(request: dict[str, Any]) -> Any:
        assert len(request["families"]) == 1
        family = request["families"][0]
        fact = request["evidence_delta"][collision.key]
        assert fact["base"] == {"present": True, "value": None}
        assert fact["current"] == {"present": False}
        assert "default option" not in json.dumps(request)
        return _oracle(
            request,
            [
                {
                    "key": family["key"],
                    "status": "rule",
                    "decision": "Use new field value",
                    "required": ["Keep the model"],
                    "forbidden": [],
                    "scope": family["scope"],
                    "evidence_refs": [collision.key],
                    "watchers": [],
                    "record_choices": {collision.key: "incoming"},
                }
            ],
        )

    provider = Provider(respond)
    with provider.config() as config:
        assert asyncio.run(resolve_records(stop, [collision], config, intent="")) == ({collision.key: "incoming"}, None)
        assert asyncio.run(resolve_records(stop, [collision], config, intent="")) == ({collision.key: "incoming"}, None)
    assert len(provider.requests) == 1


def test_record_evidence_protocol_failure_pauses_instead_of_raising(tmp_path: Path) -> None:
    stop, _ = _fixture(tmp_path)
    unbound = replace(stop, original="HEAD")
    collision = RecordCollision(
        "normalized-key", b"a.txt", ("provider",), RecordValue(False), RecordValue(True, 1), RecordValue(True, 2)
    )

    choices, reason = asyncio.run(resolve_records(unbound, [collision], CommitConfig(), intent=""))

    assert choices == {} and reason == "Rebase oracle stopped: unbound commit ID"


def test_checkpoint_region_selects_migration_evidence_by_its_landed_text() -> None:
    landed = "let tray = Vec2::new(1, 2);\n"
    (region,) = checkpoint_regions("binding", landed, "", "", "")
    assert region.kind == "checkpoint" and region.sides[2] is None
    row = {"symbol": "Vec2", "kind": "definition"}
    migration = ReorderEvidence((), (row,), (), frozenset({"Vec2"}), frozenset(), False, ("contract",))
    packet = TextFilePacket(
        b"tray.rs",
        "f1",
        (None, landed, None),
        landed.encode(),
        landed,
        "oid",
        "100644",
        (region,),
        "binding",
        migration=migration,
    )

    wire = packet.wire([("r1", EditUnit(region.id, packet, region))])

    assert wire["upstream_migration"]["dependency_candidates"] == (row,)


@pytest.mark.parametrize("delete", [False, True])
def test_semantic_ruling_enables_only_the_exact_scoped_side_or_delete(tmp_path: Path, delete: bool) -> None:
    stop, _ = _fixture(tmp_path, delete_current=True)

    def respond(data: dict[str, Any]) -> Any:
        if "families" in data:
            (family,) = data["families"]
            (fid,) = family["members"]
            op = {"op": "delete"} if delete else {"op": "take_stage", "stage": 3}
            return _oracle(
                data,
                [
                    {
                        "key": family["key"],
                        "status": "rule",
                        "decision": "Determine ownership of the retired path",
                        "required": ["Honor the agreed path lifetime"],
                        "forbidden": [],
                        "scope": [fid],
                        "evidence_refs": family["evidence_refs"],
                        "watchers": [{"file_id": fid, "op": "missing" if delete else "present"}],
                        "choices": [{"file_id": fid, **op}],
                    }
                ],
            )
        assert not data["context"]["active_rulings"]
        assert data["files"][0]["regions"][0]["choices"] == []
        return _question("path retirement")

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert reason is None and len(provider.requests) == 2
    (edit,) = edits
    incoming = stop.conflicts[0].incoming
    assert incoming is not None
    assert (edit.mode, edit.oid, edit.data) == ((None, None, None) if delete else (incoming.mode, incoming.oid, None))


def test_reorder_ruling_adapts_a_clean_applied_api_use_but_not_unrelated_lines(repo, run_git, tmp_path: Path) -> None:
    from lgit.rebase_conflicts import unmerged
    from lgit.rebase_oracle import reorder_paths

    from test_rebase_reorder import _series

    path = "view.rs"
    stable = "".join(f"    let hold_{i} = 0;\n" for i in range(12))
    base = (
        "fn main(endpoint: Endpoint) {\n    let result = endpoint.older(false);\n"
        + stable
        + "    let fallback = endpoint.count + endpoint.offset;\n    let independent = 0;\n}\n"
    )
    migrated = base.replace("older(false)", "modern(false)")
    authored = (
        migrated.replace("modern(false)", "modern(true)")
        .replace("endpoint.count + endpoint.offset", "endpoint.modern()")
        .replace("independent = 0", "independent = 42")
    )
    plan = _series(
        repo,
        run_git,
        {path: base},
        {path: migrated, "endpoint.rs": "impl Endpoint {\n    pub fn modern(&self) -> usize { 0 }\n}\n"},
        {path: authored},
    )
    run_git(repo, "checkout", "--detach", plan.cut)
    assert run_git(repo, "cherry-pick", plan.source, check=False).returncode == 1
    stop = Stop(repo, tmp_path / "state", plan, "replay", plan.source, unmerged(repo))
    stop.state_dir.mkdir()
    proof = collect_reorder_evidence(stop, [path.encode()])

    def respond(packet: dict[str, Any]) -> Any:
        if "families" in packet:
            (family,) = packet["families"]
            fid = family["members"][0]
            feedback = packet.get("correction")
            assert packet["proposed_deferrals"][family["key"]] == [{"file_id": fid, "owner": plan.commits[0]}]
            if feedback:
                assert "omit whole-file side choices" in feedback
            return _oracle(
                packet,
                [
                    {
                        "key": family["key"],
                        "status": "rule",
                        "decision": "Keep the feature on the old endpoint API",
                        "required": ["Keep the feature flag and fallback"],
                        "forbidden": ["Bring forward the modern API"],
                        "scope": family["members"],
                        "evidence_refs": family["evidence_refs"],
                        "watchers": [
                            {"file_id": fid, "op": "absent", "text": "endpoint.modern", "through_action": plan.source}
                        ],
                        **({} if feedback else {"choices": [{"file_id": fid, "op": "take_stage", "stage": 2}]}),
                    }
                ],
            )
        (scoped,) = packet["files"]
        assert scoped["upstream_migration"]["local_crossings"][0]["after"] == plan.commits[0]
        marked, clean_use = scoped["regions"]
        assert marked["kind"] == "conflict" and clean_use["kind"] == "projected"
        assert clean_use["slices"]["current"] == "    let fallback = endpoint.modern();\n"
        assert clean_use["parent_api"] == "    let fallback = endpoint.count + endpoint.offset;\n"
        assert "independent = 42" in clean_use["after"]
        return {
            "edits": {
                marked["id"]: {"text": "    let result = endpoint.older(true);\n"},
                clean_use["id"]: "parent_api",
            }
        }

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="", reorder_evidence=proof))
    assert reason is None and len(provider.requests) == 3
    (resolved,) = edits
    assert (
        resolved.data
        == base.replace("older(false)", "older(true)").replace("independent = 0", "independent = 42").encode()
    )
    assert reorder_paths(stop.state_dir, plan.commits[0]) == {path.encode()}
    assert not reorder_paths(stop.state_dir, plan.source)


def test_rust_syntax_failure_retries_only_the_faulty_replacement(repo, run_git, tmp_path: Path) -> None:
    from lgit.rebase_conflicts import unmerged

    from test_rebase_reorder import _commit as write_commit

    path = "view.rs"

    def source(side: int) -> str:
        stable = "".join(f"    let hold_{i} = 0;\n" for i in range(12))
        return f"fn main() {{\n    let a = {side};\n{stable}    let b = {side};\n}}\n"

    base = write_commit(repo, run_git, "base", {path: source(0)})
    current = write_commit(repo, run_git, "target", {path: source(1)})
    run_git(repo, "checkout", "--detach", base)
    incoming = write_commit(repo, run_git, "incoming", {path: source(2)})
    run_git(repo, "checkout", "--detach", current)
    assert run_git(repo, "cherry-pick", incoming, check=False).returncode == 1
    plan = Plan(incoming, base, current, (incoming,), (), (), False, False, "replay")
    stop = Stop(repo, tmp_path / "state", plan, "replay", incoming, unmerged(repo))
    stop.state_dir.mkdir()
    faulty = ""

    def respond(packet: dict[str, Any]) -> Any:
        nonlocal faulty
        (file,) = packet["files"]
        if feedback := packet.get("validation_feedback"):
            (remaining,) = file["regions"]
            assert remaining["id"] == faulty
            assert "invalid Rust syntax at output byte range" in feedback[faulty]
            return {"edits": {faulty: "current"}}
        first, second = file["regions"]
        faulty = second["id"]
        return {"edits": {first["id"]: {"text": "    let a = 7;\n"}, faulty: {"text": "    let b = ;\n"}}}

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
    assert reason is None and len(provider.requests) == 2
    (edit,) = edits
    assert edit.data == source(1).replace("let a = 1;", "let a = 7;").encode()


def test_reorder_candidate_guard_rejects_dangling_clean_applied_fields(repo, run_git, tmp_path: Path) -> None:
    from lgit.rebase_conflicts import unmerged

    from test_rebase_reorder import _EVENT, _WHEEL, _WHEEL_AUTHORED, _WHEEL_MIGRATED, _series

    authored = _WHEEL_AUTHORED.replace("if t.tier == Tier::Row", "if t.over && t.tier == Tier::Row")
    path = "view.rs"
    plan = _series(
        repo,
        run_git,
        {path: _WHEEL, "driver.rs": _EVENT},
        {path: _WHEEL_MIGRATED, "driver.rs": _EVENT.replace("[f32; 2]", "gfx::Vec2")},
        {path: authored},
    )
    run_git(repo, "checkout", "--detach", plan.cut)
    assert run_git(repo, "cherry-pick", plan.source, check=False).returncode == 1
    stop = Stop(repo, tmp_path / "state", plan, "replay", plan.source, unmerged(repo))
    stop.state_dir.mkdir()
    before = (repo / path).read_bytes()
    proof = collect_reorder_evidence(stop, [path.encode()])

    def respond(packet: dict[str, Any]) -> Any:
        if "families" in packet:
            (family,) = packet["families"]
            return _oracle(
                packet,
                [
                    {
                        "key": family["key"],
                        "status": "rule",
                        "decision": "Use the replay parent's array",
                        "required": ["Use the original array binding"],
                        "forbidden": [],
                        "scope": family["members"],
                        "evidence_refs": family["evidence_refs"],
                        "watchers": [{"file_id": path_id(path.encode()), "op": "contains", "text": "let [dx, dy]"}],
                    }
                ],
            )
        (scoped,) = packet["files"]
        edits = {}
        for region in scoped["regions"]:
            if region["kind"] == "conflict":
                text = region["slices"]["incoming"].replace("let d = ev.delta;", "let [dx, dy] = ev.delta;")
                edits[region["id"]] = {"text": text}
            elif region["required"]:
                edits[region["id"]] = "keep"
        return {"edits": edits}

    provider = Provider(respond)
    with provider.config() as config:
        edits, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="", reorder_evidence=proof))
    assert not edits and reason and "unavailable upstream API" in reason
    assert len(provider.requests) == 3
    assert (repo / path).read_bytes() == before


def test_only_validated_exact_worker_regions_are_reused_on_continuation(tmp_path: Path) -> None:
    stop, _ = _fixture(tmp_path)
    previous: dict[str, Any] = {}
    replaying = False

    def respond(packet: dict[str, Any]) -> Any:
        if replaying:
            return previous
        response = _local(packet)
        previous.update(response)
        return response

    provider = Provider(respond)
    with provider.config() as config:
        result = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent=""))
        assert len(result[0]) == 1 and result[1] is None
        assert asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="")) == result
        assert len(provider.requests) == 1

        replaying = True
        stale, reason = asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="New human context"))
        assert not stale and reason and "unknown or stale region" in reason
        assert len(provider.requests) == 2

        replaying = False
        assert asyncio.run(resolve_workers(stop, stop.conflicts, config, intent="New human context")) == result
        assert len(provider.requests) == 3


def test_command_resumes_semantic_question_and_publishes_the_resolved_commit(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lgit.cli import main

    monkeypatch.setenv("LGIT_REBASE_ISOLATION", "independent")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    branch = _git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    file = repo / "a.txt"
    file.write_text(_content("default option", "base tail"))
    _commit(repo, "original base")
    _git(repo, "switch", "-qc", "destination")
    file.write_text(_content("rebased option", "base tail"))
    target = _commit(repo, "different default upstream")
    _git(repo, "switch", "-q", branch)
    file.write_text(_content("incoming option", "incoming tail"))
    old = _commit(repo, "local default and independent tail change")

    def respond(data: dict[str, Any]) -> Any:
        if "families" in data:
            if not data["authorized_context"]:
                return _oracle(
                    data,
                    [
                        {
                            "key": data["families"][0]["key"],
                            "status": "need_user",
                            "question": "Which default applies to this branch?",
                        }
                    ],
                )
            return _rules(data)
        return _local(data) if data["context"]["active_rulings"] else _question("default selection")

    provider = Provider(respond)
    with provider.config() as cfg:
        config = tmp_path / "local.toml"
        config.write_text(
            f'api_base_url = "{cfg.api_base_url}"\ncache_enabled = false\nmax_retries = 1\n'
            'rebase_worker_model = "worker-model"\nrebase_oracle_model = "oracle-model"\n'
        )
        cmd = ["rebase", "--dir", str(repo), "--config", str(config)]
        assert main([*cmd, "destination"]) == 2
        (journal,) = (repo / ".git/llm-git/rebase").glob("*/transaction.json")
        assert "Which default" in json.loads(journal.read_bytes())["reason"]
        assert _git(repo, "rev-parse", "HEAD").stdout.strip() == old
        assert main([*cmd, "--continue", "--context", "Retain the shared contract"]) == 0
        assert not journal.exists()
        assert _git(repo, "rev-parse", "HEAD^").stdout.strip() == target
        assert _git(repo, "show", "HEAD:a.txt").stdout == _content("contract retained", "incoming tail")
        assert file.read_text() == _content("contract retained", "incoming tail")
        assert _git(repo, "status", "--porcelain").stdout == ""


def test_empty_work_has_no_cache_client_or_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stop, _ = _fixture(tmp_path)

    def forbidden(*_: Any, **__: Any) -> None:
        pytest.fail("model tier activated without unresolved evidence")

    monkeypatch.setattr(api, "oneshot_pool", forbidden)
    monkeypatch.setattr(api.llm_cache.LlmCache, "init", forbidden)
    config = CommitConfig(rebase_judge_min_files=6)
    assert asyncio.run(resolve_workers(stop, [], config, intent="")) == ([], None)
    assert asyncio.run(resolve_records(stop, [], config, intent="")) == ({}, None)
    assert not (stop.state_dir / "rebase-dossier.json").exists()


def test_reply_watchers_hold_a_confirmed_endpoint_exactly_like_the_committed_check(tmp_path: Path) -> None:
    stop, _ = _fixture(tmp_path)
    assert stop.original is not None
    fid = path_id(b"a.txt")
    endpoint = _content("confirmed endpoint", "incoming tail").encode()
    drifted = _content("drifted endpoint", "incoming tail").encode()
    rule = {
        "id": "endpoint-rule",
        "key": "endpoint",
        "contract": "Keep the confirmed endpoint",
        "original": stop.original,
        "scope": [fid],
        "paths": {fid: b64encode(b"a.txt").decode()},
        "watchers": [{"file_id": fid, "op": "present", "from_action": stop.original}],
        "endpoint_entries": {fid: {"mode": "100644", "oid": git.hash_blob(endpoint, stop.work)}},
    }
    Ledger(stop.state_dir).append({"identity": "endpoint", "rules": [rule]})
    (stop.state_dir / "rebase-dossier.json").write_text(json.dumps({"action_index": list(stop.plan.commits)}))
    # A present but different file satisfies the watcher's op; only the exact endpoint entry holds.
    with pytest.raises(ProtocolError, match="endpoint-rule"):
        _verify_reply_watchers(stop, Resolution(b"a.txt", "100644", drifted), [rule])
    _verify_reply_watchers(stop, Resolution(b"a.txt", "100644", endpoint), [rule])
    for data, failures in ((drifted, 1), (endpoint, 0)):
        (stop.work / "a.txt").write_bytes(data)
        candidate = _commit(stop.work, "candidate")
        assert len(check_rulings(stop.work, stop.state_dir, stop.original, candidate)) == failures
