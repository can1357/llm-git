from __future__ import annotations

from pathlib import Path

import pytest
from lgit import git
from lgit.rebase_oracle import (
    Evidence,
    Family,
    Ledger,
    ProtocolError,
    _dossier,
    _dossier_index,
    _ruling,
    canonical,
    check_rulings,
    encode_path,
    path_id,
)
from lgit.rebase_types import Conflict, LiveOperation, Plan, Stage, Stop


def _git(work: Path, *args: str, data: bytes | None = None) -> bytes:
    return git.run_git_bytes(args, cwd=work, input_bytes=data).stdout


def test_dossier_reaches_pinned_actions_on_both_sides_of_a_long_graph(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    _git(work, "init", "-q")
    stream = bytearray()
    next_mark = 0
    code = b"def build_widget():\n    return True\n"

    def commit(
        ref: str,
        title: str,
        parent: int | None = None,
        *,
        files: dict[str, bytes] | None = None,
        rename: str = "",
        merge: int | None = None,
    ) -> int:
        nonlocal next_mark
        next_mark += 1
        stream.extend(
            f"commit refs/heads/{ref}\nmark :{next_mark}\ncommitter Test <test@example.invalid> 1 +0000\n"
            f"data {len(title)}\n{title}\n".encode()
        )
        if parent is not None:
            stream.extend(f"from :{parent}\n".encode())
        if merge is not None:
            stream.extend(f"merge :{merge}\n".encode())
        for path, content in (files or {}).items():
            stream.extend(f"M 100644 inline {path}\ndata {len(content)}\n".encode() + content + b"\n")
        if rename:
            stream.extend(f"R {rename}\n".encode())
        stream.extend(b"\n")
        return next_mark

    base = commit("base", "base", files={"src/widget.py": code})
    early = commit(
        "local",
        "Assert widget contract independently",
        base,
        files={"checks/smoke.py": b"assert build_widget()\n"},
    )
    for i in range(130):
        commit("local", f"Local history before action {i}")
    current = commit("local", "Preserve widget contract", files={"src/widget.py": code + b"\n# current action\n"})
    for i in range(130):
        commit("local", f"Local history after action {i}")
    late = commit(
        "local",
        "Integrate widget in the separate client",
        files={"client/invoke.py": b"result = build_widget()\n", "secret.txt": b"not related"},
    )
    last = commit("local", "Document the widget return", files={"src/widget.py": code + b"\n# later action\n"})
    upstream_call = commit(
        "upstream",
        "Add upstream widget caller",
        base,
        files={"adapter/hooks.py": b"build_widget()\n"},
    )
    for i in range(130):
        upstream_parent = commit("upstream", f"Independent upstream history {i}")
    side = commit("upstream-side", "Independent side parent", base)
    renamed = commit(
        "upstream",
        "Move widget implementation to the new core layout",
        rename="src/widget.py core/service.py",
        merge=side,
    )
    live = commit("live", "UNPINNED live ref movement", base, files={"src/widget.py": b"build_widget_live()\n"})
    marks = tmp_path / "marks"
    _git(work, "fast-import", "--quiet", f"--export-marks={marks}", data=bytes(stream))
    ids = {int(mark[1:]): oid for mark, oid in (line.split() for line in marks.read_text().splitlines())}
    source, cut, target = (ids[mark] for mark in (last, base, renamed))
    local = tuple(_git(work, "rev-list", "--reverse", "--topo-order", f"{cut}..{source}").decode().splitlines())
    plan = Plan(source, cut, target, local, (), (), True, False, "replay")
    _git(work, "checkout", "--detach", "-q", target)
    _git(work, "update-ref", "refs/heads/local", ids[live])
    _git(work, "update-ref", "refs/heads/upstream", ids[live])
    (work / "core/service.py").write_text("build_widget_worktree_only()\n")
    stop = Stop(work, state, plan, "replay", ids[current], ())
    fid = path_id(b"src/widget.py")
    evidence = Evidence.gather(stop, [b"src/widget.py", b"unrelated.py"])
    assert not (state / "rebase-dossier-index.json").exists()

    dossier = _dossier(stop, "Keep the existing widget contract")
    graph = _dossier_index(state, dossier["index_digest"])
    assert dossier["pins"] == {"source": source, "cut": cut, "target": target}
    assert dossier["action_index"] == list(local) and len(local) > 256
    assert dossier["upstream_action_count"] > 128
    assert graph["actions"][target]["parents"] == [ids[upstream_parent], ids[side]]
    assert ids[live] not in graph["actions"]
    assert "build_widget_worktree_only" not in graph["by_symbol"]
    assert _dossier(stop, "Later clarification") == dossier

    facts = evidence.hydrate(dossier, [fid])[fid]
    by_oid = {fact["oid"]: fact for fact in facts.values()}
    assert by_oid[ids[early]]["relation"] == "earlier_local"
    assert by_oid[ids[early]]["changes"][0]["path"] == "checks/smoke.py"
    assert by_oid[ids[late]]["relation"] == "later_local"
    assert by_oid[ids[upstream_call]]["relation"] == "upstream"
    assert by_oid[target]["changes"] == [
        {
            "path": "core/service.py",
            "kind": "R",
            "renamed_from": "src/widget.py",
            "symbols": ["build_widget"],
            "file_id": path_id(b"core/service.py"),
            "clue": "same_path",
            "renamed_from_file_id": fid,
        }
    ]
    assert [row["oid"] for row in evidence.future[fid]] == [ids[last]]

    caller = path_id(b"client/invoke.py")
    lookup = {"op": "find_symbol", "commit": ids[late], "files": [caller], "symbol": "build_widget"}
    (related,) = evidence.lookup(lookup, {fid})["result"]
    assert related["matches"] == [{"line": 0, "text": "result = build_widget()"}]
    related_lines = {"op": "read_blob", "oid": related["oid"], "start": 0, "end": 1}
    assert evidence.lookup(related_lines, {fid})["result"]["lines"] == "result = build_widget()\n"
    with pytest.raises(ProtocolError, match="authorized"):
        evidence.lookup(related_lines, {path_id(b"unrelated.py")})
    with pytest.raises(ProtocolError, match="authorized"):
        evidence.lookup(lookup, {path_id(b"unrelated.py")})
    with pytest.raises(ProtocolError, match="authorized"):
        evidence.lookup({**lookup, "commit": target}, {fid})
    with pytest.raises(ProtocolError, match="authorized"):
        evidence.lookup({**lookup, "files": [path_id(b"secret.txt")]}, {fid})
    with pytest.raises(ProtocolError, match="authorized"):
        evidence.lookup({"op": "commit", "oid": ids[live]}, {fid})


def _commit(work: Path, subject: str) -> str:
    _git(work, "-c", "core.autocrlf=false", "add", ".")
    _git(
        work,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        subject,
    )
    return _git(work, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def large_stop(tmp_path: Path) -> Stop:
    work = tmp_path / "work"
    state = tmp_path / "state"
    work.mkdir()
    state.mkdir()
    _git(work, "init", "-q")
    path = work / "wrapper.rs"
    path.write_bytes(
        b"// outside evidence window\n" * 4000
        + b"// "
        + b"x" * 10_000
        + b"\n"
        + "// keep \u2028 within this Git line\n".encode()
        + b"fn resolve_tail() { retain_original(); }\n"
        + b"fn independent() { retained_contract(); }\n"
    )
    (work / "other.rs").write_bytes(b"fn out_of_scope() {}\n")
    (work / "linked.rs").symlink_to("wrapper.rs")
    base = _commit(work, "base wrapper contract")
    old = _git(work, "rev-parse", f"{base}:wrapper.rs").decode().strip()
    path.write_bytes(path.read_bytes().replace(b"retain_original()", b"local_translation()"))
    (work / "other.rs").write_bytes(b"fn another_out_of_scope() {}\n")
    incoming = _commit(work, "translate the wrapper contract")
    new = _git(work, "rev-parse", f"{incoming}:wrapper.rs").decode().strip()
    plan = Plan(incoming, base, base, (incoming,), (), (), True, False, "replay")
    stages = Conflict(b"wrapper.rs", Stage("100644", old), Stage("100644", old), Stage("100644", new))
    return Stop(work, state, plan, "replay", incoming, (stages,))


def test_large_lookup_reads_exact_tail_from_frozen_candidate_stage_and_tree(large_stop: Stop) -> None:
    path = large_stop.work / "wrapper.rs"
    fid = path_id(b"wrapper.rs")
    scope = {fid}
    evidence = Evidence.gather(large_stop, [b"wrapper.rs"])
    candidate = path.read_bytes().replace(b"local_translation()", b"conflict_snapshot()")
    preimage = evidence.register_preimage(fid, candidate)

    path.write_bytes(b"fn resolve_tail() { mutable_worktree(); }\n")
    unpinned = _commit(large_stop.work, "moves the branch after the stop")
    scoped = {"op": "read_lines", "commit": large_stop.plan.source, "file_id": fid, "start": 4001, "end": 4003}
    result = evidence.lookup(scoped, scope)
    assert (
        result["result"]["lines"] == "// keep \u2028 within this Git line\nfn resolve_tail() { local_translation(); }\n"
    )
    assert len(canonical(result)) < 600

    assert large_stop.conflicts[0].base is not None
    old = large_stop.conflicts[0].base.oid
    lines = {"op": "read_blob", "start": 4002, "end": 4003}
    assert evidence.lookup({**lines, "oid": old}, scope)["result"]["lines"] == (
        "fn resolve_tail() { retain_original(); }\n"
    )
    assert evidence.lookup({**lines, "oid": preimage}, scope)["result"]["lines"] == (
        "fn resolve_tail() { conflict_snapshot(); }\n"
    )
    symbol = {"op": "find_symbol", "symbol": "resolve_tail"}
    assert evidence.lookup({**symbol, "oid": preimage}, scope)["result"]["matches"] == [
        {"line": 4002, "text": "fn resolve_tail() { conflict_snapshot(); }"}
    ]
    (match,) = evidence.lookup({**symbol, "commit": large_stop.plan.source, "files": [fid]}, scope)["result"]
    assert match["matches"] == [{"line": 4002, "text": "fn resolve_tail() { local_translation(); }"}]

    diff = {"op": "diff", "old": large_stop.plan.cut, "new": large_stop.plan.source, "files": [fid]}
    # The huge neighboring line would exceed the response budget, but asking for the relevant line works.
    with pytest.raises(ProtocolError, match="budget"):
        evidence.lookup(diff, scope)
    compact = evidence.lookup({**diff, "context": 0}, scope)
    assert "+fn resolve_tail() { local_translation(); }\n" in compact["result"]["diff"]
    assert len(canonical(compact)) < 800
    with pytest.raises(ProtocolError, match="budget"):
        evidence.lookup({**scoped, "start": 4000}, scope)

    for reference in ("HEAD", unpinned, large_stop.head[:12], f"{large_stop.head}^"):
        with pytest.raises(ProtocolError, match="authorized"):
            evidence.lookup({**scoped, "commit": reference}, scope)
    with pytest.raises(ProtocolError, match="authorized"):
        evidence.lookup({**scoped, "file_id": path_id(b"other.rs")}, scope)
    refused = _git(large_stop.work, "rev-parse", "HEAD:other.rs").decode().strip()
    for oid in (refused, "candidate-" + "f" * 64):
        with pytest.raises(ProtocolError, match="authorized"):
            evidence.lookup({**lines, "oid": oid}, scope)
    with pytest.raises(ProtocolError, match="authorized"):
        evidence.lookup({**lines, "oid": preimage}, {path_id(b"other.rs")})
    with pytest.raises(ProtocolError, match="changed"):
        evidence.register_preimage(fid, path.read_bytes())

    linked = path_id(b"linked.rs")
    material = Evidence.gather(large_stop, [b"linked.rs"])
    with pytest.raises(ProtocolError, match="regular blob"):
        material.lookup({**scoped, "file_id": linked, "start": 0, "end": 1}, {linked})


@pytest.mark.parametrize("kind", ["merge", "cherry-pick", "revert", "unknown"])
def test_live_dossier_uses_operation_pins_without_guessing_history(large_stop: Stop, kind: str) -> None:
    head, base = large_stop.head, large_stop.plan.cut
    incoming = (base,) if kind != "unknown" else ()
    bases = (head,) if kind == "revert" else ()
    source = head if kind == "revert" else base if kind == "cherry-pick" else None
    live = LiveOperation(kind, head, "refs/heads/main", incoming, bases, source, f"operation-{kind}")
    plan = Plan(head, head, head, (), (), (), False, False, "resolve")
    stop = Stop(large_stop.work, large_stop.state_dir, plan, "live", None, large_stop.conflicts, live=live)
    fid = path_id(b"wrapper.rs")
    evidence = Evidence.gather(stop, [b"wrapper.rs"])
    assert not (stop.state_dir / "rebase-dossier.json").exists()

    dossier = _dossier(stop, "")
    assert dossier["operation"] == kind
    assert dossier["pins"]["source"] == source
    assert evidence.hydrate(dossier, [fid]) == {}
    assert not (stop.state_dir / "rebase-dossier-index.json").exists()
    assert [row["oid"] for row in evidence.action["incoming_commits"]] == list(incoming)
    assert "original" not in evidence.action
    if kind == "unknown":
        with pytest.raises(ProtocolError, match="authorized"):
            evidence.lookup({"op": "commit", "oid": base}, {fid})
        assert stop.conflicts[0].base is not None
        lines = {"op": "read_blob", "oid": stop.conflicts[0].base.oid, "start": 4002, "end": 4003}
        assert "retain_original()" in evidence.lookup(lines, {fid})["result"]["lines"]


def test_unmerged_deselected_path_is_not_a_clean_sibling(large_stop: Stop) -> None:
    stop = large_stop
    sibling = path_id(b"other.rs")
    evidence = Evidence.gather(stop, [b"wrapper.rs"])
    assert "staged" in evidence.siblings[sibling]

    old = _git(stop.work, "rev-parse", f"{stop.plan.cut}:other.rs").decode().strip()
    new = _git(stop.work, "rev-parse", f"{stop.plan.source}:other.rs").decode().strip()
    _git(stop.work, "update-index", "--force-remove", "--", "other.rs")
    stages = f"100644 {old} 1\tother.rs\n100644 {old} 2\tother.rs\n100644 {new} 3\tother.rs\n"
    _git(stop.work, "update-index", "--index-info", data=stages.encode())

    assert not evidence.siblings_unchanged()
    assert sibling not in Evidence.gather(stop, [b"wrapper.rs"]).siblings


def test_clean_sibling_watcher_cannot_nominate_a_repair(large_stop: Stop) -> None:
    stop = large_stop
    assert stop.original is not None
    member, sibling = path_id(b"wrapper.rs"), path_id(b"other.rs")
    evidence = Evidence.gather(stop, [b"wrapper.rs"])
    family = Family("contract", "keep the caller", (member,), (member, sibling), (), {member: {}}, {})
    decision = {
        "key": family.key,
        "status": "rule",
        "decision": "Adapt the wrapper without losing the caller change",
        "required": [],
        "forbidden": [],
        "scope": [member],
        "evidence_refs": [member],
        "watchers": [{"file_id": sibling, "op": "contains", "text": "another_out_of_scope"}],
    }
    # Both callers have several regressions to guard; batching them must not
    # discard the last predicate merely because the family spans two files.
    for i in range(6):
        for fid in (member, sibling):
            decision["watchers"].append({"file_id": fid, "op": "absent", "text": f"removed_api_{i}("})
    rule = _ruling(decision, family, evidence, set(), stop, 1)
    Ledger(stop.state_dir).append({"identity": "caller", "rules": [rule]})
    assert check_rulings(stop.work, stop.state_dir, stop.original, stop.plan.source) == []
    editable: set[bytes] = set()
    (failure,) = check_rulings(stop.work, stop.state_dir, stop.original, stop.plan.cut, failed_paths=editable)
    assert "other.rs" in failure and not editable
    crowded = [{"file_id": member, "op": "absent", "text": f"removed_api_{i}("} for i in range(13)]
    with pytest.raises(ProtocolError, match="per file"):
        _ruling({**decision, "watchers": crowded}, family, evidence, set(), stop, 1)
    with pytest.raises(ProtocolError, match="outside"):
        _ruling(
            {**decision, "watchers": [{"file_id": path_id(b"secret.rs"), "op": "missing"}]},
            family,
            evidence,
            set(),
            stop,
            1,
        )


def test_reorder_endpoint_authorization_requires_the_last_later_causal_writer(large_stop: Stop) -> None:
    work = large_stop.work
    file = work / "wrapper.rs"
    file.write_bytes(file.read_bytes().replace(b"local_translation()", b"original_api()"))
    current = _commit(work, "introduce the compatibility API")
    file.write_bytes(file.read_bytes().replace(b"original_api()", b"endpoint_api()"))
    final_writer = _commit(work, "translate resolved tail to the endpoint API")
    (work / "other.rs").write_bytes(b"fn unrelated_endpoint() {}\n")
    source = _commit(work, "touch only the unrelated path")
    first = large_stop.plan.source
    base = large_stop.plan.cut
    plan = Plan(
        source,
        base,
        base,
        (first, current, final_writer, source),
        (),
        (current, first, final_writer, source),
        True,
        True,
        "replay",
    )
    stop = Stop(work, large_stop.state_dir, plan, "replay", current, ())
    fid = path_id(b"wrapper.rs")
    evidence = Evidence.gather(stop, [b"wrapper.rs", b"other.rs"])
    other = path_id(b"other.rs")
    scope_facts = evidence.hydrate(_dossier(stop, ""), [fid, other])
    facts = scope_facts[fid]
    assert all(not ref.startswith("reorder-tip-") for ref in scope_facts.get(other, {}))
    (ref,) = tuple(key for key in facts if key.startswith("reorder-tip-"))
    tip = facts[ref]
    assert tip["source_tip"] == source and tip["last_later_writer"] == final_writer
    lookup = {"op": "read_blob", "oid": tip["source_entry"]["oid"], "start": 4002, "end": 4003}
    assert "endpoint_api()" in evidence.lookup(lookup, {fid})["result"]["lines"]
    assert [(row["oid"], row["source_relation"]) for row in evidence.future[fid]] == [
        (first, "earlier_in_source"),
        (final_writer, "later_in_source"),
    ]

    family = Family("compatibility", "preserve original API ownership", (fid,), (fid,), (), facts, {})
    decision = {
        "key": family.key,
        "status": "rule",
        "decision": "The last later action owns endpoint API translation.",
        "required": [],
        "forbidden": [],
        "scope": [fid],
        "evidence_refs": [ref],
        "watchers": [{"file_id": fid, "op": "present"}],
    }
    for nonowner in (first, current, source):
        wrong = {**decision, "reorder_restore": [{"file_id": fid, "owner": nonowner}]}
        with pytest.raises(ProtocolError, match="last later writer"):
            _ruling(wrong, family, evidence, set(), stop, 1)
    authorized = [{"file_id": fid, "owner": final_writer}]
    rule = _ruling({**decision, "reorder_restore": authorized}, family, evidence, set(), stop, 1)
    assert rule["reorder_restore"] == authorized
    assert not _ruling(decision, family, evidence, set(), stop, 1)["reorder_restore"]
    assert _ruling(decision, family, evidence, set(), stop, 1, offered=authorized)["reorder_restore"] == authorized
    declined = {**decision, "reorder_restore": []}
    assert not _ruling(declined, family, evidence, set(), stop, 1, offered=authorized)["reorder_restore"]
    with pytest.raises(ProtocolError, match="last later writer"):
        _ruling(decision, family, evidence, set(), stop, 1, offered=[{"file_id": fid, "owner": source}])


def test_reissued_ruling_cannot_drop_accepted_large_file_watcher(large_stop: Stop) -> None:
    stop = large_stop
    fid = path_id(b"wrapper.rs")
    ledger = Ledger(stop.state_dir)
    new_line = "fn independent() { retained_contract(); }"
    old_line = "fn resolve_tail() { retain_original(); }"
    assert stop.original is not None
    for revision, text in enumerate((old_line, new_line), 1):
        rule = {
            "id": f"resolution:{revision}",
            "key": "resolution",
            "contract": "independently retained contracts",
            "original": stop.original,
            "scope": [fid],
            "paths": {fid: encode_path(b"wrapper.rs")},
            "watchers": [{"file_id": fid, "op": "contains", "text": text}],
        }
        ledger.append({"identity": "same-preimage", "rules": [rule]})
    assert check_rulings(stop.work, stop.state_dir, stop.original, stop.plan.cut) == []
    (failure,) = check_rulings(stop.work, stop.state_dir, stop.original, stop.plan.source)
    assert "resolution:1" in failure and old_line in failure
