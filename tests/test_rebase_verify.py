from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, replace

import pytest
from lgit import rebase_oracle, rebase_verify
from lgit.config import CommitConfig, RebaseCheck
from lgit.errors import GitError
from lgit.rebase_config import parse_rebase_drivers
from lgit.rebase_conflicts import unmerged
from lgit.rebase_objects import ObjectPick
from lgit.rebase_plan import NativeAction
from lgit.rebase_types import Plan, Resolution, Stage, Stop, parse_json

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")


def _commit(repo, git, parent, message, changes):
    git(repo, "checkout", "--detach", parent)
    for path, content in changes.items():
        full = repo / path
        if content is None:
            full.unlink()
        else:
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD").stdout.strip()


def _head(repo, git):
    return git(repo, "rev-parse", "HEAD").stdout.strip()


def _tree(repo, git, oid):
    return git(repo, "rev-parse", f"{oid}^{{tree}}").stdout.strip()


def _join(repo, git, tree, parents):
    oid = git(repo, "commit-tree", tree, *(arg for parent in parents for arg in ("-p", parent)), "-m", "merge fixture")
    return oid.stdout.strip()


def _plan(source, cut, target, commits, *, merges=(), order=(), pure_reorder=False):
    return Plan(source, cut, target, commits, merges, order, True, pure_reorder, "replay")


def _native(monkeypatch, *, old, expected, actual=None, kind="pick", disposition="produced"):
    def current(work, _state, _plan, original):
        candidate, tree, parents = rebase_verify._head(work)
        return NativeAction(
            original=original,
            kind=kind,
            before=expected[0],
            original_parents=old,
            expected_parents=expected,
            current_parents=actual if actual is not None else parents,
            disposition=disposition,
            candidate=candidate,
            tree=tree,
        )

    monkeypatch.setattr(rebase_verify, "native_action", current)


@dataclass(frozen=True)
class _Merge:
    base: str
    left: str
    right: str
    original: str
    target: str
    before: str
    choice: str

    @property
    def plan(self):
        return _plan(self.original, self.base, self.target, (self.original,), merges=(self.original,))


def _merge(repo, git, *, extra=None):
    choice = "dir/choice [*]\n.txt"
    base = _commit(repo, git, _head(repo, git), "shared", {choice: "base\n", "sibling": "base\n"})
    left = _commit(repo, git, base, "left", {choice: "left\n", "sibling": "left\n"})
    right = _commit(repo, git, base, "right", {choice: "right\n"})
    decision = _commit(repo, git, left, "resolved merge tree", {choice: None, "sibling": "bespoke old merge output\n"})
    original = _join(repo, git, _tree(repo, git, decision), (left, right))
    target = _commit(repo, git, base, "new base", {"upstream-only": "keep\n", **(extra or {})})
    before = _commit(repo, git, target, "left replay", {choice: "left\n", "sibling": "left\n"})
    return _Merge(base, left, right, original, target, before, choice)


@pytest.mark.parametrize("changed_policy", [False, True])
def test_original_merge_deletion_requires_parent_base_and_attribute_evidence(
    repo, run_git, tmp_path, monkeypatch, changed_policy
):
    m = _merge(repo, run_git, extra={".gitattributes": "*.txt merge=text\n"} if changed_policy else None)
    result = run_git(repo, "merge", "--no-commit", "--no-ff", m.right, check=False)
    assert result.returncode == 1
    # No merge commit exists at a conflict: Git exposes HEAD and MERGE_HEAD, not HEAD's parents.
    merging = run_git(repo, "rev-parse", "MERGE_HEAD").stdout.strip()
    _native(
        monkeypatch,
        old=(m.left, m.right),
        expected=(m.before, m.right),
        actual=(_head(repo, run_git), merging),
        kind="merge",
        disposition="pending",
    )
    conflicts = unmerged(repo)
    (conflict,) = conflicts
    assert conflict.path == m.choice.encode()
    stop = Stop(repo, tmp_path / "state", m.plan, "replay", m.original, conflicts)

    edit = rebase_verify.original_resolution(stop, conflict)

    if changed_policy:
        assert edit is None
    else:
        assert edit is not None
        assert (edit.path, edit.mode, edit.data, edit.oid) == (conflict.path, None, None, None)
        _native(
            monkeypatch, old=(m.left, m.right), expected=(m.before, m.right), actual=(m.right, m.before), kind="merge"
        )
        assert rebase_verify.original_resolution(stop, conflict) is None


def test_repair_proven_clean_merge_sibling_before_dependents_and_verify_order(repo, run_git, tmp_path, monkeypatch):
    m = _merge(repo, run_git)
    provisional = _commit(repo, run_git, m.before, "resolved only conflicted path", {m.choice: None})
    tree = _tree(repo, run_git, provisional)
    reversed_ = _join(repo, run_git, tree, (m.right, m.before))
    correct = _join(repo, run_git, tree, (m.before, m.right))
    state = tmp_path / "state"
    _native(monkeypatch, old=(m.left, m.right), expected=(m.before, m.right), kind="merge")
    run_git(repo, "checkout", "--detach", reversed_)
    assert "Incorrect ordered parents" in (
        rebase_verify.verify_checkpoint(repo, state, m.plan, m.original, CommitConfig()) or ""
    )
    run_git(repo, "checkout", "--detach", correct)

    assert rebase_verify.verify_checkpoint(repo, state, m.plan, m.original, CommitConfig()) is None

    repaired = _head(repo, run_git)
    assert repaired != correct
    assert run_git(repo, "show", f"{repaired}:sibling").stdout == "bespoke old merge output\n"
    assert run_git(repo, "show", f"{repaired}:upstream-only").stdout == "keep\n"
    assert not (repo / m.choice).exists()
    monkeypatch.setattr(rebase_verify, "native_candidates", lambda _: {m.original: repaired})
    assert rebase_verify.verify_final(repo, state, m.plan, CommitConfig()) is None


def test_old_matching_merge_tree_does_not_resurrect_removed_unreleased_note(repo, run_git, tmp_path, monkeypatch):
    doc = "# Changelog\n\n## [Unreleased]\n\n### Added\n\n"
    base = _commit(repo, run_git, _head(repo, run_git), "base notes", {"CHANGELOG.md": doc + "- Old note.\n"})
    old_text = doc + "- Local note.\n- Old note.\n"
    left = _commit(repo, run_git, base, "feature note", {"CHANGELOG.md": old_text})
    right = _commit(repo, run_git, base, "side branch", {"side": "keep\n"})
    both = _commit(repo, run_git, left, "both old contributions", {"side": "keep\n"})
    original = _join(repo, run_git, _tree(repo, run_git, both), (left, right))
    target = _commit(repo, run_git, base, "retired old note", {"CHANGELOG.md": doc + "- Upstream note.\n"})
    expected = doc + "- Local note.\n- Upstream note.\n"
    before = _commit(repo, run_git, target, "replayed feature", {"CHANGELOG.md": expected})
    bad = _join(repo, run_git, _tree(repo, run_git, original), (before, right))
    run_git(repo, "checkout", "--detach", bad)
    _native(monkeypatch, old=(left, right), expected=(before, right), kind="merge")
    plan = _plan(original, base, target, (original,), merges=(original,))

    assert rebase_verify.verify_checkpoint(repo, tmp_path / "state", plan, original, CommitConfig()) is None
    assert run_git(repo, "show", "HEAD:CHANGELOG.md").stdout == expected
    assert run_git(repo, "show", "HEAD:side").stdout == "keep\n"


def test_refuses_unproven_clean_merge_drift_even_if_conflict_path_was_resolved(repo, run_git, tmp_path, monkeypatch):
    m = _merge(repo, run_git, extra={".gitattributes": "sibling -merge\n"})
    provisional = _commit(repo, run_git, m.before, "resolved only conflicted path", {m.choice: None})
    candidate = _join(repo, run_git, _tree(repo, run_git, provisional), (m.before, m.right))
    run_git(repo, "checkout", "--detach", candidate)
    _native(monkeypatch, old=(m.left, m.right), expected=(m.before, m.right), kind="merge")
    state = tmp_path / "state"
    (state / "resolutions").mkdir(parents=True)
    (state / "resolutions" / f"{m.original}.json").write_text(
        json.dumps({m.choice.encode().hex(): {"mode": None, "oid": None, "driver": "manual"}}),
        encoding="utf-8",
    )

    disputed: set[bytes] = set()
    reason = rebase_verify.verify_checkpoint(repo, state, m.plan, m.original, CommitConfig(), semantic_paths=disputed)

    assert reason and "Unproven clean merge sibling sibling" in reason
    assert disputed == {b"sibling"} and _head(repo, run_git) == candidate
    entry = Stage("100644", run_git(repo, "rev-parse", "HEAD:sibling").stdout.strip())
    approved = Resolution(b"sibling", "100644", data=b"reviewed behavior\n", expected=entry)
    execute = rebase_verify._git

    def interrupt_amend(work, *args, **kwargs):
        if args[:2] == ("commit", "--amend"):
            raise InterruptedError("controller interrupted after staging")
        return execute(work, *args, **kwargs)

    with monkeypatch.context() as intercept:
        intercept.setattr(rebase_verify, "_git", interrupt_amend)
        with pytest.raises(InterruptedError):
            rebase_verify.apply_checkpoint_review(repo, state, m.original, candidate, disputed, [approved])
    assert run_git(repo, "show", ":sibling").stdout == "reviewed behavior\n"
    assert _head(repo, run_git) == candidate
    untracked = repo / "introduced-after-interruption"
    untracked.write_text("external edit\n")
    reason = rebase_verify.verify_checkpoint(repo, state, m.plan, m.original, CommitConfig())
    assert reason and "index or worktree diverged" in reason
    assert _head(repo, run_git) == candidate
    untracked.unlink()
    # Recovery resumes the prepared amend and records its path authorization before
    # verifying the resulting commit; it does not ask the oracle or replay the merge again.
    assert rebase_verify.verify_checkpoint(repo, state, m.plan, m.original, CommitConfig()) is None
    assert run_git(repo, "show", "HEAD:sibling").stdout == "reviewed behavior\n"
    assert run_git(repo, "show", "-s", "--format=%P").stdout.split() == [m.before, m.right]


def test_merge_audit_restores_second_parent_change_the_replay_dropped(repo, run_git, tmp_path, monkeypatch):
    base = _commit(repo, run_git, _head(repo, run_git), "shared", {"config": "base\n"})
    left = _commit(repo, run_git, base, "feature", {"feature": "on\n"})
    right = _commit(repo, run_git, base, "side", {"side": "on\n"})
    both = _commit(repo, run_git, left, "both old contributions", {"side": "on\n"})
    original = _join(repo, run_git, _tree(repo, run_git, both), (left, right))
    target = _commit(repo, run_git, base, "new base", {"upstream-only": "keep\n"})
    before = _commit(repo, run_git, target, "replayed feature", {"feature": "on\n"})
    side = _commit(repo, run_git, target, "rebased side also moved config", {"side": "on\n", "config": "upstream\n"})
    dropped = _commit(repo, run_git, before, "replay kept the first parent's config", {"side": "on\n"})
    run_git(repo, "checkout", "--detach", _join(repo, run_git, _tree(repo, run_git, dropped), (before, side)))
    _native(monkeypatch, old=(left, right), expected=(before, side), kind="merge")
    plan = _plan(original, base, target, (original,), merges=(original,))

    assert rebase_verify.verify_checkpoint(repo, tmp_path / "state", plan, original, CommitConfig()) is None
    assert run_git(repo, "show", "HEAD:config").stdout == "upstream\n"
    assert run_git(repo, "show", "-s", "--format=%P").stdout.split() == [before, side]


@pytest.mark.parametrize("driver", ["resolve-only generator", "replay codec"])
def test_unregenerated_producer_output_is_still_audited(repo, run_git, tmp_path, monkeypatch, driver):
    base = _head(repo, run_git)
    original = _commit(repo, run_git, base, "source change", {"member": "on\n"})
    target = _commit(repo, run_git, base, "upstream", {"unrelated": "keep\n"})
    _commit(repo, run_git, target, "replay also rewrote an artifact", {"member": "on\n", "model.json": "{}\n"})
    entry = {"repo": str(repo), "argv": ["/bin/sh"], "sources": ["member"]}
    tables = (
        {"generators": [{**entry, "outputs": ["model.json"], "phases": ["resolve"]}]}
        if driver == "resolve-only generator"
        else {"codecs": [{**entry, "path": "model.json", "phases": ["replay"]}]}
    )
    config = CommitConfig(rebase_drivers=parse_rebase_drivers(tables).for_repo(repo))
    _native(monkeypatch, old=(base,), expected=(target,))
    plan = _plan(original, base, target, (original,))

    reason = rebase_verify.verify_checkpoint(repo, tmp_path / "state", plan, original, config, root=repo)

    assert reason and "unaccounted path model.json" in reason


def test_two_original_paths_projected_onto_one_replayed_path_need_review(repo, run_git, tmp_path, monkeypatch):
    base = _commit(repo, run_git, _head(repo, run_git), "before renames", {"a.txt": "alpha\n", "x.txt": "xray\n"})
    original = _commit(
        repo, run_git, base, "edit and add", {"a.txt": "alpha 2\n", "b.txt": "alpha\n", "x.txt": "xray 2\n"}
    )
    target = _commit(
        repo, run_git, base, "renames", {"a.txt": None, "b.txt": "alpha\n", "x.txt": None, "y.txt": "xray\n"}
    )
    candidate = _commit(repo, run_git, target, "replay", {"b.txt": "alpha 2\n", "y.txt": "xray 2\n"})
    _native(monkeypatch, old=(base,), expected=(target,))
    plan = _plan(original, base, target, (original,))
    disputed: set[bytes] = set()

    reason = rebase_verify.verify_checkpoint(
        repo, tmp_path / "state", plan, original, CommitConfig(), semantic_paths=disputed
    )

    assert reason and "Unproven replay result at b.txt" in reason
    assert disputed == {b"b.txt"} and _head(repo, run_git) == candidate


def test_checkpoint_reaudits_siblings_after_repairing_attributes(repo, run_git, tmp_path, monkeypatch):
    lines = "1\n2\n3\n4\n5\n"
    base = _commit(repo, run_git, _head(repo, run_git), "base", {".gitattributes": "# none\n", "notes.txt": lines})
    original = _commit(
        repo,
        run_git,
        base,
        "opt notes out of text merges",
        {".gitattributes": "# none\nnotes.txt -merge\n", "notes.txt": lines.replace("1", "one")},
    )
    target = _commit(repo, run_git, base, "upstream notes", {"notes.txt": lines.replace("5", "five")})
    _commit(repo, run_git, target, "replay lost the policy", {"notes.txt": "one\n2\n3\n4\nfive\n"})
    _native(monkeypatch, old=(base,), expected=(target,))
    plan = _plan(original, base, target, (original,))
    disputed: set[bytes] = set()

    reason = rebase_verify.verify_checkpoint(
        repo, tmp_path / "state", plan, original, CommitConfig(), semantic_paths=disputed
    )

    assert reason and "Unproven replay result at notes.txt" in reason
    assert disputed == {b"notes.txt"}
    assert run_git(repo, "show", "HEAD:.gitattributes").stdout == "# none\nnotes.txt -merge\n"


def test_clean_checkpoint_sees_dirty_submodule_despite_ignore_setting(repo, run_git, tmp_path):
    module = tmp_path / "module"
    module.mkdir()
    run_git(module, "init", "-q")
    (module / "file").write_text("one\n")
    run_git(module, "add", "file")
    run_git(module, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "module")
    run_git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(module), "module")
    run_git(repo, "config", "-f", ".gitmodules", "submodule.module.ignore", "all")
    run_git(repo, "add", ".gitmodules")
    run_git(repo, "commit", "-qm", "add submodule")
    head = _head(repo, run_git)
    assert rebase_verify._checkpoint_clean(repo, head)

    (repo / "module" / "file").write_text("dirtied by a check\n")

    assert not rebase_verify._checkpoint_clean(repo, head)


def test_check_does_not_leave_background_children_running(repo, run_git, tmp_path):
    marker = tmp_path / "child"
    spawn = (
        "import subprocess, sys; from pathlib import Path;"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        "Path(sys.argv[1]).write_text(str(child.pid))"
    )
    check = RebaseCheck(repo, "spawner", (".",), (sys.executable, "-c", spawn, str(marker)))
    head = _head(repo, run_git)

    result = rebase_verify._run_check(repo, tmp_path, check, head, _tree(repo, run_git, head), lambda: True)

    assert result["outcome"] == "passed"
    pid = int(marker.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        os.kill(pid, 9)
        pytest.fail("the check's background child outlived the check")


def test_targeted_check_attests_only_its_exact_commit_and_records_real_failure(repo, run_git, tmp_path, monkeypatch):
    base = _head(repo, run_git)
    original = _commit(
        repo, run_git, base, "package change", {"pkg/package.json": '{"name":"pkg"}', "pkg/member": "v1"}
    )
    plan = _plan(original, base, base, (original,))
    _native(monkeypatch, old=(base,), expected=(base,))
    state = tmp_path / "state"
    root = tmp_path / "live"
    root.mkdir()
    unrelated = RebaseCheck(root, "other", ("other",), ("unavailable-command",))
    foreign = RebaseCheck(tmp_path, "foreign", (".",), ("unavailable-command",))
    check = RebaseCheck(root, "focused", ("pkg",), (sys.executable, "-c", "raise SystemExit(17)"), "pkg")
    config = CommitConfig(rebase_checks=[check, unrelated, foreign])

    reason = rebase_verify.verify_checkpoint(repo, state, plan, original, config, root=root)

    assert reason and "focused" in reason and "exit 17" in reason
    record = state / "checkpoints" / f"{original}.json"
    failed = json.loads(record.read_text(encoding="utf-8"))
    (event,) = failed["checks"]
    assert (event["status"], event["commit"], event["tree"]) == (17, original, _tree(repo, run_git, original))
    assert not failed["passed"]
    zero = RebaseCheck(root, "focused", ("pkg",), (sys.executable, "-c", "print('No tests found')"), "pkg")
    config.rebase_checks = [zero]
    assert "no tests discovered" in (
        rebase_verify.verify_checkpoint(repo, state, plan, original, config, root=root) or ""
    )
    ok = RebaseCheck(
        root,
        "focused",
        ("pkg",),
        (
            sys.executable,
            "-c",
            "from pathlib import Path; assert Path('member').read_text() == 'v1'",
        ),
        "pkg",
    )
    config.rebase_checks = [ok, unrelated, foreign]
    assert rebase_verify.verify_checkpoint(repo, state, plan, original, config, root=root) is None
    monkeypatch.setattr(rebase_verify, "native_candidates", lambda _: {original: original})
    assert rebase_verify.verify_final(repo, state, plan, config, root=root) is None
    run_git(repo, "commit", "--amend", "-m", "same tree different unverified commit")
    assert "no accepted checkpoint" in (rebase_verify.verify_final(repo, state, plan, config, root=root) or "")


def test_affected_package_manifest_is_mandatory_even_for_clean_code_change(repo, run_git, tmp_path, monkeypatch):
    base = _commit(repo, run_git, _head(repo, run_git), "invalid manifest fixture", {"pkg/package.json": '{"name":}'})
    original = _commit(repo, run_git, base, "source-only change", {"pkg/member": "data"})
    _native(monkeypatch, old=(base,), expected=(base,))
    plan = _plan(original, base, base, (original,))

    reason = rebase_verify.verify_checkpoint(repo, tmp_path / "state", plan, original, CommitConfig())

    assert reason and "Affected manifest pkg/package.json" in reason


def test_later_native_clean_checkpoint_cannot_bypass_active_watcher(repo, run_git, tmp_path, monkeypatch):
    base = _head(repo, run_git)
    first = _commit(repo, run_git, base, "adopt binding", {"app.py": "binding = 'routed'\n"})
    later = _commit(repo, run_git, first, "bring obsolete binding back", {"app.py": "binding = 'plain'\n"})
    plan = _plan(later, base, base, (first, later))
    state = tmp_path / "state"

    def watch(work, _state, _original, candidate):
        data = run_git(work, "show", f"{candidate}:app.py").stdout
        return ["app.py regained the forbidden plain binding"] if "'plain'" in data else []

    monkeypatch.setattr(rebase_oracle, "check_rulings", watch)
    run_git(repo, "checkout", "--detach", first)
    _native(monkeypatch, old=(base,), expected=(base,))
    assert rebase_verify.verify_checkpoint(repo, state, plan, first, CommitConfig()) is None
    run_git(repo, "checkout", "--detach", later)
    _native(monkeypatch, old=(first,), expected=(first,))
    reason = rebase_verify.verify_checkpoint(repo, state, plan, later, CommitConfig())
    assert reason and "forbidden plain binding" in reason


def test_retry_does_not_reuse_check_receipt_for_another_commit_with_same_tree(repo, run_git, tmp_path, monkeypatch):
    base = _head(repo, run_git)
    original = _commit(repo, run_git, base, "change", {"member": "on\n"})
    state = tmp_path / "state"
    plan = _plan(original, base, base, (original,))
    permit = tmp_path / "permit"
    permit.touch()
    argv = (
        sys.executable,
        "-c",
        "from pathlib import Path; import sys; raise SystemExit(0 if Path(sys.argv[1]).exists() else 42)",
        str(permit),
    )
    config = CommitConfig(rebase_checks=[RebaseCheck(repo, "permit", (".",), argv)])
    _native(monkeypatch, old=(base,), expected=(base,))
    assert rebase_verify.verify_checkpoint(repo, state, plan, original, config) is None

    permit.unlink()
    run_git(repo, "commit", "--amend", "-m", "different replay; same tree")
    reason = rebase_verify.verify_checkpoint(repo, state, plan, original, config)

    assert reason and "exit 42" in reason
    record = json.loads((state / "checkpoints" / f"{original}.json").read_text())
    assert not record["passed"]
    assert record["checks"][0]["commit"] == _head(repo, run_git)


@pytest.mark.parametrize("effect", ["worktree", "index", "untracked", "assume-unchanged"])
def test_trusted_check_cannot_attest_after_mutating_private_state(repo, run_git, tmp_path, monkeypatch, effect):
    base = _head(repo, run_git)
    original = _commit(repo, run_git, base, "change", {"member": "on\n"})
    state = tmp_path / "state"
    plan = _plan(original, base, base, (original,))
    log = tmp_path / "check-runs"
    script = (
        "from pathlib import Path; import subprocess, sys;"
        "with_runs = Path(sys.argv[1]); with_runs.write_text('run' + "
        "(with_runs.read_text() if with_runs.exists() else ''));"
        + {
            "worktree": "Path('member').write_text('modified');",
            "index": "Path('member').write_text('staged'); subprocess.run(['git', 'add', 'member'], check=True);"
            "Path('member').write_text('on\\n');",
            "untracked": "Path('# untracked').write_text('created');",
            "assume-unchanged": "subprocess.run(['git', 'update-index', '--assume-unchanged', 'member'], check=True);"
            "Path('member').write_text('hidden');",
        }[effect]
    )
    check = RebaseCheck(repo, "side effect", (".",), (sys.executable, "-c", script, str(log)))
    config = CommitConfig(rebase_checks=[check])
    _native(monkeypatch, old=(base,), expected=(base,))

    reason = rebase_verify.verify_checkpoint(repo, state, plan, original, config)
    assert reason and "invalidated" in reason
    record = json.loads((state / "checkpoints" / f"{original}.json").read_text())
    assert not record["passed"]
    assert record["checks"][0]["outcome"] == "invalidated"

    reason = rebase_verify.verify_checkpoint(repo, state, plan, original, config)
    assert reason and "inspect/reset" in reason
    assert log.read_text() == "run"


def test_tree_delta_fails_closed_when_clean_candidate_tree_object_is_missing(repo, run_git, tmp_path):
    base = _head(repo, run_git)
    original = _commit(repo, run_git, base, "source change", {"member": "on\n"})
    target = _commit(repo, run_git, base, "upstream", {"unrelated": "keep\n"})
    candidate = _commit(repo, run_git, target, "candidate", {"member": "on\n"})
    plan = _plan(original, base, target, (original,))
    state = tmp_path / "state"
    assert not run_git(repo, "status", "--porcelain").stdout
    tree = _tree(repo, run_git, candidate)
    action = NativeAction("pick", original, (base,), (target,), (target,), target, "produced", candidate, tree)
    (repo / ".git" / "objects" / tree[:2] / tree[2:]).unlink()

    verifier = rebase_verify.CheckpointVerifier(repo, state, plan, CommitConfig())
    receipt, reason = verifier.verify(original, lambda: action)

    assert receipt is None and reason and "pinned tree delta" in reason
    assert not (state / "checkpoints" / f"{original}.json").exists()


def test_cached_source_proof_does_not_accept_unrelated_candidate_edit(repo, run_git, tmp_path):
    base = _head(repo, run_git)
    original = _commit(repo, run_git, base, "source change", {"member": "on\n"})
    target = _commit(repo, run_git, base, "upstream", {"unrelated": "keep\n"})
    candidate = _commit(repo, run_git, target, "candidate", {"member": "on\n"})
    plan = _plan(original, base, target, (original,))
    verifier = rebase_verify.CheckpointVerifier(repo, tmp_path / "state", plan, CommitConfig())

    def action():
        oid, tree, parents = rebase_verify._head(repo)
        return NativeAction(
            kind="pick",
            original=original,
            original_parents=(base,),
            expected_parents=(target,),
            current_parents=parents,
            before=target,
            disposition="produced",
            candidate=oid,
            tree=tree,
        )

    receipt, reason = verifier.verify(original, action)
    assert reason is None and receipt is not None and receipt.candidate == candidate
    _commit(repo, run_git, target, "clean but corrupt replay", {"member": "on\n", "unrelated": "lost\n"})

    receipt, reason = verifier.verify(original, action)
    assert receipt is None and reason and "unaccounted path unrelated" in reason


def test_checkpoint_proves_change_to_upstream_rename_with_literal_path_names(repo, run_git, tmp_path, monkeypatch):
    old, new = ":old", "\n:new"
    base = _commit(repo, run_git, _head(repo, run_git), "before rename", {old: "base\n"})
    original = _commit(repo, run_git, base, "source change", {old: "changed\n"})
    target = _commit(repo, run_git, base, "rename", {old: None, new: "base\n"})
    _commit(repo, run_git, target, "replayed after rename", {new: "changed\n"})
    plan = _plan(original, base, target, (original,))
    _native(monkeypatch, old=(base,), expected=(target,))

    assert rebase_verify.verify_checkpoint(repo, tmp_path / "state", plan, original, CommitConfig()) is None


@pytest.mark.parametrize("disposition", ["original-empty", "became-empty", "already-upstream"])
def test_checkpoint_attests_retained_empty_commit_not_its_parent(repo, run_git, tmp_path, monkeypatch, disposition):
    base = _head(repo, run_git)
    if disposition == "original-empty":
        original = _commit(repo, run_git, base, "empty source", {})
        target = _commit(repo, run_git, base, "upstream", {"unrelated": "keep\n"})
    else:
        original = _commit(repo, run_git, base, "source writes", {"member": "on\n"})
        target = _commit(
            repo,
            run_git,
            original if disposition == "already-upstream" else base,
            "upstream already has change",
            {"member": "on\n"},
        )
    candidate = _commit(repo, run_git, target, "retained replay", {})
    plan = _plan(original, base, target, (original,))
    state = tmp_path / "state"
    _native(monkeypatch, old=(base,), expected=(target,), disposition=disposition)
    assert rebase_verify.verify_checkpoint(repo, state, plan, original, CommitConfig()) is None
    record = json.loads((state / "checkpoints" / f"{original}.json").read_text())
    assert (record["commit"], record["disposition"]) == (candidate, disposition)
    monkeypatch.setattr(rebase_verify, "native_candidates", lambda _: {original: candidate})

    assert rebase_verify.verify_final(repo, state, plan, CommitConfig()) is None


def test_final_rejects_two_retained_actions_sharing_candidate(repo, run_git, tmp_path, monkeypatch):
    base = _head(repo, run_git)
    left = _commit(repo, run_git, base, "left", {"member": "on\n"})
    right = _commit(repo, run_git, base, "right", {"member": "on\n"})
    plan = _plan(right, base, base, (left, right))
    state = tmp_path / "state"
    _native(monkeypatch, old=(base,), expected=(base,))
    assert rebase_verify.verify_checkpoint(repo, state, plan, left, CommitConfig()) is None
    assert rebase_verify.verify_checkpoint(repo, state, plan, right, CommitConfig()) is None
    monkeypatch.setattr(rebase_verify, "native_candidates", lambda _: {left: right, right: right})

    reason = rebase_verify.verify_final(repo, state, plan, CommitConfig())

    assert reason and "Two retained commits mapped" in reason


def test_pure_reorder_assigns_only_ruled_exact_residue_to_migration_owner(repo, run_git, tmp_path, monkeypatch):
    base = _commit(repo, run_git, _head(repo, run_git), "baseline", {"tray": "tuple\n"})
    migration = _commit(repo, run_git, base, "switch API", {"tray": "Vec2\n"})
    feature = _commit(repo, run_git, migration, "new tray", {"tray": "Vec2 feature\n"})
    before = _commit(repo, run_git, base, "replay feature under old API", {"tray": "tuple feature\n"})
    candidate = _commit(repo, run_git, before, "migration without off-marker translation", {})
    state = tmp_path / "state"
    plan = _plan(feature, base, base, (migration, feature), order=(feature, migration), pure_reorder=True)
    _native(monkeypatch, old=(base,), expected=(before,), disposition="became-empty")
    assert "endpoint tree" in (rebase_verify.verify_final(repo, state, plan, CommitConfig()) or "")
    reason = rebase_verify.verify_checkpoint(repo, state, plan, migration, CommitConfig())
    assert reason and "Unproven replay result at tray" in reason
    assert _head(repo, run_git) == candidate
    monkeypatch.setattr(rebase_oracle, "reorder_paths", lambda _state, old: {b"tray"} if old == migration else set())

    assert rebase_verify.verify_checkpoint(repo, state, plan, migration, CommitConfig()) is None

    assert _tree(repo, run_git, "HEAD") == _tree(repo, run_git, feature)
    assert run_git(repo, "show", "HEAD^:tray").stdout == "tuple feature\n"


def _object_commit(repo, git, tree, parent, message):
    return git(repo, "commit-tree", tree, "-p", parent, "-m", message).stdout.strip()


def _write_object_series(backend, plan, candidates):
    path = backend / "series.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "source": plan.source,
                "cut": plan.cut,
                "target": plan.target,
                "order": list(plan.commits),
                "candidates": candidates,
                "tip": candidates[-1],
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("source_empty", [True, False])
def test_object_keeps_empty_commits_and_checks_adjacent_parents(repo, run_git, tmp_path, monkeypatch, source_empty):
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2000-01-01T00:00:00Z")
    cut = _head(repo, run_git)
    message = "retained source"
    original = _commit(repo, run_git, cut, message, {} if source_empty else {"feature": "keep\n"})
    target = _commit(repo, run_git, cut, "upstream", {"feature": "keep\n"})
    tree = _tree(repo, run_git, target)
    plan = _plan(original, cut, target, (original,))
    backend = tmp_path / "object-replay"
    backend.mkdir()
    verifier = rebase_verify.CheckpointVerifier(repo, backend, plan, CommitConfig())
    pick = ObjectPick(original, cut, target, tree, ())

    def must_not_commit(_tree):
        pytest.fail("attempted to commit an unbound pick")

    assert verifier.verify_object(replace(pick, parent=cut), commit=must_not_commit, policy=must_not_commit) is None
    with pytest.raises(GitError, match="distinct commit"):
        verifier.verify_object(pick, commit=lambda _: target, policy=lambda _: None)
    wrong = _object_commit(repo, run_git, tree, cut, message)
    with pytest.raises(GitError, match="ordered parents"):
        verifier.verify_object(pick, commit=lambda _: wrong, policy=lambda _: None)
    assert not (backend / "checkpoints").exists()

    candidate = verifier.verify_object(
        pick, commit=lambda tree: _object_commit(repo, run_git, tree, target, message), policy=lambda _: None
    )
    assert candidate and candidate != target
    assert _head(repo, run_git) == target
    assert _tree(repo, run_git, candidate) == tree
    record = json.loads((backend / "checkpoints" / f"{original}.json").read_bytes())
    assert record["disposition"] == ("original-empty" if source_empty else "became-empty")
    _write_object_series(backend, plan, [candidate])
    run_git(repo, "checkout", "--detach", candidate)
    assert rebase_verify.verify_final(repo, tmp_path, plan, CommitConfig()) is None


def _object_changelog(repo, git):
    path = "docs/CHANGELOG.md"
    doc = "# Changelog\n\n## [Unreleased]\n\n### Added\n\n"
    old = doc + "- Anchor.\n- Retired note.\n"
    incoming = doc + "- Local note.\n- Anchor.\n- Retired note.\n"
    upstream = doc + "- Upstream note.\n- Anchor.\n"
    expected = doc + "- Upstream note.\n- Local note.\n- Anchor.\n"
    cut = _commit(repo, git, _head(repo, git), "before", {path: old})
    original = _commit(repo, git, cut, "add local feature", {path: incoming, "docs/feature": "on\n"})
    target = _commit(repo, git, cut, "upstream retired note", {path: upstream})
    return path, cut, original, target, incoming, expected


def test_object_replays_clean_sibling_repair_at_its_causal_action(repo, run_git, tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2000-01-01T00:00:00Z")
    path, cut, original, target, incoming, expected = _object_changelog(repo, run_git)
    successor = _commit(repo, run_git, original, "refine local feature", {"docs/feature": "improved\n"})
    provisional = _commit(repo, run_git, target, "provisional tree", {path: incoming, "docs/feature": "on\n"})
    plan = _plan(successor, cut, target, (original, successor))
    verifier = rebase_verify.CheckpointVerifier(repo, tmp_path, plan, CommitConfig())
    pick = ObjectPick(original, cut, target, _tree(repo, run_git, provisional), ())

    def check_repaired_tree(tree):
        assert run_git(repo, "show", f"{tree}:{path}").stdout == expected

    first = verifier.verify_object(
        pick,
        commit=lambda tree: _object_commit(repo, run_git, tree, target, "add local feature"),
        policy=check_repaired_tree,
    )
    assert first and _head(repo, run_git) == provisional
    next_tree = _tree(
        repo, run_git, _commit(repo, run_git, first, "next provisional tree", {"docs/feature": "improved\n"})
    )
    second = verifier.verify_object(
        ObjectPick(successor, original, first, next_tree, ()),
        commit=lambda tree: _object_commit(repo, run_git, tree, first, "refine local feature"),
        policy=check_repaired_tree,
    )
    assert second
    assert run_git(repo, "show", f"{second}^:{path}").stdout == expected
    assert run_git(repo, "show", f"{second}:docs/feature").stdout == "improved\n"


def test_object_structural_receipt_only_approves_its_proved_entry(repo, run_git, tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2000-01-01T00:00:00Z")
    path, cut, original, target, _, expected = _object_changelog(repo, run_git)
    good = _commit(repo, run_git, target, "resolved", {path: expected, "docs/feature": "on\n"})
    extra = _commit(repo, run_git, good, "unaccounted sibling", {"docs/unrelated": "not allowed\n"})
    oid = run_git(repo, "rev-parse", f"{good}:{path}").stdout.strip()
    structural = Resolution(path.encode(), "100644", oid=oid, driver="changelog")
    plan = _plan(original, cut, target, (original,))
    backend = tmp_path / "object-replay"
    backend.mkdir()
    verifier = rebase_verify.CheckpointVerifier(repo, backend, plan, CommitConfig())
    pick = ObjectPick(original, cut, target, _tree(repo, run_git, good), (structural,))

    def must_not_commit(_tree):
        pytest.fail("attempted to commit a pick with an invalid structural receipt or unaccounted path")

    for rejected in (
        replace(pick, resolutions=(replace(structural, oid=_tree(repo, run_git, good)),)),
        replace(pick, resolutions=(replace(structural, driver="markdown-table"),)),
        replace(pick, tree=_tree(repo, run_git, extra)),
    ):
        assert verifier.verify_object(rejected, commit=must_not_commit, policy=must_not_commit) is None
    assert not (backend / "checkpoints").exists()
    candidate = verifier.verify_object(
        pick,
        commit=lambda tree: _object_commit(repo, run_git, tree, target, "add local feature"),
        policy=lambda _: None,
    )
    assert candidate
    _write_object_series(backend, plan, [candidate])
    run_git(repo, "checkout", "--detach", candidate)
    assert rebase_verify.verify_final(repo, tmp_path, plan, CommitConfig()) is None

    receipt = backend / "resolutions" / f"{original}.json"
    rows = json.loads(receipt.read_bytes())
    rows[path.encode().hex()]["driver"] = "markdown-table"
    receipt.write_text(json.dumps(rows), encoding="utf-8")
    assert "resolution" in (rebase_verify.verify_final(repo, tmp_path, plan, CommitConfig()) or "")


@pytest.mark.parametrize("unproved", ["manifest", "overlap", "attributes"])
def test_object_requires_native_fallback_before_commit_when_scope_cannot_be_proven(repo, run_git, tmp_path, unproved):
    bad_manifest = {"pkg/package.json": '{"scripts": {"build": 0}}\n'} if unproved == "manifest" else {}
    cut = _commit(repo, run_git, _head(repo, run_git), "base", {"pkg/member": "base\n", **bad_manifest})
    original = _commit(repo, run_git, cut, "source change", {"pkg/member": "incoming\n"})
    upstream = {
        "manifest": {"upstream": "keep\n"},
        "overlap": {"pkg/member": "overlap\n"},
        "attributes": {"pkg/.gitattributes": "member merge=custom\n"},
    }
    target = _commit(repo, run_git, cut, "upstream", upstream[unproved])
    provisional = (
        target if unproved == "attributes" else _commit(repo, run_git, target, "guess", {"pkg/member": "incoming\n"})
    )
    plan = _plan(original, cut, target, (original,))
    verifier = rebase_verify.CheckpointVerifier(repo, tmp_path, plan, CommitConfig())

    def must_not_commit(_tree):
        pytest.fail("attempted to commit a pick requiring native fallback")

    assert (
        verifier.verify_object(
            ObjectPick(original, cut, target, _tree(repo, run_git, provisional), ()),
            commit=must_not_commit,
            policy=must_not_commit,
        )
        is None
    )
    assert not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize("attributes_at", ["neither", "old-parent", "candidate", "info"])
def test_object_audits_each_overlapping_literal_path_under_its_pinned_attributes(
    repo, run_git, tmp_path, attributes_at
):
    plain = "nested/first"
    special = "nested/\n:second"
    attr = "nested/.gitattributes"
    rule = '"\\n:second" -merge\n'
    base, local, upstream, merged = (
        f"{first}\n\nunchanged\n\n{last}\n"
        for first, last in (("top", "bottom"), ("local", "bottom"), ("top", "upstream"), ("local", "upstream"))
    )
    baseline = {plain: base, special: base}
    if attributes_at == "old-parent":
        baseline[attr] = rule
    cut = _commit(repo, run_git, _head(repo, run_git), "base", baseline)
    original = _commit(repo, run_git, cut, "source", {plain: local, special: local})
    upstream_changes = {plain: upstream, special: upstream}
    if attributes_at == "old-parent":
        upstream_changes[attr] = None
    if attributes_at == "candidate":
        # The rebased parent already carries a custom rule for just its literal path.
        upstream_changes[attr] = rule
    target = _commit(repo, run_git, cut, "upstream", upstream_changes)
    candidate_changes = {plain: merged, special: merged}
    provisional = _commit(repo, run_git, target, "guessed combined text", candidate_changes)
    if attributes_at == "info":
        (repo / ".git" / "info" / "attributes").write_text("nested/* -merge\n", encoding="utf-8")
    elif attributes_at == "candidate":
        (repo / attr).unlink()
    elif attributes_at == "neither":
        (repo / attr).write_text(rule, encoding="utf-8")
    plan = _plan(original, cut, target, (original,))
    verifier = rebase_verify.CheckpointVerifier(repo, tmp_path, plan, CommitConfig())
    tree = _tree(repo, run_git, provisional)

    def accept(approved):
        assert attributes_at == "neither", "custom attribute overlap must fall back without creating a candidate"
        return _object_commit(repo, run_git, approved, target, "source")

    result = verifier.verify_object(
        ObjectPick(original, cut, target, tree, ()),
        commit=accept,
        policy=lambda _: None,
    )
    if attributes_at == "neither":
        assert result and _tree(repo, run_git, result) == tree
    else:
        assert result is None
    assert _head(repo, run_git) == provisional


@pytest.mark.parametrize(
    ("limit", "budget"),
    [("_MAX_OBJECT_PROOF_BLOB", 240), ("_MAX_OBJECT_PROOF_BYTES", 700)],
)
def test_object_does_not_load_an_over_budget_overlap(repo, run_git, tmp_path, monkeypatch, limit, budget):
    paths = ("nested/one", "nested/two")
    padding = "fixed text\n" * 28
    old = {path: f"before {path}\n{padding}old end\n" for path in paths}
    local = {path: f"local {path}\n{padding}old end\n" for path in paths}
    upstream = {path: f"before {path}\n{padding}upstream end\n" for path in paths}
    merged = {path: f"local {path}\n{padding}upstream end\n" for path in paths}
    cut = _commit(repo, run_git, _head(repo, run_git), "base", old)
    original = _commit(repo, run_git, cut, "local edits", local)
    target = _commit(repo, run_git, cut, "upstream edits", upstream)
    provisional = _commit(repo, run_git, target, "clean merge", merged)
    tree = _tree(repo, run_git, provisional)
    plan = _plan(original, cut, target, (original,))
    verifier = rebase_verify.CheckpointVerifier(repo, tmp_path, plan, CommitConfig())

    def unexpected(*_args):
        pytest.fail("over-budget proof read blob bodies or attempted to commit")

    monkeypatch.setattr(rebase_verify, limit, budget)
    monkeypatch.setattr(rebase_verify, "read_objects", unexpected)
    assert (
        verifier.verify_object(ObjectPick(original, cut, target, tree, ()), commit=unexpected, policy=unexpected)
        is None
    )
    assert _head(repo, run_git) == provisional


def test_object_final_binds_every_checkpoint_and_rejects_mixed_or_stale_run(repo, run_git, tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2000-01-01T00:00:00Z")
    base = _head(repo, run_git)
    first = _commit(repo, run_git, base, "first source", {"one": "first change\n"})
    second = _commit(repo, run_git, first, "second source", {"two": "second change\n"})
    cut = _commit(repo, run_git, base, "unselected fork", {"excluded": "no\n"})
    target = _commit(repo, run_git, base, "upstream", {"upstream": "keep\n"})
    first_tree = _tree(repo, run_git, _commit(repo, run_git, target, "first provisional", {"one": "first change\n"}))
    plan = _plan(second, cut, target, (first, second))
    backend = tmp_path / "object-replay"
    backend.mkdir()
    verifier = rebase_verify.CheckpointVerifier(repo, backend, plan, CommitConfig())

    new_first = verifier.verify_object(
        ObjectPick(first, base, target, first_tree, ()),
        commit=lambda tree: _object_commit(repo, run_git, tree, target, "first source"),
        policy=lambda _: None,
    )
    assert new_first
    second_tree = _tree(
        repo, run_git, _commit(repo, run_git, new_first, "second provisional", {"two": "second change\n"})
    )
    new_second = verifier.verify_object(
        ObjectPick(second, first, new_first, second_tree, ()),
        commit=lambda tree: _object_commit(repo, run_git, tree, new_first, "second source"),
        policy=lambda _: None,
    )
    assert new_second
    run_git(repo, "checkout", "--detach", new_second)
    series = _write_object_series(backend, plan, [new_first, new_second])

    def verify(config=None):
        return rebase_verify.verify_final(repo, tmp_path, plan, config or CommitConfig())

    assert verify() is None
    original_series = series.read_bytes()
    for change in (
        {"source": cut},
        {"cut": first},
        {"target": cut},
        {"order": [second, first]},
        {"tip": new_first},
        {"candidates": [new_second, new_second]},
        {"candidates": [first, new_second]},
    ):
        series.write_text(json.dumps(json.loads(original_series) | change), encoding="utf-8")
        assert verify()
    series.write_bytes(original_series)

    early = backend / "checkpoints" / f"{first}.json"
    original_record = early.read_bytes()
    for change in ({"passed": False}, {"parents": [cut]}, {"tree": second_tree}, {"checks": [{"status": 0}]}):
        early.write_text(json.dumps(json.loads(original_record) | change), encoding="utf-8")
        assert "checkpoint" in (verify() or "")
    early.write_bytes(original_record)

    native = tmp_path / "native"
    native.mkdir()
    assert "mixes" in (verify() or "")
    native.rmdir()
    config = CommitConfig(rebase_checks=[RebaseCheck(repo, "new check", (".",), (sys.executable, "--version"))])
    assert "settings" in (verify(config) or "")
    assert "settings" in (verify(CommitConfig(gpg_sign=True)) or "")
    run_git(repo, "config", "commit.gpgsign", "true")
    assert "settings" in (verify() or "")
    run_git(repo, "config", "--unset", "commit.gpgsign")

    bad_tip = _object_commit(repo, run_git, second_tree, new_first, "different source message")
    tip_path = backend / "checkpoints" / f"{second}.json"
    correct_tip = tip_path.read_bytes()
    tip_path.write_text(json.dumps(json.loads(correct_tip) | {"commit": bad_tip}), encoding="utf-8")
    _write_object_series(backend, plan, [new_first, bad_tip])
    run_git(repo, "checkout", "--detach", bad_tip)
    assert "metadata" in (verify() or "")
    tip_path.write_bytes(correct_tip)
    series.write_bytes(original_series)
    run_git(repo, "checkout", "--detach", new_second)

    (repo / ".git" / "CHERRY_PICK_HEAD").write_text(target + "\n", encoding="ascii")
    assert "sequencer" in (verify() or "")
    (repo / ".git" / "CHERRY_PICK_HEAD").unlink()
    (repo / "one").write_text("unverified worktree change\n", encoding="utf-8")
    assert "worktree" in (verify() or "")


def test_json_ambiguity_is_invalid_but_only_records_reject_out_of_range_numbers() -> None:
    assert rebase_verify.validate_scoped_syntax(b"limits.json", b'{"max": 1e999}') is None
    assert rebase_verify.validate_scoped_syntax(b"x.json", b'{"a": 1, "a": 2}') == "duplicate JSON key 'a'"
    assert rebase_verify.validate_scoped_syntax(b"x.json", b'{"a": NaN}') == "non-finite JSON value NaN"
    with pytest.raises(ValueError, match="non-finite JSON value 1e999"):
        parse_json(b'{"size": 1e999}')
