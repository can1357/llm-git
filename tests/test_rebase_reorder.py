from __future__ import annotations

import json
import os

import pytest
from lgit.config import CommitConfig
from lgit.conflict_solver import deterministic_resolutions
from lgit.rebase_conflicts import apply_resolutions, unmerged
from lgit.rebase_journal import ConflictReceipt
from lgit.rebase_plan import NativeAction
from lgit.rebase_reorder import collect_reorder_evidence, reorder_checkpoint_evidence
from lgit.rebase_types import Plan, Stop
from lgit.rebase_verify import CheckpointVerifier

pytestmark = pytest.mark.skipif(os.name != "posix", reason="rebase and resolve require a POSIX checkout")

# Exact source fragments from the original parent/migration/feature inputs, not
# a replay result. Keep the surrounding control flow of the affected function.
_WHEEL = """fn wheel<A: 'static>(ui: &mut Ui<A>, t: &mut Tray, ev: &mut Event) {
	let [dx, dy] = ev.delta;
	if t.tier == Tier::Row {
		roll(ui, t, ev, if dx.abs() > dy.abs() { dx } else { dy });
		return;
	}
	if !t.over || dx.abs() > dy.abs() || t.cw <= 0.0 {
		return;
	}
	ev.prevent();
	ev.stop();
	let now = ui.now;
	if now - t.wheel.2 > WHEEL_RUN_MS {
		t.wheel = (0.0, None, now);
	}
	t.wheel.2 = now;
	t.wheel.0 += if ev.precise { dy } else { dy * 33.0 };
	#[expect(clippy::cast_possible_truncation, reason = "whole steps")]
	let steps = (t.wheel.0 / WHEEL_STEP).trunc() as i64;
	if steps == 0 {
		return;
	}
	#[expect(clippy::cast_precision_loss, reason = "whole steps")]
	{
		t.wheel.0 -= steps as f32 * WHEEL_STEP;
	}
	let from = t.wheel.1.unwrap_or_else(|| first_shown(ui, t));
	let last = t.cards.len().saturating_sub(t.per);
	let to = from
		.saturating_add_signed(isize::try_from(steps).unwrap_or(0))
		.min(last);
	t.wheel.1 = Some(to);
	if let Some(strip) = t.dom.as_ref().map(|d| d.strip) {
		#[expect(clippy::cast_precision_loss, reason = "card counts")]
		let left = to as f32 * t.cw;
		scroll(ui, strip, left);
	}
}
"""
_WHEEL_MIGRATED = _WHEEL.replace("let [dx, dy] = ev.delta;", "let (dx, dy) = (ev.delta.x, ev.delta.y);")
_WHEEL_AUTHORED = (
    _WHEEL_MIGRATED.replace("let (dx, dy) = (ev.delta.x, ev.delta.y);", "let d = ev.delta;")
    .replace("dx", "d.x")
    .replace("dy", "d.y")
)
_NEW_FEATURE = '\nfn mark_status(ui: &mut Ui, el: NodeId) {\n\tui.set_attr(el, "data-waiting", "true");\n}\n'
_EVENT = "pub struct Event {\n\tpub delta:        [f32; 2],\n}\n"
_FOLD = """fn the_cards_fold_once_the_pointer_has_left_them() {
	let mut p = pane_with(json!({"role": "omp.tray", "main": "waiting"}), &FOUR);
	room(&mut p, 400.0);
	let tray_el = p.el("tray").expect("tray drawn");
	let r = p.app.ui.rect(tray_el);
	p.move_to((r.x + r.w / 2.0, r.y + r.h / 2.0));
	main_is(&mut p, "working");
	later(&mut p, tray::CARDS_OUT_MS);
	later(&mut p, tray::HOLD_MS * 2.0);
	assert_eq!(tier(&p), "tier-full", "never under the pointer");
	p.move_to((r.x + r.w / 2.0, 2.0));
	later(&mut p, tray::HOLD_MS - 1.0);
	assert_eq!(tier(&p), "tier-full");
	later(&mut p, 1.0);
	assert_eq!(tier(&p), "tier-dots");
}
"""
_IMPORTS = """use serde_json::{Value, json};
use stencil_surface::{Output, tray};
use stencil_ui::{InputEvent, Key, Modifiers, NodeId, Ui};

use crate::support::Pane;
"""
_VEC2 = "use stencil_math::Vec2;\n"


def _commit(repo, git, label, files):
    for path, data in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", label)
    return git(repo, "rev-parse", "HEAD").stdout.strip()


def _native(repo, git, original, replay_parent, original_parent):
    head = git(repo, "rev-parse", "HEAD").stdout.strip()
    tree = git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    return NativeAction(
        "pick", original, (original_parent,), (replay_parent,), (replay_parent,), replay_parent, "produced", head, tree
    )


def _series(repo, git, base, migration, feature):
    cut = _commit(repo, git, "base", base)
    prior = _commit(repo, git, "migration", migration)
    source = _commit(repo, git, "feature", feature)
    return Plan(source, cut, cut, (prior, source), (), (source, prior), False, True, "reorder")


@pytest.mark.parametrize("extra_control_flow", [False, True])
def test_exact_local_inverse_preserves_the_feature_and_declines_new_control_flow(
    repo, run_git, tmp_path, extra_control_flow
):
    authored = _WHEEL_AUTHORED + _NEW_FEATURE
    if extra_control_flow:
        authored = authored.replace("if t.tier == Tier::Row", "if t.over && t.tier == Tier::Row")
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
    conflicts = unmerged(repo)
    stop = Stop(repo, tmp_path / "state", plan, "replay", plan.source, conflicts)
    (proof,) = collect_reorder_evidence(stop, [path.encode()]).values()
    assert proof.relevant("\tt.wheel.0 += if ev.precise { d.y } else { d.y * 33.0 };\n")
    assert not proof.relevant(_NEW_FEATURE)
    assert proof.violation(authored)
    broken = _WHEEL.replace(
        "if ev.precise { dy } else { dy * 33.0 }",
        "if ev.precise { d.y } else { d.y * 33.0 }",
    )
    assert proof.violation(broken + _NEW_FEATURE)
    assert proof.violation(_WHEEL + _NEW_FEATURE) is None
    partially_resolved = "// maître\n" + broken + _NEW_FEATURE
    normalized = partially_resolved
    for start, end, replacement in reversed(proof.adaptations(partially_resolved)):
        normalized = normalized[:start] + replacement + normalized[end:]
    expected = partially_resolved if extra_control_flow else "// maître\n" + _WHEEL + _NEW_FEATURE
    assert normalized == expected
    resolutions = deterministic_resolutions(stop, conflicts)
    if extra_control_flow:
        assert not resolutions
        assert proof.wire()["witnessed_local_inverses"][0]["scope"] == "wheel"
    else:
        (resolution,) = resolutions
        assert resolution.data == (_WHEEL + _NEW_FEATURE).encode()
        stop.state_dir.mkdir()
        receipt = ConflictReceipt.open(stop)
        apply_resolutions(stop, resolutions)
        receipt.note(stop, resolutions)
        receipt.finish(Stop(repo, stop.state_dir, plan, "replay", plan.source, unmerged(repo)))
        run_git(repo, "-c", "core.editor=true", "cherry-pick", "--continue")
        parent = run_git(repo, "rev-parse", "HEAD").stdout.strip()
        verifier = CheckpointVerifier(repo, stop.state_dir, plan, CommitConfig())
        first = _native(repo, run_git, plan.source, plan.cut, plan.commits[0])
        assert verifier.verify(plan.source, lambda: first)[1] is None
        assert (repo / path).read_bytes() == (_WHEEL + _NEW_FEATURE).encode()

        run_git(repo, "cherry-pick", plan.commits[0])
        last = _native(repo, run_git, plan.commits[0], parent, plan.cut)
        assert (repo / path).read_bytes() == (_WHEEL_MIGRATED + _NEW_FEATURE).encode()
        certificate = stop.state_dir / "resolutions" / f"{plan.source}.json"
        raw = certificate.read_text()
        manual = json.loads(raw)
        manual[path.encode().hex()]["driver"] = "manual"
        certificate.write_text(json.dumps(manual))
        receipt, reason = verifier.verify(plan.commits[0], lambda: last)
        assert receipt is None
        assert reason and "last writer" in reason
        assert (repo / path).read_bytes() == (_WHEEL_MIGRATED + _NEW_FEATURE).encode()
        certificate.write_text(raw)
        assert verifier.verify(plan.commits[0], lambda: last)[1] is None
        assert (repo / path).read_bytes() == authored.encode()
        assert (
            run_git(repo, "rev-parse", "HEAD^{tree}").stdout
            == run_git(repo, "rev-parse", plan.source + "^{tree}").stdout
        )


def test_moved_import_and_cross_file_signature_are_scoped_adaptation_candidates(repo, run_git, tmp_path):
    hold = """fn hold(p: &mut Pane, el: NodeId) -> Option<(String, Vec<String>)> {
	let r = p.app.ui.rect(el);
	Ui::handle_input(&mut p.app, InputEvent::PointerDown {
		x:       r.x + r.w / 2.0,
		y:       r.y + r.h / 2.0,
		button:  stencil_ui::PointerButton::Secondary,
		clicks:  1,
		pointer: stencil_ui::Pointer::default(),
	});
}
"""
    before = _IMPORTS + "\n" + _FOLD + hold
    migrated = (_IMPORTS + _VEC2 + "\n" + _FOLD + hold).replace("move_to((", "move_to(Vec2::new(")
    authored = migrated.replace(_VEC2, "").replace(
        "use serde_json::{Value, json};\n", "use serde_json::{Value, json};\n" + _VEC2
    )
    authored = authored.replace("Vec2::new(r.x + r.w / 2.0, r.y + r.h / 2.0)", "r.center()")
    authored = authored.replace("Vec2::new(r.x + r.w / 2.0, 2.0)", "Vec2::new(r.center().x, 2.0)")
    authored = authored.replace("\t\tx:       r.x + r.w / 2.0,", "\t\tx:       r.center().x,")
    authored = authored.replace("\t\ty:       r.y + r.h / 2.0,", "\t\ty:       r.center().y,")
    pane = "impl Pane {\n\tpub fn move_to(&mut self, (x, y): (f32, f32)) {}\n}\n"
    rect = (
        "impl Rect {\n\tpub fn center(&self) -> Vec2 {\n\t\tself.origin() + Vec2::new(self.w, self.h) * 0.5\n\t}\n}\n"
    )
    path = "interaction.rs"
    manifest = '[package]\nname = "consumer"\nversion = "0.0.0"\n'
    plan = _series(
        repo,
        run_git,
        {path: before, "support.rs": pane, "Cargo.toml": manifest},
        {
            path: migrated,
            "support.rs": pane.replace("(x, y): (f32, f32)", "at: Vec2"),
            "region.rs": rect,
            "Cargo.toml": manifest + "[dependencies]\nstencil-math = { workspace = true }\n",
        },
        {path: authored + _NEW_FEATURE},
    )
    run_git(repo, "checkout", "--detach", plan.cut)
    assert run_git(repo, "cherry-pick", plan.source, check=False).returncode == 1
    conflicts = unmerged(repo)
    stop = Stop(repo, tmp_path / "state", plan, "replay", plan.source, conflicts)
    (proof,) = collect_reorder_evidence(stop, [path.encode()]).values()
    assert proof.relevant(_VEC2)
    assert proof.relevant("\tp.move_to(r.center());\n")
    assert proof.relevant("\tp.move_to(Vec2::new(r.center().x, 2.0));\n")
    assert not proof.relevant(_NEW_FEATURE)
    assert proof.parent_api(_VEC2) == ""
    assert proof.parent_api("\tp.move_to(r.center());\n") == "\tp.move_to((r.x + r.w / 2.0, r.y + r.h / 2.0));\n"
    assert proof.parent_api("\tp.move_to(Vec2::new(r.center().x, 2.0));\n") == "\tp.move_to((r.x + r.w / 2.0, 2.0));\n"
    assert proof.parent_api("\t\tx:       r.center().x,\n") == "\t\tx:       r.x + r.w / 2.0,\n"
    assert proof.parent_api("\tif condition { p.move_to(r.center()); }\n") is None
    wire = proof.wire()
    assert any(row["kind"] == "relocated_migration_import" for row in wire["witnessed_local_inverses"])
    assert proof.violation(authored + _NEW_FEATURE)
    assert proof.violation(before + _NEW_FEATURE) is None
    assert any(
        row["symbol"] == "move_to" and "(f32, f32)" in row["pinned_hunk"] for row in wire["dependency_candidates"]
    )
    assert any(
        row["symbol"] == "center" and "self.origin()" in row["pinned_hunk"] for row in wire["dependency_candidates"]
    )
    assert not deterministic_resolutions(stop, conflicts)


@pytest.mark.parametrize("signature_timeout", [False, True])
def test_local_method_projection_cites_actual_parent_factory_and_arithmetic(
    repo, run_git, tmp_path, monkeypatch, signature_timeout
):
    from lgit import rebase_reorder

    if signature_timeout:

        def unavailable(*args):
            raise rebase_reorder._EvidenceTimeout("signature search exceeded its budget")

        monkeypatch.setattr(rebase_reorder, "_factory_signatures", unavailable)
    source = """fn f(ui: &Ui, node: Node) -> f32 {
	let (root, at) = (ui.rect(node), ui.rect(node));
	let left = (at.x + at.w / 2.0 - root.x).max(0.0);
	let bottom = root.y + root.h - at.y + 8.0;
	left + bottom
}
"""
    rendered = source.replace("at.x + at.w / 2.0", "at.center().x").replace("root.y + root.h", "root.bottom()")
    provider = "impl Ui {\n\tpub fn rect(&self, node: Node) -> gfx::Rect { query(node) }\n}\n"
    old_rect = "impl Rect {\n\tpub fn bottom(&self) -> f32 { self.y + self.h }\n}\n"
    new_rect = old_rect.replace(
        "impl Rect {\n",
        "impl Rect {\n\tpub fn center(&self) -> Point { self.origin() + self.size() * 0.5 }\n",
    )
    path = b"view.rs"
    plan = _series(
        repo,
        run_git,
        {path.decode(): source, "ui.rs": provider, "old_rect.rs": old_rect},
        {"rect.rs": new_rect},
        {path.decode(): rendered},
    )
    stop = Stop(repo, tmp_path / "state", plan, "checkpoint", plan.source, ())
    evidence = reorder_checkpoint_evidence(stop, plan.cut, [path])[path]
    choices = {item["symbol"]: item for item in evidence.wire()["witnessed_local_inverses"]}
    assert choices["center"]["replay_parent"].strip() == "let left = (at.x + at.w / 2.0 - root.x).max(0.0);"
    assert "ui.rect(node)" in choices["center"]["receiver_binding"]
    if signature_timeout:
        assert "parent_factory_signatures" not in choices["center"]
    else:
        assert choices["center"]["parent_factory_signatures"][0]["signature"].startswith(
            "pub fn rect(&self, node: Node) -> gfx::Rect"
        )
    assert evidence.required(choices["center"]["authored"])
    assert evidence.parent_api(choices["center"]["authored"]) == choices["center"]["replay_parent"]
    assert evidence.parent_api(choices["center"]["authored"].replace(".max(0.0)", ".max(0.1)")) is None
    scoped = evidence.wire([choices["center"]["authored"]])
    assert all(item["symbol"] == "center" for item in scoped["dependency_candidates"])
    assert [item["symbol"] for item in scoped["witnessed_local_inverses"]] == ["center"]
    assert evidence.violation(rendered) is None  # Evidence is not an inference that every same-named method is invalid.


def test_checkpoint_checks_complete_source_after_an_approved_conflict_edit(repo, run_git, tmp_path):
    path = "view.rs"
    plan = _series(repo, run_git, {path: _WHEEL}, {path: _WHEEL_MIGRATED}, {path: _WHEEL_AUTHORED + _NEW_FEATURE})
    run_git(repo, "checkout", "--detach", plan.cut)
    assert run_git(repo, "cherry-pick", plan.source, check=False).returncode == 1
    state = tmp_path / "state"
    state.mkdir()
    stop = Stop(repo, state, plan, "replay", plan.source, unmerged(repo))
    receipt = ConflictReceipt.open(stop)
    fragment = "if ev.precise { dy } else { dy * 33.0 }"
    incomplete = _WHEEL.replace(fragment, "if ev.precise { d.y } else { d.y * 34.0 }") + _NEW_FEATURE
    (repo / path).write_text(incomplete)
    run_git(repo, "add", path)
    receipt.finish(Stop(repo, state, plan, "replay", plan.source, unmerged(repo)))
    run_git(repo, "-c", "core.editor=true", "cherry-pick", "--continue")
    native = _native(repo, run_git, plan.source, plan.cut, plan.commits[0])
    verifier = CheckpointVerifier(repo, state, plan, CommitConfig())
    disputed: set[bytes] = set()
    attested, reason = verifier.verify(plan.source, lambda: native, semantic_paths=disputed)
    assert attested is None
    assert reason and "parent API" in reason
    assert disputed == {path.encode()}


@pytest.mark.parametrize("declaration_timeout", [False, True])
def test_checkpoint_rejects_a_clean_new_api_call_even_when_the_endpoint_tree_matches(
    repo, run_git, tmp_path, monkeypatch, declaration_timeout
):
    from lgit import rebase_reorder

    if declaration_timeout:

        def unavailable(*args):
            raise rebase_reorder._EvidenceTimeout("declaration search exceeded its budget")

        monkeypatch.setattr(rebase_reorder, "_definitions", unavailable)
    consumer = "fn render(control: &Control) {\n\tpaint(control.x);\n}\n"
    api = "impl Control {\n\tpub fn position(&self) -> f32 { self.x }\n}\n"
    changed = consumer.replace("control.x", "control.position()")
    plan = _series(
        repo,
        run_git,
        {"consumer.rs": consumer},
        {"api.rs": api},
        {"consumer.rs": changed, "unrelated.rs": "fn paint() { record(42); }\n"},
    )
    parent = plan.cut
    run_git(repo, "checkout", "--detach", parent)
    run_git(repo, "cherry-pick", plan.source)
    intermediate = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    tree = run_git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    run_git(repo, "cherry-pick", plan.commits[0])
    assert (
        run_git(repo, "rev-parse", "HEAD^{tree}").stdout == run_git(repo, "rev-parse", plan.source + "^{tree}").stdout
    )
    run_git(repo, "checkout", "--detach", intermediate)
    verifier = CheckpointVerifier(repo, tmp_path / "state", plan, CommitConfig())
    disputed = set()
    native = NativeAction(
        "pick", plan.source, (plan.commits[0],), (parent,), (parent,), parent, "produced", intermediate, tree
    )
    receipt, reason = verifier.verify(plan.source, lambda: native, semantic_paths=disputed)
    assert receipt is None
    assert reason and "parent API" in reason
    # With the declaration scan unavailable, record() in the new file has no
    # parent-API proof either. Neither path may be certified just from the tip.
    assert disputed == ({b"consumer.rs", b"unrelated.rs"} if declaration_timeout else {b"consumer.rs"})
