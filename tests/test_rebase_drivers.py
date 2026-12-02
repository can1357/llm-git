from pathlib import Path

import pytest
from lgit.git import get_head_hash, hash_blob
from lgit.rebase_drivers import merge_changelog, structural_resolution
from lgit.rebase_types import Conflict, LiveOperation, Plan, Resolution, Stage, Stop

_CHANGELOG = b"CHANGELOG.md"
_UNRELEASED = b"# Changelog\n\n## [Unreleased]\n\n"
_RELEASE = b"## [1.0.0] - 2026-01-01\n\nThis release has its own wording.\n\n### Fixed\n\n- Existing release note\n"


def _resolve(
    repo: Path,
    path: bytes,
    base: bytes,
    current: bytes,
    incoming: bytes,
    *,
    mode: str = "100644",
    incoming_mode: str | None = None,
) -> Resolution | None:
    head = get_head_hash(repo)
    plan = Plan(head, head, head, (), (), (), True, False, "replay")
    conflict = Conflict(
        path,
        Stage(mode, hash_blob(base, repo)),
        Stage(mode, hash_blob(current, repo)),
        Stage(incoming_mode or mode, hash_blob(incoming, repo)),
    )
    stop = Stop(repo, repo.parent, plan, "replay", head, (conflict,))
    return structural_resolution(stop, conflict)


def test_changelog_new_categories_and_same_gap_entries_keep_order() -> None:
    b = _UNRELEASED + _RELEASE
    c = _UNRELEASED + b"### Added\n\n- Tab numbering\n- Disconnect hosts\n\n" + _RELEASE
    n = _UNRELEASED + b"### Fixed\n\n- Shell chat restore\n\n" + _RELEASE
    joined = c.removesuffix(_RELEASE) + n.removeprefix(_UNRELEASED)
    assert merge_changelog(_CHANGELOG, b, c, n) == joined

    n = _UNRELEASED + b"### Added\n\n- Disconnect hosts\n- CSS `float` fixes\n\n" + _RELEASE
    expected = c.replace(b"- Disconnect hosts\n", b"- Disconnect hosts\n- CSS `float` fixes\n")
    assert merge_changelog(_CHANGELOG, b, c, n) == expected


def test_changelog_applies_revisions_and_deletions_without_rewriting_prose() -> None:
    b = (
        _UNRELEASED
        + (
            b"Please read the migration guide.\n\n### Changed\n\n"
            b"- Reword me\n  across two lines.\n- Keep this anchor\n- Remove me\n\n"
            b"#### Upgrade notes\n\nA separate paragraph.\n\n"
        )
        + _RELEASE
    )
    c = b.replace(b"- Reword me\n  across two lines.", b"- Revised text\n  with exact indentation.")
    n = b.replace(b"- Remove me\n", b"").replace(b"A separate paragraph.", b"Independent prose edit.")
    expected = c.replace(b"- Remove me\n", b"").replace(b"A separate paragraph.", b"Independent prose edit.")
    assert merge_changelog(_CHANGELOG, b, c, n) == expected
    assert merge_changelog(_CHANGELOG, b, c, b.replace(b"- Reword me", b"- Different revision")) is None
    assert merge_changelog(_CHANGELOG, b, c, b.replace(b"- Reword me\n  across two lines.\n", b"")) is None


def test_changelog_preserves_release_move_but_declines_competing_disposition() -> None:
    b = _UNRELEASED + b"### Fixed\n\n- Ship this\n- Keep anchor\n- Another anchor\n\n" + _RELEASE
    c = b.replace(b"- Ship this\n", b"").replace(
        b"- Existing release note\n", b"- Existing release note\n- Ship this\n"
    )
    n = b.replace(b"- Another anchor\n", b"- Another anchor\n- Independent fix\n")
    assert merge_changelog(_CHANGELOG, b, c, n) == c.replace(
        b"- Another anchor\n", b"- Another anchor\n- Independent fix\n"
    )
    n = b.replace(b"- Ship this\n", b"").replace(
        b"### Fixed\n\n- Existing release note", b"### Added\n\n- Ship this\n\n### Fixed\n\n- Existing release note"
    )
    assert merge_changelog(_CHANGELOG, b, c, n) is None


def test_changelog_preserves_scoped_duplicates_and_crlf_without_final_newline() -> None:
    b = (_UNRELEASED + b"### Added\n\n- Old\n\n" + _RELEASE).rstrip(b"\n").replace(b"\n", b"\r\n")
    c = b.replace(b"- Old\r\n", b"- Upstream\r\n- Old\r\n")
    n = b.replace(b"- Old\r\n", b"- Existing release note\r\n- Old\r\n")
    expected = b.replace(b"- Old\r\n", b"- Upstream\r\n- Existing release note\r\n- Old\r\n")
    assert merge_changelog(b"package/CHANGELOG.md", b, c, n) == expected


def test_changelog_does_not_treat_fenced_examples_as_release_headings() -> None:
    b = _UNRELEASED + b"```md\n## [Unreleased]\n### Added\n- Example\n```\n\n### Added\n\n- Baseline\n"
    c = b.replace(b"- Baseline", b"- Current\n- Baseline")
    n = b.replace(b"- Baseline", b"- Incoming\n- Baseline")
    assert merge_changelog(_CHANGELOG, b, c, n) == b.replace(b"- Baseline", b"- Current\n- Incoming\n- Baseline")
    assert merge_changelog(_CHANGELOG, b, c, n.replace(b"```\n", b"")) is None
    assert merge_changelog(_CHANGELOG, b, c, b"\xff") is None


def test_changelog_keeps_opaque_history_and_unchanged_duplicate_notes() -> None:
    history = (
        b"## 1.0.0\n\n### Added\n\n- Released\n\n"
        b"## Before we tracked versions\n\n## Before we tracked versions\n\n"
        b"An old Markdown example follows:\n\n```md\n## [Unreleased]\n<<<<<<< fixture\n>>>>>>> fixture\n"
    )
    b = (
        _UNRELEASED + b"### Added\n\n- Repeated\n- Alpha\n- Repeated\n- Omega\n\n"
        b"#### Linux\n\n- Existing note\n\n#### Mac\n\n- Existing note\n\n" + history
    )
    c = b.replace(b"- Alpha\n", b"- Alpha\n- First note\n").replace(
        b"Linux\n\n- Existing note", b"Linux\n\n- Linux fix"
    )
    n = b.replace(b"- Omega\n", b"- Omega\n- Second note\n").replace(b"Mac\n\n- Existing note", b"Mac\n\n- Mac fix")
    expected = c.replace(b"- Omega\n", b"- Omega\n- Second note\n").replace(
        b"Mac\n\n- Existing note", b"Mac\n\n- Mac fix"
    )
    assert merge_changelog(_CHANGELOG, b, c, n) == expected
    assert merge_changelog(_CHANGELOG, b, c, n.replace(b"- Repeated\n", b"", 1)) is None


def test_changelog_declines_competing_edits_under_ambiguous_subsections() -> None:
    b = _UNRELEASED + b"### Fixed\n\n#### UI\n\n- First\n\n#### UI\n\n- Second\n"
    c = b.replace(b"- First", b"- Current")
    n = b.replace(b"- Second", b"- Incoming")
    assert merge_changelog(_CHANGELOG, b, c, n) is None


_TABLE = (
    b"# Actions\n\n| Action | Behaviour |\n| :--- | :--- |\n"
    b"| `goto_tab:N` | Navigate to tab |\n| `last_tab` | Jump back |\n"
    b"| `focus_pane:DIR` | Focus a pane \\| wrap |\n\nKeep this prose.\n"
)


def test_table_merges_disjoint_rows_and_prose(repo) -> None:
    c = _TABLE.replace(b"Navigate to tab", b"Navigate to numbered tab").replace(b"Jump back", b"Previous tab")
    n = _TABLE.replace(b"Focus a pane", b"Focus Files pane").replace(b"Keep this prose.", b"Revised prose.")
    merged = _resolve(repo, b"docs/reference/actions.md", _TABLE, c, n)
    assert merged is not None
    assert merged.data == c.replace(b"Focus a pane", b"Focus Files pane").replace(
        b"Keep this prose.", b"Revised prose."
    )


def test_table_applies_deletion_and_new_row_but_declines_schema_or_row_collisions(repo) -> None:
    deleted = b"| `last_tab` | Jump back |\n"
    c = _TABLE.replace(deleted, b"")
    n = _TABLE.replace(b"\n\nKeep", b"\n| `next_tab` | Next tab |\n\nKeep")
    merged = _resolve(repo, b"actions.md", _TABLE, c, n)
    assert merged is not None and merged.data == n.replace(deleted, b"")
    for unsafe in (
        _TABLE.replace(b"Jump back", b"Different behaviour"),
        _TABLE.replace(b"| Action | Behaviour |", b"| Other | Behaviour |"),
        _TABLE.replace(b"Jump back |", b"Jump back | extra |"),
        _TABLE.replace(b"\n\nKeep", b"\n| `last_tab` | Duplicate key |\n\nKeep"),
    ):
        assert _resolve(repo, b"actions.md", _TABLE, c, unsafe) is None


def test_table_scopes_repeated_schemas_and_preserves_opaque_markdown(repo) -> None:
    opaque = (
        b"## Appendix\r\n\r\n| Action | Behaviour |\r\n| :--- | :--- |\r\n"
        b"| Aliased | Valid rendered cell | An unrendered surplus cell |\r\n"
        b"| Aliased | Same key in an unrelated table |\r\n\r\n"
        b"```md\r\n### Primary\r\n<<<<<<< literal\r\n>>>>>>> literal\r\n```\r\n"
        b"<!-- Keep this trailing comment byte for byte. -->"
    )
    b = (
        b"# Actions\r\n\r\n## Primary\r\n\r\n| Action | Behaviour |\r\n| :--- | :--- |\r\n"
        b"| ``open `<file>` `` | Open file |\r\n| [browse](#browse) | Browse files |\r\n\r\n"
        b"## Secondary\r\n\r\n| Action | Behaviour |\r\n| :--- | :--- |\r\n"
        b"| search | Search files |\r\n\r\n" + opaque
    )
    c = b.replace(b"Open file", b"Open local file")
    n = b.replace(b"Browse files", b"Browse all files").replace(b"Search files", b"Search folders")
    edit = _resolve(repo, b"actions.md", b, c, n)
    assert edit is not None and edit.data == n.replace(b"Open file", b"Open local file")
    competing = b.replace(b"``open `<file>` `` | Open file", b"`open <file>` | Alternate")
    assert _resolve(repo, b"actions.md", b, c, competing) is None


def test_table_refuses_unanchored_duplicate_schemas_and_competing_key_replacements(repo) -> None:
    b = _TABLE + b"\n| Action | Behaviour |\n| :--- | :--- |\n| `different` | An unanchored table |\n"
    c = b.replace(b"Navigate to tab", b"Navigate to numbered tab")
    n = b.replace(b"Jump back", b"Previous tab")
    assert _resolve(repo, b"actions.md", b, c, n) is None

    c = _TABLE.replace(b"`last_tab`", b"`return_tab`")
    n = _TABLE.replace(b"`last_tab`", b"[previous_tab](#previous)")
    assert _resolve(repo, b"actions.md", _TABLE, c, n) is None


def test_anchored_provider_list_uses_distinct_gaps_not_generic_union(repo) -> None:
    b = "# Providers\n\nAnthropic · OpenAI · Other\n".encode()
    c = b.replace(b"Anthropic", "Anthropic · ArkaneCloud".encode())
    n = b.replace(b"OpenAI", "OpenAI · Refuseless".encode())
    merged = _resolve(repo, b"README.md", b, c, n)
    assert merged is not None and merged.data == c.replace(b"OpenAI", "OpenAI · Refuseless".encode())
    assert (
        _resolve(
            repo, b"README.md", b, c, n.replace(n.splitlines()[2], "Anthropic · Refuseless · OpenAI · Other".encode())
        )
        is None
    )


_SET_PATH = b"packages/catalog/scripts/generate-models.ts"
_SET = b'const CREDENTIAL_SCOPED_PROVIDERS = new Set(["devin", "modal"]);\nexport const scoped = CREDENTIAL_SCOPED_PROVIDERS.has("modal");\n'


def test_registered_membership_set_can_combine_additions_and_rejects_order_observers(repo) -> None:
    c = _SET.replace(b'"modal"]', b'"modal", "arkanecloud"]')
    n = _SET.replace(b'"modal"]', b'"modal", "refuseless"]')
    merged = _resolve(repo, _SET_PATH, _SET, c, n)
    assert merged is not None and merged.data == c.replace(b'"arkanecloud"]', b'"arkanecloud", "refuseless"]')
    assert _resolve(repo, b"elsewhere.ts", _SET, c, n) is None

    def observe(text: bytes) -> bytes:
        return text.replace(b'CREDENTIAL_SCOPED_PROVIDERS.has("modal")', b"[...CREDENTIAL_SCOPED_PROVIDERS]")

    assert _resolve(repo, _SET_PATH, *map(observe, (_SET, c, n))) is None


_IMPORTS = b'import { existing } from "./approval";\n\nexport const keep = existing();\n'


def test_parsed_imports_combine_distinct_named_bindings_and_new_module(repo) -> None:
    c = _IMPORTS.replace(b"existing }", b"existing, canToolAllowAvoidPrompt }").replace(
        b'"./approval";\n', b'"./approval";\nimport { owningSessionId } from "./session-id";\n'
    )
    n = _IMPORTS.replace(b"existing }", b"existing, truncateForPrompt }")
    merged = _resolve(repo, b"tools/bash.ts", _IMPORTS, c, n, mode="100755")
    assert merged is not None and merged.mode == "100755"
    assert merged.data == c.replace(b"canToolAllowAvoidPrompt }", b"canToolAllowAvoidPrompt, truncateForPrompt }")

    comment = b'import "./setup";\n\n// Approval bindings are grouped here.\n'
    with_comment = _resolve(repo, b"tools/bash.ts", comment + _IMPORTS, comment + c, comment + n)
    assert with_comment is not None and with_comment.data == comment + merged.data


@pytest.mark.parametrize(
    "left,right",
    [
        (b"existing, foo as alias }", b"existing, bar as alias }"),
        (b"renamed as existing }", b"existing, other }"),
        (b"existing, }", b"existing, broken as }"),
    ],
)
def test_parsed_import_declines_alias_collision_rebinding_and_malformed_code(repo, left, right) -> None:
    assert (
        _resolve(
            repo, b"module.ts", _IMPORTS, _IMPORTS.replace(b"existing }", left), _IMPORTS.replace(b"existing }", right)
        )
        is None
    )


def test_import_requests_preserve_runtime_order_and_never_capture_concurrent_reference(repo) -> None:
    c = b'import { left } from "./left";\n' + _IMPORTS
    n = b'import { right } from "./right";\n' + _IMPORTS
    assert _resolve(repo, b"module.ts", _IMPORTS, c, n) is None
    n = b'import "./initialize";\n' + _IMPORTS
    assert _resolve(repo, b"module.ts", _IMPORTS, c, n) is None
    n = _IMPORTS.replace(b"existing()", b"left()")
    assert _resolve(repo, b"module.ts", _IMPORTS, c, n) is None
    # No order collision when one addition provably never requests a runtime module.
    n = b'import type { Right } from "./right";\n' + _IMPORTS
    merged = _resolve(repo, b"module.ts", _IMPORTS, c, n)
    assert merged is not None and merged.data == c.splitlines(keepends=True)[0] + n
    duplicate = c + b"const left = 1;\n"
    assert _resolve(repo, b"module.ts", _IMPORTS, duplicate, n) is None
    n = _IMPORTS.replace(b"\n\n", b'\nimport { right } from "./right";\n\n', 1)
    merged = _resolve(repo, b"module.ts", _IMPORTS, c, n)
    assert merged is not None and merged.data == c.splitlines(keepends=True)[0] + n


def test_format_driver_projects_exact_style_on_same_line_as_semantic_edit(repo) -> None:
    b = b'{"limit":1,"tag":"x"}\r\n'
    c = b'{"limit": 1, "tag": "x"}\r\n'
    n = b'{"limit":2,"tag":"x"}'
    merged = _resolve(repo, b"data.json", b, c, n)
    assert merged is not None and merged.data == b'{"limit": 2, "tag": "x"}'
    assert _resolve(repo, b"data.json", b, c, b'{"tag":"x"}') is None
    assert _resolve(repo, b"data.json", b, c.replace(b'"x"', b'"z"'), n) is None


def test_format_driver_does_not_treat_runtime_import_reorder_as_style(repo) -> None:
    b = b'import { a } from "./a";\nimport { b } from "./b";\n\nexport const value = a + b;\n'
    c = b'import { b } from "./b";\nimport { a } from "./a";\n\nexport const value = a + b;\n'
    n = b.replace(b"a + b", b"a - b")
    assert _resolve(repo, b"app.ts", b, c, n) is None


def test_lf_attr_accepts_exact_format_projection_but_not_converted_or_ambiguous_bytes(repo, run_git) -> None:
    rules = repo / ".gitattributes"
    rules.write_text("*.json text=auto eol=lf\nlegacy.json crlf\n")
    run_git(repo, "add", ".gitattributes")
    run_git(repo, "commit", "-m", "attribute policy")
    b = b'{"limit":1}\n'
    c = b'{"limit": 1}\n'
    n = b'{"limit":2}\n'
    edit = _resolve(repo, b"data.json", b, c, n)
    assert edit is not None and edit.data == b'{"limit": 2}\n'
    assert _resolve(repo, b"data.json", b, c, n.replace(b"\n", b"\r\n")) is None
    assert _resolve(repo, b"legacy.json", b, c, n) is None

    rules.write_text("*.json text=auto\n")
    assert _resolve(repo, b"data.json", b, c, n) is None


def test_live_operation_commits_must_share_the_structural_attribute_policy(repo, run_git) -> None:
    (repo / ".gitattributes").write_text("data.json merge=custom\n")
    run_git(repo, "add", ".gitattributes")
    run_git(repo, "commit", "-m", "historical custom merge policy")
    historical = get_head_hash(repo)
    run_git(repo, "rm", "-q", ".gitattributes")
    run_git(repo, "commit", "-m", "policy retired")
    head = get_head_hash(repo)
    b, c, n = b'{"limit":1}\n', b'{"limit": 1}\n', b'{"limit":2}\n'
    conflict = Conflict(b"data.json", *(Stage("100644", hash_blob(data, repo)) for data in (b, c, n)))
    plan = Plan(head, head, head, (), (), (), True, False, "replay")

    def resolve(incoming: str) -> Resolution | None:
        live = LiveOperation("merge", head, "refs/heads/main", (incoming,), (head,), None, "pins")
        return structural_resolution(Stop(repo, repo.parent, plan, "live", None, (conflict,), live), conflict)

    assert resolve(head) is not None
    assert resolve(historical) is None


def test_structural_drivers_respect_mode_custom_merge_and_format_disable(repo, run_git) -> None:
    b = b'{"limit":1}\n'
    c = b'{"limit": 1}\n'
    n = b'{"limit":2}\n'
    assert _resolve(repo, b"mode.json", b, c, n, incoming_mode="100755") is None
    (repo / ".gitattributes").write_text("custom.json merge=custom\nopaque.json binary\nstyle.json -lgit-format\n")
    run_git(repo, "add", ".gitattributes")
    run_git(repo, "commit", "-m", "attribute policy")
    for path in (b"custom.json", b"opaque.json", b"style.json"):
        assert _resolve(repo, path, b, c, n) is None
