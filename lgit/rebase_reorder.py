"""Transport local edits across ancestors replayed later in a linear reorder."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import tomllib
from collections import Counter, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

from tree_sitter import Node

from .errors import GitError
from .rebase_oracle import _GIT_TIMEOUT, REGULAR, _batch_objects, _commit_infos, safe_path, tree_entries
from .rebase_plan import native_git_env
from .rebase_regions import lf_lines
from .rebase_types import Conflict, Plan, Resolution, Stage, Stop, blob_sizes
from .rebase_workspace_git import is_private_checkout
from .syntax_tree import parse

_MAX_BLOB = 256_000
_MAX_LINES = 5000
_MAX_REFS = 40
_MAX_HINTS = 12
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_REF = re.compile(rf"(?:\.|::)\s*({_IDENT})|\b([A-Z][A-Za-z0-9_]*)\b|\b({_IDENT})\s*\(")
_API_REF = re.compile(rf"\.\s*({_IDENT})\s*\(|\b([A-Z][A-Za-z0-9_]*)\b|\b({_IDENT})\s*\(")
_METHOD = re.compile(rf"(?<![\w.])(?P<binding>{_IDENT})\.(?P<method>{_IDENT})\(\)(?:\.{_IDENT})?")
_SOURCE = frozenset({b".rs", b".py", b".js", b".jsx", b".ts", b".tsx", b".go", b".rb", b".java", b".kt", b".swift"})
_DECL = r"(?:\b(?:fn|def|function|class|struct|enum|trait|type|interface)\s+|\bpub\s+(?:\([^)]*\)\s*)?)"
_DECL_TAIL = r"[[:space:]]*[(:<{=]"
_TEXT = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)'|//[^\n]*|/\*.*?\*/", re.S)
_FIELDS = rb"[A-Za-z_][A-Za-z0-9_]*"
_PLACE = rb"(?:self|" + _FIELDS + rb")(?:\." + _FIELDS + rb")*"
_DESTRUCTURE = re.compile(rb"let\s+\[\s*([^\[\]]+)\s*\]\s*=\s*(" + _PLACE + rb")\s*;")
_TUPLE = re.compile(rb"let\s+\(\s*([^()]+)\s*\)\s*=\s*\(([^()]+)\)\s*;")
_ALIAS = re.compile(rb"let\s+(" + _FIELDS + rb")\s*=\s*(" + _PLACE + rb")\s*;")
_USE = re.compile(rb"use\s+(?:[A-Za-z_][A-Za-z0-9_]*::)+[A-Za-z_][A-Za-z0-9_]*;")


@dataclass(frozen=True, slots=True)
class _Crossed:
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class _Change:
    start: int
    end: int
    new_start: int
    new_end: int
    old: str
    new: str

    def wire(self) -> dict[str, Any]:
        return {
            "before_lines": [self.start + 1, self.end + 1],
            "after_lines": [self.new_start + 1, self.new_end + 1],
            "before": _clip(self.old, 440),
            "after": _clip(self.new, 570),
        }


def _clip(text: str, size: int) -> str:
    return text if len(text) <= size else text[: size * 3 // 4] + "\n[excerpt]\n" + text[-size // 4 :]


def _changes(old: list[str], new: list[str]) -> list[_Change]:
    return [
        _Change(a, b, c, d, "".join(old[a:b]), "".join(new[c:d]))
        for tag, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
        if tag != "equal"
    ]


def _touches(a: int, b: int, c: int, d: int) -> bool:
    if a == b:
        return c <= a <= d
    if c == d:
        return a <= c <= b
    return a < d and c < b


def _refs(text: str, pattern: re.Pattern[str] = _REF) -> set[str]:
    return {next(v for v in row if v) for row in pattern.findall(_TEXT.sub("", text))}


def _local_lines(text: str) -> set[str]:
    return {line.strip() for line in lf_lines(text) if _refs(line) and len(line) >= 8}


@dataclass(frozen=True, slots=True)
class ReorderEvidence:
    """Hints are read-only. Only exact conflict resolutions below grant write authority."""

    local: tuple[dict[str, Any], ...]
    dependencies: tuple[dict[str, Any], ...]
    choices: tuple[dict[str, Any], ...]
    symbols: frozenset[str]
    affected_lines: frozenset[str]
    risk: bool
    contract_key: tuple[str, ...]
    _proof: bytes | None = None
    _binding_scopes: tuple[tuple[str, bytes], ...] = ()
    _obligations: frozenset[str] = frozenset()
    _parent_api: tuple[tuple[str, str], ...] = ()

    def parent_api(self, authored: str) -> str | None:
        """Return a finite exact choice for a pinned authored line, not an edit grant."""
        for before, after in self._parent_api:
            if before == authored:
                return after
        return None

    def adaptations(self, result: str) -> tuple[tuple[int, int, str], ...]:
        """Return exact inverses as Python character spans, not permission to edit."""
        if not self._binding_scopes:
            return ()
        data = result.encode()
        root = parse(data, "rust")
        if root is None or root.has_error:
            return ()
        edits = []
        scopes = dict(self._binding_scopes)
        for choice in self.choices:
            if choice["kind"] != "local_binding_expansion" or choice["scope"] not in scopes:
                continue
            function = _unique_function(root, data, choice["scope"].encode())
            if function is None or (body := function.child_by_field_name("body")) is None:
                continue
            prior = choice["prior_binding"].encode()
            authored = choice["authored_binding"].encode()
            alias = _ALIAS.fullmatch(authored)
            assert alias is not None
            names = {key.encode(): value.encode() for key, value in choice["field_uses"].items()}
            shadowed = _closure_shadows(body, data, alias[1])
            local = [
                (node.start_byte, node.end_byte, prior)
                for node in body.named_children
                if node.type == "let_declaration" and _slice(data, node) == authored
            ]
            local.extend(
                (field.start_byte, field.end_byte, names[_slice(data, field)])
                for field in _nodes(body, "field_expression")
                if _slice(data, field) in names and not any(a <= field.start_byte < b for a, b in shadowed)
            )
            start = function.start_byte
            normalized = _apply(_slice(data, function), [(a - start, b - start, text) for a, b, text in local])
            if local and normalized == scopes[choice["scope"]]:
                edits.extend(local)
        offset = cursor = 0
        spans = []
        for start, end, text in sorted(edits):
            offset += len(data[cursor:start].decode())
            after = offset + len(data[start:end].decode())
            spans.append((offset, after, text.decode()))
            offset, cursor = after, end
        return tuple(spans)

    def violation(self, result: str) -> str | None:
        """Recognize unadapted witnessed local uses without guessing types from names."""
        if not self.choices:
            return None
        data = result.encode()
        root = parse(data, "rust")
        if root is None or root.has_error:
            return None  # The caller checks syntax separately.
        for choice in self.choices:
            if choice["kind"] == "relocated_migration_import" and choice.get("unavailable"):
                imported = choice["authored_import"].encode()
                namespace = imported.split()[1].split(b"::", 1)[0]
                if any(
                    node.type == "use_declaration" and _slice(data, node) == imported for node in root.named_children
                ) and not re.search(rb"\b(?:mod|as|extern\s+crate)\s+" + namespace + rb"\b", data):
                    return "A relocated import still names a dependency added only by the deferred migration."
            if choice["kind"] != "local_binding_expansion":
                continue
            function = _unique_function(root, data, choice["scope"].encode())
            if function is None or (body := function.child_by_field_name("body")) is None:
                continue
            old = choice["prior_binding"].encode()
            authored = choice["authored_binding"].encode()
            match = _ALIAS.fullmatch(authored)
            assert match is not None
            alias = match[1]
            bindings = [node for node in body.named_children if node.type == "let_declaration"]
            stale_binding = next((node for node in bindings if _slice(data, node) == authored), None)
            prior_binding = next((node for node in bindings if _slice(data, node) == old), None)
            if stale_binding is None and prior_binding is None:
                continue
            shadowed = _closure_shadows(body, data, alias)
            binding = stale_binding or prior_binding
            assert binding is not None
            uses = {key.encode() for key in choice["field_uses"]}
            stale = False
            for node in _nodes(function, "identifier"):
                if _slice(data, node) != alias or any(a <= node.start_byte < b for a, b in shadowed):
                    continue
                parent = node.parent
                if parent is not None and parent == stale_binding and parent.child_by_field_name("pattern") == node:
                    continue
                if (
                    parent is None
                    or node.start_byte < binding.end_byte
                    or parent.type != "field_expression"
                    or parent.child_by_field_name("value") != node
                ):
                    break  # Another definition or unsupported use: not a proved dangling field.
                stale |= _slice(data, parent) in uses
            else:
                if stale:
                    return "A witnessed field projection still uses the deferred array-to-field API in its original local scope."
        return None

    def required(self, authored: str) -> bool:
        return bool(self._obligations & _local_lines(authored))

    def relevant(self, authored: str) -> bool:
        return bool(self.affected_lines & _local_lines(authored) or self.symbols & _refs(authored))

    def wire(self, authored: Sequence[str] | None = None) -> dict[str, Any]:
        local, dependencies, choices, finite = self.local, self.dependencies, self.choices, self._parent_api
        if authored is not None:
            lines = {line for text in authored for line in lf_lines(text)}
            selected = {line.strip() for line in lines}
            refs = {name for text in authored for name in _refs(text)}
            local = tuple(
                crossing
                for crossing in local
                if any(selected & _local_lines(edit["after"]) for edit in crossing["authored"])
            )
            dependencies = tuple(
                row for row in dependencies if row.get("symbol") in refs or row["kind"] == "incomplete"
            )
            choices = tuple(hint for hint in choices if _intersects_hint(hint, selected))
            finite = tuple((before, after) for before, after in finite if before in lines)
        return {
            "contract": (
                "Crossed commits below were ancestors of the authored action but are scheduled after this replay. "
                "Keep the feature behavior on the replay parent's API. Scope edits to affected uses and imports, "
                "including clean-applied uses. Linked definitions are candidates, not proof of receiver type. "
                "Keep unrelated edits. The exact same-site parent text is a localized alternative, not authority "
                "to restore other statements. A same-spelled definition in another type is not a substitute."
            ),
            "local_crossings": local,
            "dependency_candidates": dependencies,
            "witnessed_local_inverses": choices,
            "parent_api_candidates": [{"authored": before, "replacement": after} for before, after in finite],
        }


def _intersects_hint(hint: dict[str, Any], selected: set[str]) -> bool:
    if hint["kind"] == "same_site_expression":
        return hint["authored"].strip() in selected
    if hint["kind"] == "relocated_migration_import":
        return hint["authored_import"] in selected
    if hint["kind"] == "local_binding_expansion":
        uses = hint["field_uses"]
        return hint["authored_binding"] in selected or any(use in line for use in uses for line in selected)
    return False


@lru_cache(maxsize=16)
def _crossed(work: Path, plan: Plan, original: str) -> tuple[str, tuple[_Crossed, ...]] | None:
    if not plan.pure_reorder or not plan.order or plan.merges or original not in plan.order:
        return None
    old_pos = plan.commits.index(original)
    later = set(plan.order[plan.order.index(original) + 1 :])
    earlier = plan.commits[:old_pos]
    if later.isdisjoint(earlier):
        return None
    pinned = _commit_infos(work, (*earlier, original))
    parents = pinned[original]["parents"]
    if len(parents) != 1:
        return None
    parent = parents[0]
    result = []
    for candidate in reversed(earlier):
        if candidate != parent or len(pinned[candidate]["parents"]) != 1:
            break  # Only an actual original ancestor can supply this evidence.
        (parent,) = pinned[candidate]["parents"]
        if candidate in later:
            result.append(_Crossed(parent, candidate))
    return (parents[0], tuple(result)) if result else None


def has_crossed_ancestors(work: Path, plan: Plan, original: str) -> bool:
    return _crossed(work, plan, original) is not None


class _EvidenceTimeout(Exception):
    """A bounded search did not finish; absence of results is not an API proof."""


def _patch_lines(work: Path, args: Sequence[str], *, allowed: tuple[int, ...] = (0,)) -> Iterator[str]:
    env = native_git_env(private=is_private_checkout(work))
    env["GIT_ALLOW_PROTOCOL"] = ""
    # Git pickaxe may select a large file with a two-line API change. Limit
    # every Python-side read and keep the bulk output only in a temporary file.
    with tempfile.TemporaryFile() as patch:
        try:
            result = subprocess.run(
                ["git", "--glob-pathspecs", "-c", "core.quotePath=true", *args],
                cwd=work,
                env=env,
                stdout=patch,
                stderr=subprocess.DEVNULL,
                timeout=_GIT_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise _EvidenceTimeout(f"pinned Git {args[0]} exceeded its {_GIT_TIMEOUT}s evidence budget") from exc
        except OSError as exc:
            raise GitError(f"cannot run Git {args[0]} for reorder evidence: {exc}") from exc
        if result.returncode not in allowed:
            raise GitError(f"Git {args[0]} for scoped reorder evidence returned exit {result.returncode}")
        patch.seek(0)
        while row := patch.readline(2048):
            if not row.endswith(b"\n"):
                while rest := patch.readline(2048):
                    if rest.endswith(b"\n"):
                        break
            yield row.decode("utf-8", "replace").removesuffix("\n")


@lru_cache(maxsize=12)
def _definitions(work: Path, step: _Crossed, refs: tuple[str, ...]) -> dict[str, tuple[dict[str, Any], ...]]:
    """Retain declaration-centered windows, never a full migration patch in memory."""
    if not refs:
        return {}
    names = "(" + "|".join(refs) + ")"
    pick = (
        r"(^|[^[:alnum:]_])(fn|def|function|class|struct|enum|trait|type|interface|pub)"
        r"[[:space:]]+(\([^)]*\)[[:space:]]*)?" + names + _DECL_TAIL
    )
    declarations = re.compile(_DECL + rf"{names}\b\s*[(:<{{=]")
    args = [
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--no-color",
        "--unified=2",
        "-G" + pick,
        step.before,
        step.after,
        "--",
        *(f"**/*{suffix.decode()}" for suffix in sorted(_SOURCE)),
    ]
    found: dict[str, list[dict[str, Any]]] = {}
    previous: deque[str] = deque(maxlen=2)
    sites: dict[tuple[str, str], tuple[list[str], int]] = {}
    old_path = new_path = header = ""

    def flush() -> None:
        for name in {name for name, _ in sites}:
            old = sites.get((name, "-"))
            new = sites.get((name, "+"))
            rows = found.setdefault(name, [])
            if len(rows) >= 24:
                continue
            windows = [window[0] for window in (old, new) if window]
            excerpt = "\n…\n".join("\n".join(window) for window in windows)
            rows.append(
                {
                    "before": step.before,
                    "after": step.after,
                    "old_path": old_path,
                    "new_path": new_path,
                    "symbol": name,
                    "kind": "signature_changed"
                    if old and new
                    else "declaration_added"
                    if new
                    else "declaration_removed",
                    "pinned_hunk": header + "\n" + _clip(excerpt, 630),
                }
            )
        sites.clear()
        previous.clear()

    for row in _patch_lines(work, args):
        if row.startswith("diff --git "):
            flush()
            old_path = new_path = header = ""
        elif row.startswith("@@ "):
            flush()
            header = row
        elif not header:
            if row.startswith("--- "):
                old_path = row[4:]
            elif row.startswith("+++ "):
                new_path = row[4:]
        else:
            for snippet, end in sites.values():
                if len(snippet) < end:
                    snippet.append(row)
            if row.startswith(("+", "-")):
                for match in declarations.finditer(row[1:]):
                    window = [*previous, row]
                    sites.setdefault((match[1], row[0]), (window, len(window) + 3))
            previous.append(row)
    flush()
    return {name: tuple(rows) for name, rows in found.items()}


def _method_projections(
    current: str, base: list[str], authored: Sequence[_Change], symbols: set[str]
) -> list[dict[str, Any]]:
    """Show anchored expression alternatives; unchanged statements remain outside scope."""
    current_rows = lf_lines(current)
    positions: dict[int, int] = {}
    for a, b, count in SequenceMatcher(None, base, current_rows, autojunk=False).get_matching_blocks():
        positions.update((a + i, b + i) for i in range(count))
    choices = []
    for edit in authored:
        old, new = lf_lines(edit.old), lf_lines(edit.new)
        if len(old) != len(new):
            continue
        for i, (before, after) in enumerate(zip(old, new, strict=True)):
            if max(len(before), len(after)) > 720 or (line := positions.get(edit.start + i)) is None:
                continue  # No exact older same-site expression.
            for match in _METHOD.finditer(after):
                if match["method"] not in symbols:
                    continue
                prefix, suffix = after[: match.start()], after[match.end() :]
                if (
                    not before.startswith(prefix)
                    or not before.endswith(suffix)
                    or len(prefix) + len(suffix) >= len(before)
                ):
                    continue
                expr = before[len(prefix) : len(before) - len(suffix)]
                if not expr.startswith(match["binding"] + ".") or not re.fullmatch(r"[\w.\s+*/-]+", expr):
                    continue
                if not re.search(r"[+*/-]", expr):
                    continue
                choices.append(
                    {
                        "kind": "same_site_expression",
                        "symbol": match["method"],
                        "authored_line": edit.new_start + i + 1,
                        "replay_parent_line": line + 1,
                        "authored": after,
                        "replay_parent": before,
                        "_receiver": match["binding"],
                        "_method_spelling": match[0],
                        "_expression": expr,
                        "constraint": (
                            "Preserve the enclosing statement. Use this exact parent arithmetic if the helper "
                            "depends on the deferred API; an already-available equivalent helper can remain."
                        ),
                    }
                )
    return choices[:16]


@lru_cache(maxsize=16)
def _factory_signatures(work: Path, parent: str, names: tuple[str, ...]) -> dict[str, tuple[dict[str, Any], ...]]:
    if not names:
        return {}
    alternates = "(" + "|".join(names) + ")"
    use = r"^[[:space:]]*pub[[:space:]]+(const[[:space:]]+)?fn[[:space:]]+" + alternates + r"\([[:space:]]*&"
    matches = re.compile(
        rf"^\s*pub\s+(?:const\s+)?fn\s+{alternates}\(&\s*(?:mut\s+)?self\b[^)]*\)\s*->\s*{_IDENT}(?:::{_IDENT})*"
    )
    found: dict[str, list[dict[str, Any]]] = {}
    args = ["grep", "-I", "--no-color", "--full-name", "-n", "-z", "-m", "4", "-E", use, parent, "--", "**/*.rs"]
    for row in _patch_lines(work, args, allowed=(0, 1)):
        fields = row.split("\0", 2)
        if len(fields) != 3:
            continue
        path = fields[0].removeprefix(parent + ":")
        if not path.endswith(".rs") or not (match := matches.match(fields[2])):
            continue
        bucket = found.setdefault(match[1], [])
        if len(bucket) < 4:
            bucket.append(
                {"commit": parent, "path": path, "line": int(fields[1]), "signature": _clip(fields[2].strip(), 220)}
            )
    return {key: tuple(rows) for key, rows in found.items()}


def _bind_receivers(work: Path, parent: str, current: str, sites: Sequence[dict[str, Any]]) -> None:
    """Link a precise site to its local receiver construction and pinned API signature."""
    if not sites:
        return
    data = current.encode()
    root = parse(data, "rust")
    if root is None or root.has_error:
        return
    functions = tuple(_nodes(root, "function_item"))
    links = []
    for site in sites:
        row = site["replay_parent_line"] - 1
        name = site["_receiver"].encode()
        scopes = [fn for fn in functions if fn.start_point.row <= row <= fn.end_point.row]
        if not scopes:
            continue
        scope = min(scopes, key=lambda node: node.end_byte - node.start_byte)
        claims = []
        for binding in _nodes(scope, "let_declaration"):
            pattern = binding.child_by_field_name("pattern")
            value = binding.child_by_field_name("value")
            if pattern is None or value is None or binding.end_point.row >= row:
                continue
            pairs: Iterator[tuple[Node, Node]]
            if pattern.type == "tuple_pattern" and value.type == "tuple_expression":
                patterns, values = pattern.named_children, value.named_children
                if len(patterns) != len(values):
                    continue
                pairs = zip(patterns, values, strict=True)
            else:
                pairs = iter(((pattern, value),))
            for bound, expression in pairs:
                if bound.type == "identifier" and _slice(data, bound) == name:
                    claims.append((binding, expression))
        if len(claims) != 1:
            continue
        binding, expr = claims[0]
        function = expr.child_by_field_name("function") if expr.type == "call_expression" else None
        member = (
            function.child_by_field_name("field")
            if function is not None and function.type == "field_expression"
            else None
        )
        if member is None or not re.fullmatch(_FIELDS, _slice(data, member)):
            continue
        factory = _slice(data, member).decode()
        links.append((site, factory, _clip(_slice(data, binding).decode(), 260)))
    for site, _, binding_source in links:
        site["receiver_binding"] = binding_source
    try:
        signatures = _factory_signatures(work, parent, tuple(sorted({name for _, name, _ in links})))
    except _EvidenceTimeout:
        # The exact same-site expressions and their receiver bindings are still pinned.
        # A declaration excerpt is advisory, never used to prove an inverse.
        return
    for site, name, _ in links:
        if name in signatures:
            site["parent_factory_signatures"] = signatures[name][:2]


def _call_arguments(line: str) -> tuple[bytes, list[Node], bytes] | None:
    """A single call statement, with its untouched indentation and line ending kept by callers."""
    raw = line.encode()
    root = parse(raw, "rust")
    if root is None or root.has_error or len(root.named_children) != 1:
        return None
    (statement,) = root.named_children
    if statement.type != "expression_statement" or len(statement.named_children) != 1:
        return None
    (call,) = statement.named_children
    if call.type != "call_expression":
        return None
    function = call.child_by_field_name("function")
    arguments = call.child_by_field_name("arguments")
    if not function or not arguments:
        return None
    return _slice(raw, function), arguments.named_children, raw


def _tuple_call_choices(
    current: str, base: str, authored: Sequence[_Change], sites: Sequence[dict[str, Any]]
) -> list[tuple[int, str, str]]:
    """Use a witnessed tuple→constructor call and scalar projections to offer an exact old statement."""
    options: dict[str, set[str]] = {}
    for site in sites:
        options.setdefault(site["_method_spelling"], set()).add(site["_expression"])
    if not options:
        return []
    old_rows, base_rows = lf_lines(current), lf_lines(base)
    alternatives = []
    for migration in _changes(old_rows, base_rows):
        before, after = lf_lines(migration.old), lf_lines(migration.new)
        if len(before) != len(after):
            continue
        for edit in authored:
            old, new = lf_lines(edit.old), lf_lines(edit.new)
            if len(old) != len(new):
                continue
            for pos in range(max(migration.new_start, edit.start), min(migration.new_end, edit.end)):
                prior, migrated, feature = (
                    before[pos - migration.new_start],
                    after[pos - migration.new_start],
                    new[pos - edit.start],
                )
                if max(map(len, (prior, migrated, feature))) > 720 or prior == feature:
                    continue
                changed = _tuple_call_choice(prior, migrated, feature, options)
                if changed:
                    alternatives.append((edit.new_start + pos - edit.start, feature, changed))
    return alternatives


def _tuple_call_choice(prior: str, migrated: str, feature: str, options: dict[str, set[str]]) -> str | None:
    parsed = (_call_arguments(prior), _call_arguments(migrated), _call_arguments(feature))
    if any(item is None for item in parsed):
        return None
    previous, post, authored = parsed
    assert previous is not None and post is not None and authored is not None
    if not (previous[0] == post[0] == authored[0] and len(previous[1]) == len(post[1]) == len(authored[1])):
        return None
    proven = False
    for old, new, feature_arg in zip(previous[1], post[1], authored[1], strict=True):
        old_text, new_text, feature_text = (
            _slice(src, node)
            for src, node in (
                (previous[2], old),
                (post[2], new),
                (authored[2], feature_arg),
            )
        )
        if old_text == new_text == feature_text:
            continue
        if old.type != "tuple_expression" or new.type != "call_expression" or proven:
            return None
        fn, args = new.child_by_field_name("function"), new.child_by_field_name("arguments")
        if not fn or not args or fn.type != "scoped_identifier":
            return None
        tuple_items = [_slice(previous[2], item).decode() for item in old.named_children]
        if tuple_items != [_slice(post[2], item).decode() for item in args.named_children]:
            return None  # Constructor migration must not alter the old arguments.
        expression = feature_text.decode()
        feature_fn = feature_arg.child_by_field_name("function")
        feature_args = feature_arg.child_by_field_name("arguments")
        if feature_fn and feature_args and _slice(authored[2], feature_fn) == _slice(post[2], fn):
            restored = []
            for item in feature_args.named_children:
                value = _slice(authored[2], item).decode()
                candidates = options.get(value, {value})
                if len(candidates) != 1:
                    return None
                restored.append(next(iter(candidates)))
            if restored != tuple_items:
                return None
        elif _METHOD.fullmatch(expression):
            components = [
                next(iter(values))
                for key, values in options.items()
                if key.startswith(expression + ".") and len(values) == 1
            ]
            if (
                len(components) != len(tuple_items)
                or len(set(tuple_items)) != len(tuple_items)
                or set(components) != set(tuple_items)
            ):
                return None
        else:
            return None
        # No authored change other than the proved argument. Return only the
        # exact slice, retaining comments, indentation and any trailing bytes.
        if (
            authored[2][: feature_arg.start_byte] != previous[2][: old.start_byte]
            or authored[2][feature_arg.end_byte :] != previous[2][old.end_byte :]
        ):
            return None
        proven = True
    return prior if proven else None


def _introduced_calls(migration: _Change) -> set[str]:
    """Recognize exact migrated receiver-and-method spellings, not global names."""
    old, new = lf_lines(migration.old), lf_lines(migration.new)
    calls: set[str] = set()
    if len(old) != len(new):
        return calls
    for before, after in zip(old, new, strict=True):
        for match in _METHOD.finditer(after):
            prefix, suffix = after[: match.start()], after[match.end() :]
            if before.startswith(prefix) and before.endswith(suffix) and len(prefix) + len(suffix) < len(before):
                equivalent = _METHOD.fullmatch(before[len(prefix) : len(before) - len(suffix)])
                if equivalent and equivalent["binding"] == match["binding"] and equivalent[0] != match[0]:
                    calls.add(match[0])
    return calls


def _finite_choices(
    current: str,
    base: str,
    authored: Sequence[_Change],
    sites: Sequence[dict[str, Any]],
    inverses: Sequence[dict[str, Any]],
) -> tuple[tuple[str, str], ...]:
    options: dict[str, dict[int, set[str]]] = {}
    appearances: Counter[str] = Counter(line for edit in authored for line in lf_lines(edit.new))

    def add(index: int, before: str, after: str) -> None:
        if before != after and max(len(before), len(after)) <= 720:
            options.setdefault(before, {}).setdefault(index, set()).add(after)

    for site in sites:
        add(site["authored_line"] - 1, site["authored"], site["replay_parent"])
    for index, before, after in _tuple_call_choices(current, base, authored, sites):
        add(index, before, after)
    for hint in inverses:
        if hint["kind"] == "relocated_migration_import" and hint.get("unavailable"):
            for edit in authored:
                for index, line in enumerate(lf_lines(edit.new), edit.new_start):
                    if line.strip() == hint["authored_import"]:
                        add(index, line, "")
        if hint["kind"] == "local_binding_expansion" and (scope := hint.get("_old_scope")):
            old = lf_lines(scope.decode())
            new = lf_lines(hint["_authored_scope"].decode())
            for change in _changes(old, new):
                previous, new_lines = lf_lines(change.old), lf_lines(change.new)
                if len(previous) != len(new_lines):
                    continue
                for index, (lhs, rhs) in enumerate(zip(previous, new_lines, strict=True), change.new_start):
                    add(hint["_authored_row"] + index, rhs, lhs)
    finite = []
    for before, by_site in options.items():
        values = set().union(*by_site.values())
        if len(values) == 1 and len(by_site) == appearances[before]:
            finite.append((before, values.pop()))
    return tuple(finite[:24])


def _definition_rank(fact: dict[str, Any], path: bytes, context: set[str]) -> tuple[bool, int, str]:
    role = "old_path" if fact["kind"] == "declaration_removed" else "new_path"
    candidate = fact[role].removeprefix("a/").removeprefix("b/")
    stem = os.path.basename(candidate).split(".", 1)[0].lower()
    common = len(os.path.commonprefix((os.fsdecode(path).split("/")[:-1], candidate.split("/")[:-1])))
    return bool(stem and stem in context), common, candidate


def _nodes(root: Node, kind: str) -> Iterator[Node]:
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == kind:
            yield node
        pending.extend(reversed(node.named_children))


def _unique_function(root: Node, data: bytes, name: bytes) -> Node | None:
    matching = [
        node
        for node in _nodes(root, "function_item")
        if (ident := node.child_by_field_name("name")) and _slice(data, ident) == name
    ]
    return matching[0] if len(matching) == 1 else None


def _slice(source: bytes, node: Node) -> bytes:
    return source[node.start_byte : node.end_byte]


def _closure_shadows(root: Node, data: bytes, name: bytes) -> list[tuple[int, int]]:
    shadows = []
    for node in _nodes(root, "closure_expression"):
        params = node.child_by_field_name("parameters")
        if params and any(_slice(data, param) == name for param in params.named_children):
            shadows.append((node.start_byte, node.end_byte))
    return shadows


def _apply(data: bytes, edits: Sequence[tuple[int, int, bytes]]) -> bytes:
    cursor = 0
    result: list[bytes] = []
    for start, end, text in sorted(edits):
        result.extend((data[cursor:start], text))
        cursor = end
    result.append(data[cursor:])
    return b"".join(result)


def _binding_inverse(left: bytes, base: bytes, incoming: bytes) -> dict[str, Any] | None:
    """Prove a local unpack-to-alias cleanup by expanding every use in a full syntax scope."""
    nodes = [parse(data, "rust") for data in (left, base, incoming)]
    if any(node is None or node.has_error for node in nodes):
        return None
    old_root, base_root, new_root = nodes
    assert old_root is not None and base_root is not None and new_root is not None

    def functions(root: Node) -> dict[bytes, Node]:
        pairs = [
            (name.text, node) for node in _nodes(root, "function_item") if (name := node.child_by_field_name("name"))
        ]
        counts = Counter(name for name, _ in pairs)
        return {name: node for name, node in pairs if name and counts[name] == 1}

    old_functions = functions(old_root)
    new_functions = functions(new_root)
    for name, original in functions(base_root).items():
        old, new = old_functions.get(name), new_functions.get(name)
        if (
            old is None
            or new is None
            or any(
                node.prev_named_sibling and node.prev_named_sibling.type == "attribute_item"
                for node in (old, original, new)
            )
        ):
            continue
        old_body, post_body, new_body = (node.child_by_field_name("body") for node in (old, original, new))
        if old_body is None or post_body is None or new_body is None:
            continue
        for prior in old_body.named_children:
            if prior.type != "let_declaration" or not (unpack := _DESTRUCTURE.fullmatch(_slice(left, prior))):
                continue
            locals_ = [part.strip() for part in unpack[1].split(b",")]
            if len(set(locals_)) != len(locals_) or not all(re.fullmatch(_FIELDS, item) for item in locals_):
                continue
            place = unpack[2]
            for post in post_body.named_children:
                if post.type != "let_declaration" or not (packed := _TUPLE.fullmatch(_slice(base, post))):
                    continue
                if [part.strip() for part in packed[1].split(b",")] != locals_:
                    continue
                fields = [part.strip().removeprefix(place + b".") for part in packed[2].split(b",")]
                if (
                    len(fields) != len(locals_)
                    or len(set(fields)) != len(fields)
                    or any(
                        not re.fullmatch(_FIELDS, field) or expr.strip() != place + b"." + field
                        for field, expr in zip(fields, packed[2].split(b","), strict=True)
                    )
                ):
                    continue
                old_src = _slice(left, old)
                post_src = _slice(base, original)
                post_rel = post.start_byte - original.start_byte
                if (
                    old_src
                    != post_src[:post_rel]
                    + _slice(left, prior)
                    + post_src[post_rel + post.end_byte - post.start_byte :]
                ):
                    continue
                for alias in new_body.named_children:
                    match = _ALIAS.fullmatch(_slice(incoming, alias)) if alias.type == "let_declaration" else None
                    if match is None or match[2] != place or match[1] in locals_:
                        continue
                    mapping = dict(zip(fields, locals_, strict=True))
                    # Every use must be a direct field projection of this single binding. A
                    # shadow, capture by an opaque macro, call, or reassignment is not proof.
                    edits = [(alias.start_byte, alias.end_byte, _slice(base, post))]
                    identifiers = list(_nodes(new, "identifier"))
                    all_tokens = re.findall(rb"\b" + match[1] + rb"\b", _slice(incoming, new))
                    uses = [node for node in identifiers if _slice(incoming, node) == match[1]]
                    if len(uses) != len(all_tokens) or any(_slice(incoming, node) in locals_ for node in identifiers):
                        continue
                    shadows = _closure_shadows(new, incoming, match[1])
                    for node in uses:
                        if any(start <= node.start_byte < end for start, end in shadows):
                            continue
                        parent = node.parent
                        if parent == alias and alias.child_by_field_name("pattern") == node:
                            continue
                        if (
                            parent is None
                            or parent.type != "field_expression"
                            or node.start_byte < alias.end_byte
                            or parent.child_by_field_name("value") != node
                            or not (field := parent.child_by_field_name("field"))
                            or _slice(incoming, field) not in mapping
                        ):
                            break
                        edits.append((parent.start_byte, parent.end_byte, mapping[_slice(incoming, field)]))
                    else:
                        new_src = _slice(incoming, new)
                        expanded = _apply(
                            new_src, [(a - new.start_byte, b - new.start_byte, text) for a, b, text in edits]
                        )
                        if len(edits) > 1:
                            return {
                                "kind": "local_binding_expansion",
                                "scope": name.decode(),
                                "authored_binding": _slice(incoming, alias).decode(),
                                "prior_binding": _slice(left, prior).decode(),
                                "field_uses": {
                                    f"{match[1].decode()}.{field.decode()}": local.decode()
                                    for field, local in mapping.items()
                                },
                                "_normalized": [(new.start_byte, new.end_byte, post_src)]
                                if expanded == post_src
                                else None,
                                "_old_scope": old_src if expanded == post_src else None,
                                "_authored_scope": new_src,
                                "_authored_row": new.start_point.row,
                            }
    return None


def _rust_inverses(current: str, base: str, incoming: str) -> list[dict[str, Any]]:
    old, post, new = current.encode(), base.encode(), incoming.encode()
    inverses = []
    if hint := _binding_inverse(old, post, new):
        inverses.append(hint)
    roots = [parse(text, "rust") for text in (old, post, new)]
    if any(root is None or root.has_error for root in roots):
        return inverses
    old_root, post_root, new_root = roots
    assert old_root is not None and post_root is not None and new_root is not None
    for use in post_root.named_children:
        text = _slice(post, use)
        if use.type != "use_declaration" or not _USE.fullmatch(text) or old.count(text) or post.count(text) != 1:
            continue
        moved = next(
            (node for node in new_root.named_children if node.type == "use_declaration" and _slice(new, node) == text),
            None,
        )
        if (
            moved is None
            or new.count(text) != 1
            or use.start_point.row == moved.start_point.row
            or any(
                node.prev_named_sibling and node.prev_named_sibling.type == "attribute_item" for node in (use, moved)
            )
        ):
            continue
        name = text.rsplit(b"::", 1)[-1][:-1]
        word = rb"\b" + name + rb"\b"
        # A moved import is a candidate even if authored code still uses it. It
        # is automatic only if projecting it back leaves no newly authored uses.
        pre_rows = lf_lines(base)
        authored = _changes(pre_rows, lf_lines(incoming))
        used = any(re.search(word, edit.new.encode().replace(text, b"")) for edit in authored)
        line_end = new.find(b"\n", moved.end_byte)
        normalizations = None
        # Restore the original position in the normalized side. Without this,
        # removing the moved line would also manufacture a second deletion.
        next_lf = post.find(b"\n", use.end_byte)
        context_start = post.rfind(b"\n", 0, max(use.start_byte - 1, 0)) + 1
        context_end = post.find(b"\n", next_lf + 1) + 1
        before = post[context_start : use.start_byte]
        after = post[next_lf + 1 : context_end]
        if (
            line_end >= 0
            and next_lf >= 0
            and not used
            and before
            and after
            and not new[moved.end_byte : line_end].strip()
            and not post[use.end_byte : next_lf].strip()
            and new.count(before + after) == 1
        ):
            at = new.index(before + after) + len(before)
            if not moved.start_byte <= at <= line_end + 1:
                normalizations = [(moved.start_byte, line_end + 1, b""), (at, at, post[use.start_byte : next_lf + 1])]
        inverses.append(
            {
                "kind": "relocated_migration_import",
                "authored_import": text.decode(),
                "constraint": "Remove the deferred import only after adapting all uses that need it.",
                "_normalized": normalizations,
            }
        )
    return inverses[:4]


def _rust_import_availability(
    work: Path, parent: str, base: str, original: str, path: bytes, inverses: Sequence[dict[str, Any]]
) -> None:
    relocated = [hint for hint in inverses if hint["kind"] == "relocated_migration_import"]
    if not relocated:
        return
    parts = path.split(b"/")[:-1]
    paths = tuple(b"/".join([*parts[:i], b"Cargo.toml"]) for i in range(len(parts), -1, -1))
    authored = tree_entries(work, base, paths)
    prior = tree_entries(work, parent, paths)
    manifest = next((candidate for candidate in paths if candidate in authored or candidate in prior), None)
    if (
        manifest is None
        or manifest not in prior
        or manifest not in authored
        or tree_entries(work, original, (manifest,)).get(manifest) != authored[manifest]
    ):
        return
    texts = _texts(work, ({manifest: prior[manifest]}, {manifest: authored[manifest]}))
    if len(texts) != 2:
        return

    def dependencies(value: dict[str, Any]) -> set[str]:
        found: set[str] = set()
        for key, entries in value.items():
            if not isinstance(entries, dict):
                continue
            if key in ("dependencies", "dev-dependencies", "build-dependencies"):
                found.update(name.replace("-", "_") for name in entries)
            elif key == "target":
                for target in entries.values():
                    if isinstance(target, dict):
                        found.update(dependencies(target))
        return found

    try:
        old, new = (tomllib.loads(texts[entry]) for entry in (prior[manifest], authored[manifest]))
    except tomllib.TOMLDecodeError:
        return
    if "package" not in old or "package" not in new:
        return
    added = dependencies(new) - dependencies(old)
    for hint in relocated:
        name = hint["authored_import"].split()[1].split("::", 1)[0]
        if name in added:
            hint["unavailable"] = {"manifest": os.fsdecode(manifest), "parent": parent, "authored_parent": base}


def _compose(base: list[str], current: list[str], incoming: list[str]) -> bytes | None:
    upstream, feature = _changes(base, current), _changes(base, incoming)
    if any(_touches(a.start, a.end, b.start, b.end) for a in upstream for b in feature):
        return None
    cursor = 0
    out = []
    for delta in sorted((*upstream, *feature), key=lambda item: item.start):
        out.extend(base[cursor : delta.start])
        out.append(delta.new)
        cursor = delta.end
    out.extend(base[cursor:])
    return "".join(out).encode()


def _texts(work: Path, trees: Sequence[dict[bytes, Stage]]) -> dict[Stage, str]:
    stages = {stage for tree in trees for stage in tree.values() if stage.mode in REGULAR}
    sizes = blob_sizes(work, tuple(dict.fromkeys(stage.oid for stage in stages)))
    stages = {stage for stage in stages if sizes.get(stage.oid, _MAX_BLOB + 1) <= _MAX_BLOB}
    oids = tuple({stage.oid for stage in stages})
    if sum(sizes[oid] for oid in oids) > 8 * _MAX_BLOB:
        return {}
    blobs = _batch_objects(work, "blob", oids)
    result = {}
    for stage in stages:
        data = blobs[stage.oid]
        if b"\0" not in data and data.count(b"\n") <= _MAX_LINES:
            try:
                result[stage] = data.decode()
            except UnicodeDecodeError:
                continue
    return result


@lru_cache(maxsize=8)
def _collect(
    work: Path, plan: Plan, original: str, parent: str, paths: tuple[bytes, ...]
) -> dict[bytes, ReorderEvidence]:
    if not paths:
        return {}
    graph = _crossed(work, plan, original)
    if graph is None:
        return {}
    old_parent, steps = graph
    trees = {
        oid: tree_entries(work, oid, paths)
        for oid in dict.fromkeys(
            (old_parent, original, parent, *(oid for step in steps for oid in (step.before, step.after)))
        )
    }
    texts = _texts(work, tuple(trees.values()))
    results = {}
    for path in paths:
        base, current, incoming = (trees[oid].get(path) for oid in (old_parent, parent, original))
        if not incoming or incoming not in texts or not (base is None or base in texts):
            continue
        base_text = texts[base] if base is not None else ""
        current_text = texts.get(current, "") if current is not None else ""
        incoming_text = texts[incoming]
        base_rows, new_rows = lf_lines(base_text), lf_lines(incoming_text)
        authored = _changes(base_rows, new_rows)
        if not authored:
            continue
        refs = Counter(name for edit in authored for name in _refs(edit.new, _API_REF))
        added = Counter(name for edit in authored for name in _refs(edit.new, _API_REF) - _refs(edit.old, _API_REF))
        sites = _method_projections(current_text, base_rows, authored, set(added)) if path.endswith(b".rs") else []
        site_symbols = {site["symbol"] for site in sites}
        # Prioritize new expressions over all the unrelated identifiers in a
        # changed statement. Keep original and new declarations if both exist.
        local = []
        local_refs: set[str] = set()
        introduced: set[str] = set()
        symbols: set[str] = set()
        affected: set[str] = set()
        dependencies = []
        exact = len(steps) == 1 and current in texts and current != base
        for step in steps:
            before, after = (trees[oid].get(path) for oid in (step.before, step.after))
            exact = exact and (before, after) == (current, base)
            if before != after and after == base and before in texts:
                for migration in _changes(lf_lines(texts[before]), base_rows):
                    local_refs.update(_refs(migration.new, _API_REF) & refs.keys())
                    introduced.update(_introduced_calls(migration))
                    overlap = [
                        edit
                        for edit in authored
                        if _touches(migration.new_start, migration.new_end, edit.start, edit.end)
                    ]
                    if overlap:
                        for edit in overlap:
                            affected.update(_local_lines(edit.new))
                        local.append(
                            {
                                "before": step.before,
                                "after": step.after,
                                "migration": migration.wire(),
                                "authored": [edit.wire() for edit in overlap[:4]],
                            }
                        )
                    # The counterpart can land elsewhere (e.g. a moved import).
                    symbols.update(_refs(migration.new) & refs.keys() - _refs(migration.old))
            if os.path.splitext(path)[1] not in _SOURCE:
                continue
            watched = added.keys() | local_refs
            terms = sorted(
                watched,
                key=lambda name: (
                    name not in site_symbols,
                    -(added[name] * 2 + (name in local_refs)),
                    -refs[name],
                    name,
                ),
            )
            context = {name.lower() for name in _refs(incoming_text)}
            try:
                deps = _definitions(work, step, tuple(sorted(terms[:_MAX_REFS])))
            except _EvidenceTimeout as exc:
                # Do not conclude that a newly used API existed before the crossed action.
                # Retain the sites and ask for ownership; never emit an unproved automatic edit.
                exact = False
                symbols.update(terms)
                dependencies.append(
                    {"before": step.before, "after": step.after, "kind": "incomplete", "reason": str(exc)}
                )
                continue
            for name in terms:
                matches = deps.get(name, ())
                if not any(row["kind"] != "declaration_removed" for row in matches):
                    continue
                symbols.add(name)
                for kind in ("declaration_added", "declaration_removed", "signature_changed"):
                    related = [row for row in matches if row["kind"] == kind]
                    if related:
                        dependencies.append(max(related, key=lambda row: _definition_rank(row, path, context)))
        inverses = _rust_inverses(current_text, base_text, incoming_text) if exact and path.endswith(b".rs") else []
        _rust_import_availability(work, parent, old_parent, original, path, inverses)
        obligations = {
            line.strip()
            for edit in authored
            for line in lf_lines(edit.new)
            if introduced & {match[0] for match in _METHOD.finditer(_TEXT.sub("", line))}
        }
        for hint in inverses:
            if hint["kind"] == "local_binding_expansion":
                uses = (*hint["field_uses"], hint["authored_binding"])
                obligations.update(
                    line.strip() for edit in authored for line in lf_lines(edit.new) if any(use in line for use in uses)
                )
            elif hint["kind"] == "relocated_migration_import":
                obligations.add(hint["authored_import"])
        sites = [site for site in sites if site["symbol"] in symbols]
        _bind_receivers(work, parent, current_text, sites)
        finite = _finite_choices(current_text, base_text, authored, sites, inverses)
        obligations.update(before.strip() for before, _ in finite)
        obligations.update(site["authored"].strip() for site in sites)
        affected.update(obligations)
        proof = None
        normalizations = [edit for item in inverses for edit in (item["_normalized"] or ())]
        if exact and normalizations and base and current and len({base.mode, current.mode, incoming.mode}) == 1:
            normalized = _apply(incoming_text.encode(), normalizations).decode()
            outstanding = _changes(base_rows, lf_lines(normalized))
            if not any(symbols & _refs(edit.new) for edit in outstanding):
                proof = _compose(base_rows, lf_lines(current_text), lf_lines(normalized))
        if local or symbols or dependencies or inverses:
            results[path] = ReorderEvidence(
                tuple(local[:_MAX_HINTS]),
                tuple(dependencies[:_MAX_HINTS]),
                tuple(
                    {key: value for key, value in hint.items() if not key.startswith("_")}
                    for hint in (*inverses, *sites)
                ),
                frozenset(symbols),
                frozenset(affected),
                bool(local or symbols or dependencies),
                tuple(step.after for step in steps),
                proof,
                tuple((hint["scope"], source) for hint in inverses if (source := hint.get("_old_scope")) is not None),
                frozenset(obligations),
                finite,
            )
    return results


def collect_reorder_evidence(stop: Stop, paths: Sequence[bytes]) -> dict[bytes, ReorderEvidence]:
    if stop.phase != "replay" or not stop.original or _crossed(stop.work, stop.plan, stop.original) is None:
        return {}
    return _collect(stop.work, stop.plan, stop.original, stop.head, tuple(sorted({p for p in paths if safe_path(p)})))


def reorder_checkpoint_evidence(stop: Stop, parent: str, paths: Sequence[bytes]) -> dict[bytes, ReorderEvidence]:
    if stop.phase != "checkpoint" or not stop.original or _crossed(stop.work, stop.plan, stop.original) is None:
        return {}
    return _collect(stop.work, stop.plan, stop.original, parent, tuple(sorted({p for p in paths if safe_path(p)})))


def reorder_resolutions(
    stop: Stop, conflicts: Sequence[Conflict], *, evidence: Mapping[bytes, ReorderEvidence] | None = None
) -> list[Resolution]:
    if stop.phase != "replay" or not stop.plan.pure_reorder:
        return []
    if evidence is None:
        evidence = collect_reorder_evidence(stop, [conflict.path for conflict in conflicts])
    possible = [
        conflict for conflict in conflicts if conflict.path in evidence and evidence[conflict.path]._proof is not None
    ]
    if not possible:
        return []
    assert stop.original is not None
    crossed = _crossed(stop.work, stop.plan, stop.original)
    assert crossed is not None
    paths = tuple(conflict.path for conflict in possible)
    commits = crossed[0], stop.head, stop.original
    stages = [tree_entries(stop.work, oid, paths) for oid in commits]
    from .rebase_verify import _attribs_active, validate_scoped_syntax

    edits = []
    for conflict in possible:
        path = conflict.path
        triple = conflict.base, conflict.current, conflict.incoming
        data = evidence[path]._proof
        assert data is not None and conflict.current is not None
        if tuple(tree.get(path) for tree in stages) != triple or any(
            _attribs_active(stop.work, oid, path) for oid in commits
        ):
            continue
        if not validate_scoped_syntax(path, data):
            edits.append(Resolution(path, conflict.current.mode, data=data, driver="reorder-inverse"))
    return edits


@dataclass(frozen=True, slots=True)
class RoundTrip:
    base: Stage
    current: Stage
    incoming: Stage
    restored: Stage

    def resolution(self, path: bytes) -> Resolution:
        return Resolution(path, self.restored.mode, oid=self.restored.oid, driver="reorder-roundtrip")


def reorder_roundtrips(
    work: Path, state_dir: Path, plan: Plan, original: str, parent: str, paths: set[bytes]
) -> dict[bytes, RoundTrip]:
    """Restore only the exact other half of a proved, accepted local inverse."""
    if not paths or not plan.pure_reorder:
        return {}
    from .rebase_verify import _attribs_active, _reachable, _read_json

    source_pos = plan.commits.index(original)
    earlier = set(plan.order[: plan.order.index(original)])
    wanted = tree_entries(work, plan.source, tuple(paths))
    matches: dict[bytes, RoundTrip] = {}
    seen: set[bytes] = set()
    for feature in plan.commits[source_pos + 1 :]:
        if feature not in earlier:
            continue
        approvals = _read_json(state_dir / "resolutions" / f"{feature}.json")
        scope = {
            path for path in wanted if approvals and approvals.get(path.hex(), {}).get("driver") == "reorder-inverse"
        }
        if not scope:
            continue
        checkpoint = _read_json(state_dir / "checkpoints" / f"{feature}.json")
        if not checkpoint or checkpoint["original"] != feature or checkpoint["passed"] is not True:
            continue
        before, accepted = checkpoint["before"], checkpoint["commit"]
        graph = _crossed(work, plan, feature)
        if graph is None or len(graph[1]) != 1 or graph[0] != original or graph[1][0].after != original:
            continue
        if accepted != parent and not _reachable(work, accepted, parent):
            continue
        replayed = _commit_infos(work, (accepted,))[accepted]
        if replayed["parents"] != [before] or checkpoint["parents"] != [before]:
            continue
        step = graph[1][0]
        scoped_paths = tuple(sorted(scope))
        proofs = _collect(work, plan, feature, before, scoped_paths)
        projections = [
            tree_entries(work, oid, scoped_paths) for oid in (step.before, original, feature, accepted, parent)
        ]
        for path in scoped_paths:
            base, incoming, authored, verified, current = (tree.get(path) for tree in projections)
            proof = proofs.get(path)
            row = approvals[path.hex()]
            if (
                not (base and incoming and verified and current == verified and authored == wanted[path])
                or (row["mode"], row["oid"]) != (verified.mode, verified.oid)
                or proof is None
                or proof._proof is None
                or _batch_objects(work, "blob", (verified.oid,))[verified.oid] != proof._proof
                or any(_attribs_active(work, oid, path) for oid in (step.before, original, feature, parent))
            ):
                continue
            if path in seen:
                matches.pop(path, None)
            else:
                matches[path] = RoundTrip(base, current, incoming, authored)
                seen.add(path)
    return matches


def reorder_roundtrip_resolutions(stop: Stop, conflicts: Sequence[Conflict]) -> list[Resolution]:
    if stop.phase != "replay" or not stop.plan.pure_reorder or stop.original is None or not conflicts:
        return []
    from .rebase_verify import reorder_tip_paths

    paths = reorder_tip_paths(stop.work, stop.plan, stop.original, (conflict.path for conflict in conflicts))
    proof = reorder_roundtrips(stop.work, stop.state_dir, stop.plan, stop.original, stop.head, paths)
    return [
        receipt.resolution(conflict.path)
        for conflict in conflicts
        if (receipt := proof.get(conflict.path))
        and (receipt.base, receipt.current, receipt.incoming) == (conflict.base, conflict.current, conflict.incoming)
    ]
