"""Source-positioned canonical tokens for syntax-sensitive formatting rules."""

from __future__ import annotations

import ast
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

from tree_sitter import Node

from .syntax_tree import parse

_JS = frozenset({"javascript", "typescript", "tsx"})
SUPPORTED = _JS | {"python", "rust", "go"}
_COMMENTS = frozenset({"comment", "line_comment", "block_comment"})
_JS_OBJECT_TYPES = frozenset({"interface_body", "object_type"})
_TYPE_JOINERS = {"union_type": "|", "intersection_type": "&"}
_GO_SEPARATORS = frozenset(
    {
        "source_file",
        "statement_list",
        "import_spec_list",
        "const_declaration",
        "var_spec_list",
        "type_declaration",
        "field_declaration_list",
        "interface_type",
    }
)
_RUST_DIVERGING = frozenset({"return_expression", "break_expression", "continue_expression"})
_CLOSING = frozenset({")", "]", "}", ">"})
_GO_NUMBER = re.compile(r"^0([BOX])|([EP])(?=[+-]?[0-9_]+i?$)")
_JS_QUOTE = re.compile(rb"\\.|[\x22\x27]", re.DOTALL)

# Canonical tokens are tagged so literal text cannot impersonate syntax or a structural marker.
type Token = tuple[str, bytes]
type Rows = list[tuple[Token, ...]]
type Event = tuple[int, Token]


@dataclass(slots=True)
class FormatTree:
    """Comparable AST events, indexed by source line for extracting formatting from mixed edits."""

    rows: Rows
    tokens: tuple[Token, ...]
    python: str | None


def _python_ast(text: bytes | str, *, expression: bool = False) -> ast.AST | None:
    try:
        # Compiling a comparison key must not print escape warnings from source files.
        with warnings.catch_warnings(action="ignore", category=SyntaxWarning):
            return ast.parse(text, mode="eval" if expression else "exec", type_comments=not expression)
    except SyntaxError, ValueError, RecursionError:
        return None


def _python_structure(text: str) -> str | None:
    root = _python_ast(text)
    if root is None:
        return None
    for node in ast.walk(root):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and getattr(node, "module", None) != "__future__":
            bindings = {alias.asname or alias.name.split(".", 1)[0] for alias in node.names}
            if len(bindings) == len(node.names):
                node.names.sort(key=lambda alias: (alias.name, alias.asname or ""))
    try:
        return ast.dump(root)
    except RecursionError:
        return None


def _text(node: Node) -> bytes:
    return node.text or b""


def _event(node: Node, kind: str, value: bytes = b"") -> Event:
    return node.start_point.row, (kind, value)


def _js_string(node: Node) -> bytes:
    text = _text(node)
    # JSX attributes don't interpret JavaScript escapes.
    if node.parent is not None and node.parent.type == "jsx_attribute":
        return text[1:-1]

    def unquote(match: re.Match[bytes]) -> bytes:
        part = match[0]
        return part[1:] if part in (b"\\'", b'\\"') else part

    return _JS_QUOTE.sub(unquote, text[1:-1])


def _jsx_text(text: bytes) -> bytes:
    # JSX's transform keeps spaces on the first/last physical lines next to inline siblings,
    # trims indentation next to line breaks, and joins the nonempty lines with one space.
    lines = text.replace(b"\r\n", b"\n").replace(b"\r", b"\n").replace(b"\t", b" ").split(b"\n")
    if len(lines) == 1:
        return lines[0]
    parts = (lines[0].rstrip(b" "), *(line.strip(b" ") for line in lines[1:-1]), lines[-1].lstrip(b" "))
    return b" ".join(filter(None, parts))


def _jsx_space(node: Node) -> bool:
    if node.type != "jsx_expression" or node.named_child_count != 1:
        return False
    child = node.named_child(0)
    return child is not None and child.type == "string" and _text(child) in (b"' '", b'" "')


def _jsx_children(node: Node, grammar: str) -> Iterator[Event]:
    opening = node.child_by_field_name("open_tag")
    name = opening.child_by_field_name("name") if opening is not None else None
    # Intrinsic elements render adjacent static text together. Component children must retain
    # their shape: two text children and one text child are not interchangeable props.
    host = name is not None and name.type == "identifier" and _text(name)[:1].islower()
    parts: list[bytes] = []
    row = 0
    for child in node.children:
        if child.type == "jsx_text" or _jsx_space(child):
            text = _jsx_text(_text(child)) if child.type == "jsx_text" else b" "
            if text:
                if not host:
                    yield _event(child, "jsx_text", text)
                    continue
                if not parts:
                    row = child.start_point.row
                parts.append(text)
            continue
        if parts:
            yield row, ("jsx_text", b"".join(parts))
            parts.clear()
        yield from _events(child, grammar)


def _sorted_items(node: Node, items: list[Node], grammar: str) -> Event:
    # Keep alias pairs and nested paths intact. Sorting full keys preserves multiplicity.
    keys = sorted(tuple(token for _, token in _events(item, grammar)) for item in items)
    return _event(node, "import_list", repr(keys).encode())


def _python_import(node: Node, children: list[Node]) -> Iterator[Event]:
    names = node.children_by_field_name("name")
    if names and not any(child.type in _COMMENTS for child in children):
        first = names[0].start_byte
        for child in children:
            if child.start_byte >= first or child.type == "(":
                break
            yield from _events(child, "python")
        yield _sorted_items(names[0], names, "python")
        return
    for child in children:
        if child.type not in {"(", ")"}:
            yield from _events(child, "python")


def _ordinary_children(node: Node, children: list[Node], grammar: str) -> Iterator[Event]:
    code = (i for i in range(len(children) - 1, -1, -1) if children[i].type not in _COMMENTS)
    last = next(code, -1)
    trailing_comma = next(code, -1) if last >= 0 and children[last].type in _CLOSING else -1
    skip_to = 0
    for i, child in enumerate(children):
        if i < skip_to:
            continue
        kind = child.type
        if grammar == "rust" and kind in {"use_declaration", "attribute_item"}:
            run = _rust_use_run(children, i)
            if run is not None:
                skip_to, event = run
                yield event
                continue
        if grammar == "rust" and kind == "line_comment":
            skip_to, event = _rust_comment_run(children, i)
            yield event
            continue
        if grammar in _JS:
            if kind == ";" and node.type != "for_statement" and node.type != "empty_statement":
                continue
            if kind == "," and node.type in _JS_OBJECT_TYPES:
                continue
        elif grammar == "go" and kind == ";" and node.type in _GO_SEPARATORS:
            continue
        if kind == "," and i == trailing_comma:
            # Only a one-element tuple needs its trailing comma: `(x,)` is a tuple, `(x)` is not.
            tuple_like = node.type in {"tuple_expression", "tuple_type", "tuple_pattern", "tuple"}
            single = tuple_like and sum(c.is_named and c.type not in _COMMENTS for c in children) == 1
            if not single and (node.type != "array" or i > 0 and children[i - 1].is_named):
                continue
        if grammar == "python" and node.type in {"parenthesized_expression", "with_clause"} and kind in {"(", ")"}:
            continue
        yield from _events(child, grammar)


def _drop_leading_semicolon(children: list[Node]) -> None:
    statements = ((i, child) for i, child in enumerate(children) if child.type not in _COMMENTS | {"hash_bang_line"})
    first = next(statements, None)
    if first is None or first[1].type != "empty_statement":
        return
    following = next(statements, None)
    if following is not None and following[1].type == "expression_statement":
        expr = next((child for child in following[1].named_children if child.type not in _COMMENTS), None)
        if expr is not None and expr.type == "string":
            return  # The semicolon keeps this string out of the directive prologue.
    del children[first[0]]


def _events(node: Node, grammar: str) -> Iterator[Event]:
    kind = node.type
    children = node.children
    if kind in _COMMENTS:
        comment = _text(node)
        if not (grammar == "go" and comment.startswith((b"//go:", b"//line "))):
            comment = b" ".join(comment.split())
        yield _event(node, kind, comment)
        return
    if grammar == "python":
        if kind in {"string", "concatenated_string", "type"}:
            parsed = _python_ast(_text(node), expression=True)
            if parsed is not None:
                yield _event(node, "type" if kind == "type" else "string", ast.dump(parsed).encode())
                for descendant in node.named_children:
                    yield from _comments(descendant)
                return
        if kind in {"import_statement", "import_from_statement"}:
            yield from _python_import(node, children)
            return
        if kind in {"parenthesized_expression", "with_clause"}:
            yield from _ordinary_children(node, children, grammar)
            return
        if kind == "line_continuation":
            return
    elif grammar in _JS:
        if (joiner := _TYPE_JOINERS.get(kind)) is not None:
            first = next((i for i, child in enumerate(children) if child.type not in _COMMENTS), None)
            if first is not None and children[first].type == joiner:
                # A leading operator is a unary wrapper in the grammar, not another member.
                for i, child in enumerate(children):
                    if i != first:
                        yield from _events(child, grammar)
                return
        if kind == "string":
            yield _event(node, kind, _js_string(node))
            return
        if kind == "jsx_element":
            yield from _jsx_children(node, grammar)
            return
        if (
            kind == "parenthesized_expression"
            and len(children) == 3
            and children[1].type
            in {
                "jsx_element",
                "jsx_self_closing_element",
            }
        ):
            yield from _events(children[1], grammar)
            return
        if (
            kind == "formal_parameters"
            and len(children) in (3, 4)
            and node.parent is not None
            and node.parent.type == "arrow_function"
        ):
            param = children[1]
            if param.type == "required_parameter" and param.child_count == 1:
                param = param.children[0]
            if param.type == "identifier" and (len(children) == 3 or children[2].type == ","):
                yield from _events(param, grammar)
                return
    elif grammar == "go":
        if kind in {"int_literal", "float_literal", "imaginary_literal"}:
            number = _GO_NUMBER.sub(lambda match: match[0].lower(), _text(node).decode())
            yield _event(node, kind, number.encode())
            return
        if kind == "parenthesized_expression" and len(children) == 3:
            yield from _events(children[1], grammar)
            return

    if kind in {"named_imports", "use_list"} and not any(child.type in _COMMENTS for child in children):
        yield _sorted_items(node, node.named_children, grammar)
        return
    if grammar == "rust":
        if (args := _rust_macro_args(node)) is not None:
            # rustfmt formats macro arguments that parse as expressions; compare them as such.
            base = node.start_point.row
            yield _event(node, kind)
            for row, token in _events(args, grammar):
                yield row + base, token
            yield node.end_point.row, ("/" + kind, b"")
            return
        if kind == "integer_literal" and _text(node)[:2] in (b"0x", b"0X"):
            yield _event(node, kind, _text(node).lower())  # hex_literal_case
            return
        if kind in {"tuple_pattern", "tuple_struct_pattern"}:
            yield from _rust_tuple_pattern(node, children)
            return
        if kind == "block":
            # `{ return x }` ≡ `{ return x; }`: a diverging tail has type `!` either way.
            code = [i for i, child in enumerate(children) if child.type not in _COMMENTS]
            if len(code) >= 2:
                tail = children[code[-2]]
                if tail.type == "expression_statement" and tail.named_child_count == 1:
                    expr = tail.named_children[0]
                    if expr.type in _RUST_DIVERGING:
                        yield _event(node, kind)
                        yield from _ordinary_children(node, [expr if c == tail else c for c in children], grammar)
                        yield node.end_point.row, ("/" + kind, b"")
                        return
    if grammar == "rust" and kind == "match_arm":
        yield _event(node, kind)
        value = node.child_by_field_name("value")
        for child in children:
            if child.type == ",":
                continue
            # rustfmt blocks long arms: `_ => f(x),` ≡ `_ => { f(x) },` and `_ => return x,` ≡ `_ => { return x; },`.
            if child == value and (inner := _rust_block_value(child)) is not None:
                child = inner
            yield from _events(child, grammar)
        yield node.end_point.row, ("/" + kind, b"")
        return
    if grammar == "rust" and kind == "closure_expression" and node.child_by_field_name("return_type") is None:
        # rustfmt wraps a multi-line closure body in a block: `|| expr` and `|| { expr }` are one closure.
        body = node.child_by_field_name("body")
        tail = None if body is None else _rust_block_value(body)
        if tail is not None and tail.type not in _RUST_DIVERGING:
            yield _event(node, kind)
            for child in children:
                yield from _events(tail if child == body else child, grammar)
            yield node.end_point.row, ("/" + kind, b"")
            return
    if not children:
        yield _event(node, kind, _text(node))
        return

    # Python has an independent whole-file AST check; its comparison stream can ignore wrapper
    # nodes to recognize comments moved outside parentheses without losing their token order.
    if grammar != "python":
        yield _event(node, kind)
    if grammar in _JS and kind == "program":
        _drop_leading_semicolon(children)
    yield from _ordinary_children(node, children, grammar)
    if grammar != "python":
        yield node.end_point.row, ("/" + kind, b"")


def _rust_comment_run(children: list[Node], start: int) -> tuple[int, Event]:
    """One event for the line comments on consecutive lines from `start` sharing a marker, as words.

    `wrap_comments` rewraps a run of `//`, `///`, or `//!` lines; like the lexer (`reformat._Stream`),
    the comparison keeps only the marker and the words.
    """

    def marker(text: bytes) -> bytes:
        if text.startswith(b"///") and not text.startswith(b"////"):
            return b"///"
        return b"//!" if text.startswith(b"//!") else b"//"

    first = marker(_text(children[start]))
    words: list[bytes] = []
    i, row = start, children[start].start_point.row
    while i < len(children):
        child = children[i]
        text = _text(child)
        if child.type != "line_comment" or marker(text) != first or child.start_point.row != row:
            break
        words.extend(text[len(first) :].split())
        i, row = i + 1, row + 1
    return i, (children[start].start_point.row, ("line_comment", first + b"\x01" + b" ".join(words)))


def _rust_macro_args(node: Node) -> Node | None:
    """A macro call's `(…)`/`[…]` token tree re-parsed as call arguments/an array, when it parses.

    Rows of the returned node count from the token tree's first line.
    """
    parent = node.parent
    if node.type != "token_tree" or parent is None or parent.type != "macro_invocation" or not node.children:
        return None
    opener = node.children[0].type
    if opener not in ("(", "["):
        return None
    root = parse(b"fn _f(){_m" + _text(node) + b";}" if opener == "(" else b"fn _f(){" + _text(node) + b";}", "rust")
    body = root.named_children[0].child_by_field_name("body") if root is not None and root.named_child_count else None
    statements = [child for child in body.named_children if child.type not in _COMMENTS] if body is not None else []
    if len(statements) != 1 or statements[0].type != "expression_statement":
        return None
    expr = statements[0].named_children[0]
    if opener == "(":
        return expr.child_by_field_name("arguments") if expr.type == "call_expression" else None
    return expr if expr.type == "array_expression" else None


def _rust_use_run(children: list[Node], start: int) -> tuple[int, Event] | None:
    """One event for the sibling `use` items from `start`, as the sorted multiset of imported paths.

    rustfmt's `imports_granularity` merges, splits, and regroups `use` items, so a run compares by
    `(attributes, visibility, path)` per imported name. Returns the end index and the event, or None
    when `start` does not begin a run (an attribute on something else, or a comment inside a `use`).
    """
    entries: list[tuple[bytes, bytes, bytes]] = []
    i, n = start, len(children)
    while i < n:
        j = i
        while j < n and children[j].type == "attribute_item":
            j += 1
        if j == n or children[j].type != "use_declaration":
            break
        decl = children[j]
        text = _text(decl)
        if b"//" in text or b"/*" in text:
            break
        attrs = b"\n".join(_squash(_text(child)) for child in children[i:j])
        vis = next((_squash(_text(c)) for c in decl.named_children if c.type == "visibility_modifier"), b"")
        argument = decl.child_by_field_name("argument")
        if argument is None:
            break
        entries.extend((attrs, vis, path) for path in _use_paths(argument, b""))
        i = j + 1
    if i == start:
        return None
    return i, (children[start].start_point.row, ("use_run", repr(sorted(entries)).encode()))


def _squash(text: bytes) -> bytes:
    return b" ".join(text.replace(b"::", b" :: ").split()).replace(b" :: ", b"::")


def _use_paths(node: Node, prefix: bytes) -> Iterator[bytes]:
    """Flatten a `use` tree into full paths: `a::{b, c::{self, d}}` → `a::b`, `a::c`, `a::c::d`."""
    if node.type == "scoped_use_list":
        path, items = node.child_by_field_name("path"), node.child_by_field_name("list")
        inner = prefix + (_squash(_text(path)) if path is not None else b"") + b"::"
        if items is not None:
            yield from _use_paths(items, inner)
    elif node.type == "use_list":
        for item in node.named_children:
            yield from _use_paths(item, prefix)
    else:
        yield (prefix + _squash(_text(node))).removesuffix(b"::self")


def _rust_tuple_pattern(node: Node, children: list[Node]) -> Iterator[Event]:
    """Tuple pattern events with two or more trailing `_` read as `..` (`condense_wildcard_suffixes`)."""
    items = [i for i, child in enumerate(children) if child.is_named or child.type == "_"]
    run = 0
    while run < len(items) and children[items[len(items) - 1 - run]].type == "_":
        run += 1
    cut = items[len(items) - run] if run else len(children)
    if run < 2 or any(child.type in _COMMENTS for child in children[cut:]):
        yield _event(node, node.type)
        yield from _ordinary_children(node, children, "rust")
        yield node.end_point.row, ("/" + node.type, b"")
        return
    yield _event(node, node.type)
    yield from _ordinary_children(node, children[:cut], "rust")
    row = children[cut].start_point.row
    yield row, ("remaining_field_pattern", b"")
    yield row, ("..", b"..")
    yield row, ("/remaining_field_pattern", b"")
    yield node.end_point.row, (")", b")")
    yield node.end_point.row, ("/" + node.type, b"")


def _rust_block_value(block: Node) -> Node | None:
    """Return the value a rustfmt-added block wraps: `{ expr }`, or `{ return x; }` (as `return x`)."""
    if block.type != "block" or block.child_count != 3:
        return None
    tail = block.children[1]
    if tail.type == "expression_statement" and tail.named_child_count == 1:
        # Without `;` it is a block-like tail (`{ if a { b } else { c } }`), the block's value.
        expr = tail.named_children[0]
        return expr if expr.type in _RUST_DIVERGING or tail.child_count == 1 else None
    if tail.type in _COMMENTS or tail.type.endswith(("_statement", "_declaration", "_item")):
        return None
    return tail


def _comments(node: Node) -> Iterator[Event]:
    if node.type in _COMMENTS:
        yield from _events(node, "python")
        return
    for child in node.named_children:
        yield from _comments(child)


def format_tree(root: Node, text: str, grammar: str) -> FormatTree | None:
    """Build canonical line events from a complete source tree."""
    python = _python_structure(text) if grammar == "python" else None
    if grammar == "python" and python is None:
        return None
    rows: list[list[Token]] = [[] for _ in range(text.count("\n") + 1)]
    tokens: list[Token] = []
    try:
        for row, token in _events(root, grammar):
            rows[row].append(token)
            tokens.append(token)
    except RecursionError:
        return None
    return FormatTree([tuple(row) for row in rows], tuple(tokens), python)
