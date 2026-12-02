"""Deterministic structural merges over immutable stage contents."""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise

from markdown_it.rules_block.table import escapedSplit
from markdown_it.token import Token
from tree_sitter import Node

from .errors import GitError
from .format_markdown import _MARKDOWN, markdown_document
from .format_paths import path_suffix, shebang_suffix
from .format_tree import SUPPORTED, format_tree
from .rebase_types import Conflict, Resolution, Stop
from .rebase_workspace_git import PathAttrs, read_attrs
from .reformat import _DOCUMENTS, _SYNTAX_BY_SUFFIX, _named_syntax, _Syntax, reformat_only
from .syntax_tree import parse


class _Unproved(ValueError):
    """The three inputs do not establish a unique supported result."""


def _value[T](base: T, current: T, incoming: T) -> T:
    if current == incoming or incoming == base:
        return current
    if current == base:
        return incoming
    raise _Unproved


def _changes[T: Hashable](base: Sequence[T], side: Sequence[T]) -> list[tuple[int, int, tuple[T, ...]]]:
    return [
        (a, b, tuple(side[c:d]))
        for tag, a, b, c, d in SequenceMatcher(None, base, side, autojunk=False).get_opcodes()
        if tag != "equal"
    ]


def _diff3[T: Hashable](
    base: tuple[T, ...],
    current: tuple[T, ...],
    incoming: tuple[T, ...],
    union: Callable[[tuple[T, ...], tuple[T, ...]], tuple[T, ...]] | None = None,
    *,
    protect_edges: bool = False,
) -> tuple[T, ...]:
    if current == incoming or incoming == base or current == base:
        return _value(base, current, incoming)
    edits = [_changes(base, current), _changes(base, incoming)]
    merged: list[tuple[int, int, tuple[T, ...]]] = []
    i = j = 0
    left, right = edits
    while i < len(left) and j < len(right):
        a, b, x = left[i]
        c, d, y = right[j]
        if (a, b) == (c, d):
            if x == y:
                merged.append(left[i])
            elif a == b and union is not None:
                merged.append((a, b, union(x, y)))
            else:
                raise _Unproved
            i += 1
            j += 1
        elif b <= c and not (protect_edges and b == c and (a == b or c == d)):
            merged.append(left[i])
            i += 1
        elif d <= a and not (protect_edges and d == a and (a == b or c == d)):
            merged.append(right[j])
            j += 1
        else:
            raise _Unproved
    merged.extend(left[i:])
    merged.extend(right[j:])
    result: list[T] = []
    offset = 0
    for a, b, replacement in merged:
        result.extend(base[offset:a])
        result.extend(replacement)
        offset = b
    result.extend(base[offset:])
    return tuple(result)


def _additions[T: Hashable](current: tuple[T, ...], incoming: tuple[T, ...]) -> tuple[T, ...]:
    """Upstream first for independent additions, without reversing either side's anchors."""
    common = set(current) & set(incoming)
    if not common:
        return current + incoming
    anchors = tuple(key for key in current if key in common)
    if anchors != tuple(key for key in incoming if key in common):
        raise _Unproved
    slots = [{key: i for i, key in enumerate(items)} for items in (current, incoming)]
    i = j = 0
    out: list[T] = []
    for anchor in anchors:
        a, b = slots[0][anchor], slots[1][anchor]
        out.extend(current[i:a])
        out.extend(incoming[j:b])
        out.append(anchor)
        i, j = a + 1, b + 1
    out.extend(current[i:])
    out.extend(incoming[j:])
    return tuple(out)


def _unique[T: Hashable](items: Sequence[T]) -> None:
    if len(set(items)) != len(items):
        raise _Unproved


def _order[T: Hashable](
    base: tuple[T, ...],
    current: tuple[T, ...],
    incoming: tuple[T, ...],
    keep: set[T],
    union: Callable[[tuple[T, ...], tuple[T, ...]], tuple[T, ...]] | None = _additions,
) -> tuple[T, ...]:
    # Position is independent from payload. Don't mistake a move for a deletion plus unrelated insertion.
    # A pure one-sided reorder is fine only if the other side hasn't touched the order or membership.
    b, c, n = (tuple(key for key in side if key in keep) for side in (base, current, incoming))
    if current != incoming and len(b) != len(base):
        for side in (current, incoming):
            for a, end, _ in _changes(base, side):
                if a == end and ((a and base[a - 1] not in keep) or (a < len(base) and base[a] not in keep)):
                    raise _Unproved
    if c != n and b not in (c, n):
        old = set(b)
        for side in (c, n):
            existing = set(side) & old
            if tuple(key for key in side if key in old) != tuple(key for key in b if key in existing):
                raise _Unproved
    result = _diff3(b, c, n, union)
    if set(result) != keep or len(result) != len(keep):
        raise _Unproved
    return result


_MARKER = re.compile(r"(?m)^(?:<{7,}|\|{7,}|>{7,})(?:[ \t].*)?\r?$")


def _decode(data: bytes, *, literal_markers: bool = False) -> str:
    text = data.decode()
    if "\0" in text or (not literal_markers and _MARKER.search(text)):
        raise _Unproved
    return text


def _markers(text: str) -> tuple[str, ...]:
    return tuple(line.removesuffix("\r") for line in _MARKER.findall(text))


def _markdown_inputs(
    base: bytes, current: bytes, incoming: bytes
) -> tuple[tuple[_Text, _Text, _Text], tuple[str, ...]]:
    b, c, n = (_decode(data, literal_markers=True) for data in (base, current, incoming))
    markers = _markers(b)
    if not markers == _markers(c) == _markers(n):
        raise _Unproved
    return (_Text.parse(b), _Text.parse(c), _Text.parse(n)), markers


@dataclass(frozen=True, slots=True)
class _Text:
    lines: tuple[str, ...]
    newline: str
    final: bool

    @classmethod
    def parse(cls, text: str) -> _Text:
        if "\r" in text:
            lf = text.replace("\r\n", "\n")
            if "\r" in lf or text.count("\r\n") != lf.count("\n"):
                raise _Unproved
            newline = "\r\n"
        else:
            lf, newline = text, "\n" if "\n" in text else ""
        return cls(tuple(lf.removesuffix("\n").split("\n")) if lf else (), newline, lf.endswith("\n"))

    def render(self) -> str:
        newline = self.newline or "\n"
        return newline.join(self.lines) + (newline if self.final else "")


def _layout(base: _Text, current: _Text, incoming: _Text, lines: tuple[str, ...]) -> str:
    # An input without a break has no vote on the separator convention.
    fallback = base.newline or current.newline or incoming.newline
    newline = _value(*(side.newline or fallback for side in (base, current, incoming)))
    if not base.newline and current.newline and incoming.newline and current.newline != incoming.newline:
        raise _Unproved
    return _Text(lines, newline, _value(base.final, current.final, incoming.final)).render()


def _closed_fence(lines: tuple[str, ...], token: Token) -> bool:
    assert token.map is not None
    a, b = token.map
    prefix = r"(?:[ \t]*>[ \t]?)*[ \t]*" if token.level else r" {0,3}"
    return b > a + 1 and bool(
        re.fullmatch(prefix + token.markup[0] + "{" + str(len(token.markup)) + r",}[ \t]*", lines[b - 1])
    )


def _md(lines: tuple[str, ...]) -> list[Token]:
    try:
        tokens = _MARKDOWN.parse("\n".join(lines))
    except RecursionError as exc:
        raise _Unproved from exc
    if any(token.type == "fence" and token.map is not None and not _closed_fence(lines, token) for token in tokens):
        raise _Unproved
    return tokens


def _md_blocks(lines: tuple[str, ...]) -> list[Token]:
    # Block maps prove headings, table boundaries and list structure without parsing the
    # inline contents of every historical note or every unrelated table cell.
    tokens: list[Token] = []
    try:
        _MARKDOWN.block.parse("\n".join(lines), _MARKDOWN, {}, tokens)
    except RecursionError as exc:
        raise _Unproved from exc
    return tokens


@dataclass(frozen=True, slots=True)
class _Block:
    kind: str
    lines: tuple[str, ...]


type _SectionKey = tuple[int, str]


@dataclass(slots=True)
class _Section:
    header: tuple[str, ...] = ()
    blocks: list[_Block] = field(default_factory=list)
    children: list[tuple[_SectionKey, _Section]] = field(default_factory=list)

    def lines(self) -> tuple[str, ...]:
        return (
            *self.header,
            *(line for block in self.blocks for line in block.lines),
            *(line for _, child in self.children for line in child.lines()),
        )


_RELEASE = re.compile(r"(?:\[([^\]]+)\]|(unreleased|v?\d[\w.+-]*))(?:\s+.*)?$", re.IGNORECASE)
_ATX_H2 = re.compile(r" {0,3}##[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")


def _release_key(title: str) -> str:
    match = _RELEASE.fullmatch(title)
    if match:
        return re.sub(r"^v(?=\d)", "", (match[1] or match[2]).casefold())
    return title.casefold()


type _Changelog = tuple[_Section, tuple[tuple[str, ...], ...]]


def _changelog(lines: tuple[str, ...], *, boundary: int | None = None) -> _Changelog:
    tokens = _md_blocks(lines)
    doc = active = _Section()
    parents = [(0, doc)]
    start = unreleased = 0
    anchored = boundary is None
    fences = []
    for i, token in enumerate(tokens):
        if token.map is None:
            continue
        a, b = token.map
        if token.type == "fence" and not _closed_fence(lines, token):
            fences.append(lines[a:b])
        item = token.type == "list_item_open" and token.level == 1
        top = token.level == 0 and token.type != "bullet_list_open"
        if not (item or top) or a < start:
            continue
        while b > a and not lines[b - 1].strip():
            b -= 1
        if a == b:
            continue
        if start < a:
            gap = lines[start:a]
            active.blocks.append(_Block("opaque" if any(line.strip() for line in gap) else "blank", gap))
        if token.type == "heading_open":
            level = int(token.tag[1:])
            title = tokens[i + 1].content.strip()
            key = _release_key(title) if level == 2 else title.casefold()
            if level == 2:
                unreleased += key == "unreleased"
                anchored |= a == boundary
            while parents[-1][0] >= level:
                parents.pop()
            active = _Section(lines[a:b])
            parents[-1][1].children.append(((level, key), active))
            parents.append((level, active))
        else:
            active.blocks.append(_Block("entry" if item else token.type, lines[a:b]))
        start = b
    if unreleased != 1 or not anchored:
        raise _Unproved
    if start < len(lines):
        gap = lines[start:]
        active.blocks.append(_Block("opaque" if any(line.strip() for line in gap) else "blank", gap))
    return doc, tuple(fences)


def _changelog_partitions(
    base: _Text, current: _Text, incoming: _Text
) -> tuple[tuple[_Changelog, _Changelog, _Changelog], tuple[str, ...]]:
    sides = (base.lines, current.lines, incoming.lines)
    common = 0
    for b, c, n in zip(*(reversed(side) for side in sides), strict=False):
        if not b == c == n:
            break
        common += 1
    if common:
        suffix = base.lines[-common:]
        # A recognized, unchanged release heading makes the following shared history opaque.
        # If history could contain another Unreleased heading, parse it to rule out ambiguity.
        last_unreleased = next((i for i in range(common - 1, -1, -1) if "unreleased" in suffix[i].casefold()), -1)
        for i in range(last_unreleased + 1, common):
            if (match := _ATX_H2.fullmatch(suffix[i])) and _RELEASE.fullmatch(match[1]):
                ends = [len(side) - common + i + 1 for side in sides]
                b, c, n = (side[:end] for side, end in zip(sides, ends, strict=True))
                try:
                    return (
                        _changelog(b, boundary=len(b) - 1),
                        _changelog(c, boundary=len(c) - 1),
                        _changelog(n, boundary=len(n) - 1),
                    ), suffix[i + 1 :]
                except _Unproved:
                    # A textual heading can be fenced, nested, or otherwise not a real boundary.
                    break
    return (_changelog(sides[0]), _changelog(sides[1]), _changelog(sides[2])), ()


def _entry_id(block: _Block) -> tuple[str, ...]:
    # Wrapping is meaningful. Do not collapse prose, links or code based on loose normalization.
    return (re.sub(r"^ {0,3}[-*+][ \t]+", "", block.lines[0]), *block.lines[1:])


def _entry_additions(current: tuple[_Block, ...], incoming: tuple[_Block, ...]) -> tuple[_Block, ...]:
    def edges(blocks: tuple[_Block, ...]) -> tuple[tuple[_Block, ...], tuple[_Block, ...], tuple[_Block, ...]]:
        a = int(blocks[0].kind == "blank")
        b = len(blocks) - int(blocks[-1].kind == "blank")
        if a >= b or any(block.kind != "entry" for block in blocks[a:b]):
            raise _Unproved
        return blocks[:a], blocks[a:b], blocks[b:]

    before, left, after = edges(current)
    other_before, right, other_after = edges(incoming)
    if before != other_before or after != other_after:
        raise _Unproved
    _unique([_entry_id(block) for block in left])
    _unique([_entry_id(block) for block in right])
    merged = _additions(left, right)
    _unique([_entry_id(block) for block in merged])
    return (*before, *merged, *after)


def _entry_groups(blocks: Sequence[_Block]) -> dict[tuple[str, ...], list[_Block]]:
    entries: dict[tuple[str, ...], list[_Block]] = {}
    for block in blocks:
        if block.kind == "entry":
            entries.setdefault(_entry_id(block), []).append(block)
    return entries


def _section(base: _Section | None, current: _Section | None, incoming: _Section | None) -> _Section | None:
    if current == incoming or current == base or incoming == base:
        return _value(base, current, incoming)
    if current is None or incoming is None:
        raise _Unproved
    base = base or _Section()
    header = _value(base.header, current.header, incoming.header)
    old_entries, left_entries, right_entries = (
        tuple(_entry_id(block) for block in section.blocks if block.kind == "entry")
        for section in (base, current, incoming)
    )
    old_ids = set(old_entries)
    for side in (left_entries, right_entries):
        known = old_ids & set(side)
        if tuple(entry for entry in side if entry in known) != tuple(entry for entry in old_entries if entry in known):
            raise _Unproved
    blocks = _diff3(
        tuple(base.blocks), tuple(current.blocks), tuple(incoming.blocks), _entry_additions, protect_edges=True
    )
    entries = [_entry_groups(items) for items in (base.blocks, current.blocks, incoming.blocks, blocks)]
    for entry_key in {key for groups in entries for key in groups}:
        seen = [group.get(entry_key, []) for group in entries]
        if any(len(group) > 1 for group in seen) and not seen[0] == seen[1] == seen[2] == seen[3]:
            raise _Unproved

    # An unchanged repeated heading is opaque, not a license to match revised duplicates by ordinal.
    groups: list[dict[tuple[_SectionKey, int], _Section]] = []
    for section in (base, current, incoming):
        indexes: Counter[_SectionKey] = Counter()
        found: dict[tuple[_SectionKey, int], _Section] = {}
        for title, child in section.children:
            found[title, indexes[title]] = child
            indexes[title] += 1
        groups.append(found)
    b, c, n = groups
    keys = b.keys() | c.keys() | n.keys()
    repeated = {title for title, occurrence in keys if occurrence}
    values = {}
    for key in keys:
        old, left, right = (side.get(key) for side in groups)
        if key[0] in repeated and not old == left == right:
            raise _Unproved
        if (merged_child := _section(old, left, right)) is not None:
            values[key] = merged_child
    order = _order(tuple(b), tuple(c), tuple(n), set(values))
    return _Section(header, list(blocks), [(title, values[title, occurrence]) for title, occurrence in order])


def _locations(doc: _Section) -> dict[tuple[str, ...], set[tuple[tuple[_SectionKey, int], ...]]]:
    locations: dict[tuple[str, ...], set[tuple[tuple[_SectionKey, int], ...]]] = {}

    def collect(section: _Section, scope: tuple[tuple[_SectionKey, int], ...]) -> None:
        for block in section.blocks:
            if block.kind == "entry":
                locations.setdefault(_entry_id(block), set()).add(scope)
        seen: Counter[_SectionKey] = Counter()
        for key, child in section.children:
            collect(child, (*scope, (key, seen[key])))
            seen[key] += 1

    collect(doc, ())
    return locations


def _changelog_name(path: bytes) -> bool:
    return path.rsplit(b"/", 1)[-1].lower() == b"changelog.md"


def merge_changelog(path: bytes, base: bytes, current: bytes, incoming: bytes) -> bytes | None:
    """Merge anchored changelog sections, leaving common release history opaque."""
    if not _changelog_name(path):
        return None
    try:
        (b, c, n), markers = _markdown_inputs(base, current, incoming)
        ((old, bf), (left, cf), (right, nf)), suffix = _changelog_partitions(b, c, n)
        if not bf == cf == nf:
            raise _Unproved
        loc_b, loc_c, loc_n = map(_locations, (old, left, right))
        for entry, scopes in loc_b.items():
            lc, ln = loc_c.get(entry, set()), loc_n.get(entry, set())
            # A shared removal must agree on its disposition, including possible release moves.
            if scopes - (lc | ln) and lc - scopes != ln - scopes:
                raise _Unproved
        merged = _section(old, left, right)
        assert merged is not None
        lines = merged.lines()
        if _changelog(lines) != (merged, bf):
            raise _Unproved
        result = _layout(b, c, n, lines + suffix)
        if _markers(result) != markers:
            raise _Unproved
    except UnicodeError, _Unproved:
        return None
    return result.encode()


type _HeadingScope = tuple[tuple[int, tuple[str, ...]], ...]


@dataclass(frozen=True, slots=True)
class _TableKey:
    scope: _HeadingScope
    header: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Table:
    key: _TableKey
    rows: tuple[str, ...]


def _cells(row: str) -> list[str]:
    cells = escapedSplit(row.strip())
    return cells[int(not cells[0]) : len(cells) - int(not cells[-1])]


def _row_key(cell: str) -> str:
    # Brackets, angle brackets, escapes and nested backticks in a longer code span are
    # legal first-cell text. Use the inline label, not a whitelist of ASCII punctuation.
    try:
        children = _MARKDOWN.parseInline(cell.strip())[0].children or ()
    except RecursionError as exc:
        raise _Unproved from exc
    key = "".join(
        token.content for token in children if token.type in ("text", "code_inline", "html_inline", "image")
    ).strip()
    if not key:
        raise _Unproved
    return key


def _table_rows(table: _Table) -> dict[str, str]:
    header, rule = table.key.header
    width = len(_cells(header))
    if width < 2 or len(_cells(rule)) != width or header.startswith("\t"):
        raise _Unproved
    rows: dict[str, str] = {}
    for row in table.rows:
        cells = _cells(row)
        if len(cells) != width or (key := _row_key(cells[0])) in rows:
            raise _Unproved
        rows[key] = row
    return rows


def _table_partitions(
    lines: tuple[str, ...],
) -> tuple[tuple[str | _Table, ...], dict[_TableKey, list[_Table]], Counter[_HeadingScope]]:
    parts: list[str | _Table] = []
    tables: dict[_TableKey, list[_Table]] = {}
    counts: Counter[_HeadingScope] = Counter({(): 1})
    headings: _HeadingScope = ()
    start = 0
    for token in _md_blocks(lines):
        if token.level != 0 or token.map is None:
            continue
        a, b = token.map
        if token.type == "heading_open":
            level = int(token.tag[1:])
            while headings and headings[-1][0] >= level:
                headings = headings[:-1]
            headings = (*headings, (level, lines[a:b]))
            counts[headings] += 1
        elif token.type == "table_open":
            key = _TableKey(headings, lines[a : a + 2])
            table = _Table(key, lines[a + 2 : b])
            tables.setdefault(key, []).append(table)
            parts.extend(lines[start:a])
            parts.append(table)
            start = b
    parts.extend(lines[start:])
    return tuple(parts), tables, counts


def _merge_table(old: _Table, left: _Table, right: _Table) -> _Table:
    if left == right or old in (left, right):
        return _value(old, left, right)
    br, cr, nr = map(_table_rows, (old, left, right))
    values = {}
    for key in br.keys() | cr.keys() | nr.keys():
        if (row := _value(br.get(key), cr.get(key), nr.get(key))) is not None:
            values[key] = row
    order = _order(tuple(br), tuple(cr), tuple(nr), set(values))
    # If both delete an old row, different replacements at that gap could be competing key edits.
    bkeys = tuple(br)
    if shared_removals := br.keys() - (cr.keys() | nr.keys()):
        dispositions = [
            {key: replacement for a, b, replacement in _changes(bkeys, tuple(side)) for key in bkeys[a:b]}
            for side in (cr, nr)
        ]
        for key in shared_removals:
            if dispositions[0][key] != dispositions[1][key]:
                raise _Unproved
    return _Table(old.key, tuple(values[key] for key in order))


def _merge_tables(base: _Text, current: _Text, incoming: _Text) -> str:
    partitions = [_table_partitions(side.lines) for side in (base, current, incoming)]
    groups = [tables for _, tables, _ in partitions]
    if not any(groups):
        raise _Unproved
    combined: dict[_TableKey, _Table] = {}
    for key in {key for tables in groups for key in tables}:
        old, left, right = (tables.get(key, []) for tables in groups)
        if len(old) == len(left) == len(right) == 1 and all(counts[key.scope] == 1 for _, _, counts in partitions):
            combined[key] = _merge_table(old[0], left[0], right[0])
        else:
            # Unpaired/multiply named tables remain opaque. Do not use an ordinal to blend
            # concurrent edits, even if a plain line diff could treat them as independent.
            _value(old, left, right)

    def mask(parts: tuple[str | _Table, ...]) -> tuple[str | _Table | _TableKey, ...]:
        return tuple(part.key if isinstance(part, _Table) and part.key in combined else part for part in parts)

    p, q, r = (mask(parts) for parts, _, _ in partitions)
    result = tuple(combined[part] if isinstance(part, _TableKey) else part for part in _diff3(p, q, r))

    def render() -> Iterator[str]:
        for part in result:
            if isinstance(part, _Table):
                yield from part.key.header
                yield from part.rows
            else:
                yield part

    lines = tuple(render())
    if _table_partitions(lines)[0] != result:
        raise _Unproved
    return _layout(base, current, incoming, lines)


def _anchored[T: Hashable](
    base: tuple[T, ...],
    current: tuple[T, ...],
    incoming: tuple[T, ...],
    union: Callable[[tuple[T, ...], tuple[T, ...]], tuple[T, ...]] | None,
) -> tuple[T, ...]:
    for side in (base, current, incoming):
        _unique(side)
    old = set(base)
    for side in (current, incoming):
        known = old & set(side)
        if tuple(key for key in side if key in known) != tuple(key for key in base if key in known):
            raise _Unproved
    # Do not slide an insertion past a concurrent deletion of either of its anchors.
    return _diff3(base, current, incoming, union, protect_edges=True)


_README_ITEM = re.compile(r"(?:[\w][\w .+&'()/-]*|\[[^][\n]+\]\([^()\n]+\))")


def _provider_lines(lines: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    paragraphs = {
        token.map[0]
        for token in _md(lines)
        if token.level == 0
        and token.type == "paragraph_open"
        and token.map is not None
        and token.map[1] == token.map[0] + 1
    }
    outside = []
    lists = []
    for i, line in enumerate(lines):
        items = tuple(line.split(" · "))
        if i in paragraphs and len(items) >= 3 and all(_README_ITEM.fullmatch(item) for item in items):
            lists.append(items)
            outside.append("")
        else:
            outside.append(line)
    return tuple(outside), tuple(lists)


def _merge_readme(base: _Text, current: _Text, incoming: _Text) -> str:
    (bo, b), (co, c), (no, n) = (_provider_lines(side.lines) for side in (base, current, incoming))
    if not b or not bo == co == no:
        raise _Unproved
    # Dot lists have presentation order, not Set semantics. Competing positions need an explicit
    # order; here we only accept different anchors (or the same exact change).
    lists = [_anchored(*sides, None) for sides in zip(b, c, n, strict=True)] if len(b) == len(c) == len(n) else []
    if not lists or not any(old != left and old != right for old, left, right in zip(b, c, n, strict=True)):
        raise _Unproved
    out = list(base.lines)
    for start, merged in zip(
        (i for i, (x, y) in enumerate(zip(bo, base.lines, strict=True)) if x != y), lists, strict=True
    ):
        _unique(merged)
        out[start] = " · ".join(merged)
    if _provider_lines(tuple(out)) != (bo, tuple(lists)):
        raise _Unproved
    return _layout(base, current, incoming, tuple(out))


_JS = frozenset({"javascript", "typescript", "tsx"})
_IDENTIFIERS = frozenset(
    {"identifier", "type_identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern"}
)
_SET_PATH = b"packages/catalog/scripts/generate-models.ts"
_SET_NAME = b"CREDENTIAL_SCOPED_PROVIDERS"
_TRIVIA = re.compile(rb"(?:[ \t]*\n)*[ \t]*")
_SEPARATOR = re.compile(rb"[ \t\n]*,[ \t\n]*")


def _nodes(root: Node) -> Iterator[Node]:
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.named_children))


def _raw(data: bytes, node: Node) -> bytes:
    return data[node.start_byte : node.end_byte]


@dataclass(frozen=True, slots=True)
class _Delimited:
    head: bytes
    atoms: tuple[bytes, ...]
    sep: bytes | None
    tail: bytes

    def render(self) -> bytes:
        return self.head + (self.sep or b"").join(self.atoms) + self.tail


def _delimited(data: bytes, items: list[Node], start: int, end: int) -> _Delimited:
    if not items:
        raise _Unproved
    separators = {data[a.end_byte : b.start_byte] for a, b in pairwise(items)}
    if len(separators) > 1 or any(not _SEPARATOR.fullmatch(gap) for gap in separators):
        raise _Unproved
    return _Delimited(
        data[start : items[0].start_byte],
        tuple(_raw(data, item) for item in items),
        next(iter(separators), None),
        data[items[-1].end_byte : end],
    )


def _merge_delimited(base: _Delimited, current: _Delimited, incoming: _Delimited) -> bytes:
    atoms = _anchored(base.atoms, current.atoms, incoming.atoms, _additions)
    _unique(atoms)
    separators = {side.sep for side in (base, current, incoming) if side.sep is not None}
    if len(separators) > 1 or (len(atoms) > 1 and not separators):
        raise _Unproved
    return _Delimited(
        _value(base.head, current.head, incoming.head),
        atoms,
        next(iter(separators), None),
        _value(base.tail, current.tail, incoming.tail),
    ).render()


@dataclass(frozen=True, slots=True)
class _Import:
    gap: bytes
    raw: bytes
    module: bytes
    runtime: bool
    # local -> (exported name, type-only); conservative across TS's separate namespaces.
    bindings: dict[bytes, tuple[bytes, bool]]
    named: _Delimited | None


def _field(node: Node, name: str) -> Node:
    child = node.child_by_field_name(name)
    if child is None:
        raise _Unproved
    return child


def _import(data: bytes, node: Node, gap: bytes) -> _Import:
    literal = _raw(data, _field(node, "source"))
    if not re.fullmatch(rb"""(?:"[^"\\\n]+"|'[^'\\\n]+')""", literal):
        raise _Unproved
    module = literal[1:-1]
    children = node.named_children
    stmt_type = any(child.type == "type" for child in node.children)
    bindings: dict[bytes, tuple[bytes, bool]] = {}
    named = None

    def bind(local: bytes, name: bytes, type_only: bool) -> None:
        if local in bindings or not re.fullmatch(rb"[$\w]+", local):
            raise _Unproved
        bindings[local] = (name, stmt_type or type_only)

    if len(children) == 1:
        if children[0].type != "string" or stmt_type:
            raise _Unproved
    else:
        if len(children) != 2 or children[0].type != "import_clause" or children[1].type != "string":
            raise _Unproved
        for clause in children[0].named_children:
            if clause.type == "identifier":
                bind(_raw(data, clause), b"default", False)
            elif clause.type == "namespace_import" and len(clause.named_children) == 1:
                bind(_raw(data, clause.named_children[0]), b"*", False)
            elif clause.type == "named_imports":
                specs = clause.named_children
                for spec in specs:
                    if spec.type != "import_specifier":
                        raise _Unproved
                    name = _field(spec, "name")
                    alias = spec.child_by_field_name("alias")
                    if name.type != "identifier":
                        raise _Unproved
                    local = _raw(data, alias if alias is not None else name)
                    bind(local, _raw(data, name), any(child.type == "type" for child in spec.children))
                if specs:
                    named = _delimited(data, specs, node.start_byte, node.end_byte)
            else:
                raise _Unproved
    # `import {type T} from "x"` can still emit a runtime request under verbatimModuleSyntax.
    return _Import(gap, _raw(data, node), module, not stmt_type, bindings, named)


_DECLARATIONS = frozenset(
    {
        "function_declaration",
        "generator_function_declaration",
        "class_declaration",
        "abstract_class_declaration",
        "type_alias_declaration",
        "interface_declaration",
        "enum_declaration",
        "internal_module",
        "namespace_declaration",
    }
)


def _top_bindings(data: bytes, root: Node) -> set[bytes]:
    names = set()
    for stmt in root.named_children:
        if stmt.type == "export_statement":
            declaration = stmt.child_by_field_name("declaration")
            if declaration is None:
                continue
            stmt = declaration
        if stmt.type in _DECLARATIONS:
            if (name := stmt.child_by_field_name("name")) is not None:
                names.add(_raw(data, name))
        elif stmt.type in ("lexical_declaration", "variable_declaration"):
            for decl in stmt.named_children:
                if decl.type == "variable_declarator":
                    names.update(_raw(data, node) for node in _nodes(_field(decl, "name")) if node.type in _IDENTIFIERS)
    return names


def _import_gap(data: bytes, start: int, end: int, comments: dict[int, Node]) -> bytes:
    gap = data[start:end]
    if _TRIVIA.fullmatch(gap):
        return gap
    offset = start
    while offset < end:
        position = offset
        while position < end and data[position] in b" \t\n":
            position += 1
        if position == end:
            return gap
        comment = comments.get(position)
        if comment is None or comment.end_byte > end or b"\n" not in data[offset:position]:
            raise _Unproved
        offset = comment.end_byte
    return gap


def _imports(data: bytes, root: Node) -> tuple[dict[bytes, _Import], tuple[int, int], set[bytes]]:
    items = [node for node in root.named_children if node.type == "import_statement"]
    if items:
        first, last = items[0], items[-1]
        start, end = first.start_byte, last.end_byte
        line_end = data.find(b"\n", end)
        if first.start_point.column != 0 or data[end : len(data) if line_end == -1 else line_end].strip():
            raise _Unproved
        previous = start
        comments = {node.start_byte: node for node in root.named_children if node.type == "comment"}
        imports = {}
        all_bindings: set[bytes] = set()
        for node in items:
            gap = _import_gap(data, previous, node.start_byte, comments)
            if previous != start and b"\n" not in gap:
                raise _Unproved
            item = _import(data, node, gap)
            if item.module in imports or item.bindings.keys() & all_bindings:
                raise _Unproved
            imports[item.module] = item
            all_bindings.update(item.bindings)
            previous = node.end_byte
        if all_bindings & _top_bindings(data, root):
            raise _Unproved
    else:
        leading = {"hash_bang_line", "comment"}
        body = next((node for node in root.named_children if node.type not in leading), None)
        start = end = body.start_byte if body is not None else len(data)
        imports = {}

    identifiers = {
        _raw(data, node)
        for child in root.named_children
        if child.type != "import_statement"
        for node in _nodes(child)
        if node.type in _IDENTIFIERS
    }
    return imports, (start, end), identifiers


def _literal_set(data: bytes, root: Node) -> tuple[_Delimited, tuple[int, int]]:
    found = []
    for stmt in root.named_children:
        if stmt.type != "lexical_declaration":
            continue
        for node in stmt.named_children:
            if node.type != "variable_declarator" or _raw(data, _field(node, "name")) != _SET_NAME:
                continue
            value = _field(node, "value")
            if (
                not stmt.children
                or stmt.children[0].type != "const"
                or value.type != "new_expression"
                or _raw(data, _field(value, "constructor")) != b"Set"
            ):
                raise _Unproved
            args = _field(value, "arguments").named_children
            if len(args) != 1 or args[0].type != "array":
                raise _Unproved
            array = args[0]
            items = array.named_children
            if any(
                item.type != "string" or not re.fullmatch(rb"""(["'])[a-z0-9][a-z0-9_-]*\1""", _raw(data, item))
                for item in items
            ):
                raise _Unproved
            _unique([_raw(data, item)[1:-1] for item in items])
            delim = _delimited(data, items, array.start_byte, array.end_byte)
            if not re.fullmatch(rb"\[[ \t\n]*", delim.head) or not re.fullmatch(rb"[ \t\n]*,?[ \t\n]*\]", delim.tail):
                raise _Unproved
            found.append((delim, (array.start_byte, array.end_byte)))
    if len(found) != 1:
        raise _Unproved
    return found[0]


def _merge_imports(
    sides: tuple[dict[bytes, _Import], dict[bytes, _Import], dict[bytes, _Import]],
    identifiers: tuple[set[bytes], set[bytes]],
    grammar: str,
) -> tuple[tuple[bytes, ...], dict[bytes, _Import]]:
    base, current, incoming = sides
    for side, other_ids, other in ((current, identifiers[1], incoming), (incoming, identifiers[0], current)):
        for module, declaration in side.items():
            old, remote = base.get(module), other.get(module)
            for local, binding in declaration.bindings.items():
                if old is not None and old.bindings.get(local) == binding:
                    continue
                if local in other_ids and (remote is None or remote.bindings.get(local) != binding):
                    raise _Unproved
        if {module for module in side if module in base} != base.keys():
            raise _Unproved  # Import removal or moving a request across the import list is not additive.
        if tuple(module for module in side if module in base) != tuple(base):
            raise _Unproved

    modules = current.keys() | incoming.keys()
    merged: dict[bytes, _Import] = {}
    bindings: set[bytes] = set()
    for module in modules:
        old, left, right = (side.get(module) for side in sides)
        if old is None:
            # Adding an explicit side-effect import is not a proven binding-only change.
            if any(item is not None and not item.bindings for item in (left, right)):
                raise _Unproved
        else:
            for item in (left, right):
                assert item is not None
                if item.runtime != old.runtime or any(item.bindings.get(k) != v for k, v in old.bindings.items()):
                    raise _Unproved
                if item.raw != old.raw:
                    before, after = old.named, item.named
                    if (
                        before is None
                        or after is None
                        or before.head != after.head
                        or before.tail != after.tail
                        or not set(before.atoms) < set(after.atoms)
                        or tuple(atom for atom in after.atoms if atom in before.atoms) != before.atoms
                    ):
                        raise _Unproved
        try:
            if old is None and (left is None or right is None):
                item = left or right
            else:
                assert left is not None and right is not None
                raw = _value(old.raw if old else None, left.raw, right.raw)
                item = left if left.raw == raw else right
        except _Unproved:
            if (
                old is None
                or old.named is None
                or left is None
                or right is None
                or left.named is None
                or right.named is None
            ):
                raise
            raw = _merge_delimited(old.named, left.named, right.named)
            ast = parse(raw, grammar)
            if ast is None or len(ast.named_children) != 1 or ast.named_children[0].type != "import_statement":
                raise
            item = _import(raw, ast.named_children[0], b"")
            if item.module != module or item.bindings != left.bindings | right.bindings:
                raise _Unproved from None
        assert item is not None
        gaps = tuple(item.gap if item else None for item in (old, left, right))
        if any(gap is not None and not _TRIVIA.fullmatch(gap) for gap in gaps) and not gaps[0] == gaps[1] == gaps[2]:
            raise _Unproved
        gap = _value(*gaps)
        merged[module] = _Import(gap or b"", item.raw, module, item.runtime, item.bindings, item.named)
        if item.bindings.keys() & bindings:
            raise _Unproved
        bindings.update(item.bindings)

    def join(left: tuple[bytes, ...], right: tuple[bytes, ...]) -> tuple[bytes, ...]:
        first = {module for module in left if current[module].runtime}
        second = {module for module in right if incoming[module].runtime}
        if first and second and first != second:
            raise _Unproved  # Two newly requested modules can have noncommuting initialization.
        return _additions(left, right)

    order = _order(tuple(base), tuple(current), tuple(incoming), modules, join)
    return order, merged


def _set_membership(data: bytes, root: Node, bounds: tuple[int, int]) -> None:
    for node in _nodes(root):
        if node.type not in _IDENTIFIERS or (name := _raw(data, node)) not in (_SET_NAME, b"Set"):
            continue
        parent = node.parent
        if parent is None:
            raise _Unproved
        if name == b"Set":
            if parent.type == "new_expression" and parent.child_by_field_name("constructor") == node:
                continue
            if node.type == "type_identifier":
                continue
            raise _Unproved
        if parent.type == "variable_declarator" and parent.child_by_field_name("name") == node:
            if parent.start_byte < bounds[0] < bounds[1] <= parent.end_byte:
                continue
        if parent.type == "member_expression" and parent.child_by_field_name("object") == node:
            call = parent.parent
            if (
                _raw(data, _field(parent, "property")) == b"has"
                and call is not None
                and call.type == "call_expression"
                and call.child_by_field_name("function") == parent
            ):
                continue
        raise _Unproved


def _source(path: bytes, base: _Text, current: _Text, incoming: _Text, grammar: str) -> tuple[str, str]:
    b, c, n = (b"\n".join(line.encode() for line in side.lines) for side in (base, current, incoming))
    data = (b, c, n)
    old, left, right = (parse(text, grammar) for text in data)
    if old is None or left is None or right is None:
        raise _Unproved
    roots = (old, left, right)
    spans: list[tuple[tuple[tuple[int, int], ...], bytes]] = []
    driver = ""
    import_content = [
        tuple(_raw(text, node) for node in root.named_children if node.type == "import_statement")
        for text, root in zip(data, roots, strict=True)
    ]
    expected_imports: tuple[dict[bytes, _Import], tuple[bytes, ...]] | None = None
    if import_content[0] != import_content[1] or import_content[0] != import_content[2]:
        (bi, br, _), (ci, cr, cl), (ni, nr, nl) = (_imports(text, root) for text, root in zip(data, roots, strict=True))
        order, merged = _merge_imports((bi, ci, ni), (cl, nl), grammar)
        pieces: list[bytes] = []
        for i, module in enumerate(order):
            item = merged[module]
            if item.gap and i == 0:
                raise _Unproved
            pieces.extend(((item.gap or b"\n") if i else b"", item.raw))
        spans.append(((br, cr, nr), b"".join(pieces)))
        expected_imports = (merged, order)
        driver = "imports"

    expected_set: bytes | None = None
    if path == _SET_PATH:
        (bs, bspan), (cs, cspan), (ns, nspan) = (
            _literal_set(text, root) for text, root in zip(data, roots, strict=True)
        )
        if bs != cs and bs != ns:
            for text, root, bounds in zip(data, roots, (bspan, cspan, nspan), strict=True):
                _set_membership(text, root, bounds)
            expected_set = _merge_delimited(bs, cs, ns)
            spans.append(((bspan, cspan, nspan), expected_set))
            driver = "provider-set" if not driver else "imports+provider-set"

    if not spans:
        raise _Unproved
    offsets: tuple[int, ...] = (0, 0, 0)
    output = []
    for ranges, replacement in spans:
        if any(a < offset for (a, _), offset in zip(ranges, offsets, strict=True)):
            raise _Unproved
        output.append(_value(*(text[offset:a] for text, offset, (a, _) in zip(data, offsets, ranges, strict=True))))
        output.append(replacement)
        offsets = tuple(end for _, end in ranges)
    output.append(_value(*(text[offset:] for text, offset in zip(data, offsets, strict=True))))
    result = b"".join(output)
    parsed = parse(result, grammar)
    if parsed is None:
        raise _Unproved
    if expected_imports is not None:
        actual, _, _ = _imports(result, parsed)
        expected, order = expected_imports
        if tuple(actual) != order or any(actual[key].raw != item.raw for key, item in expected.items()):
            raise _Unproved
    if expected_set is not None:
        actual_set, bounds = _literal_set(result, parsed)
        if actual_set.render() != expected_set:
            raise _Unproved
        _set_membership(result, parsed, bounds)
    lines = tuple(result.decode().split("\n")) if result else ()
    return _layout(base, current, incoming, lines), driver


_ORDER_SENSITIVE = frozenset(
    {
        "import_declaration",
        "import_statement",
        "import_from_statement",
        "future_import_statement",
        "use_declaration",
        "extern_crate_declaration",
        "mod_item",
    }
)


def _directives(data: bytes, root: Node) -> tuple[tuple[tuple[str, bytes], ...], ...]:
    # The ordinary formatter treats import sorting as style. Rebasing cannot make that assumption:
    # module execution order (including Python from-import lookups) can be observable.
    directives = []
    for node in _nodes(root):
        if node.type not in _ORDER_SENSITIVE and not (
            node.type == "export_statement" and node.child_by_field_name("source") is not None
        ):
            continue
        if node.type == "mod_item" and node.child_by_field_name("body") is not None:
            continue
        pending = [node]
        leaves = []
        while pending:
            child = pending.pop()
            if child.child_count:
                pending.extend(reversed(child.children))
            elif child.type not in (";", ","):
                leaves.append((child.type, _raw(data, child)))
        directives.append(tuple(leaves))
    return tuple(directives)


def _semantic_key(text: str, grammar: str) -> object:
    if grammar == "markdown":
        _md(_Text.parse(text).lines)
        markdown = markdown_document(text)
        if markdown is not None:
            return markdown.document.tokens
    elif grammar in _DOCUMENTS:
        document = _DOCUMENTS[grammar](text)
        if document is not None:
            return document.tokens
    elif grammar in SUPPORTED:
        if (root := parse(text, grammar)) is not None:
            tree = format_tree(root, text, grammar)
            if tree is not None:
                return tree.tokens, tree.python, _directives(text.encode(), root)
    raise _Unproved


def _format_merge(base: _Text, current: _Text, incoming: _Text, syntax: _Syntax) -> str:
    old, left, right = (side.render().replace("\r\n", "\n") for side in (base, current, incoming))
    key = _semantic_key(old, syntax.grammar)

    def equivalent(before: str, after: str, expected: object) -> bool:
        return _semantic_key(after, syntax.grammar) == expected and reformat_only(before, after, syntax) == after

    pure_left = base != current and equivalent(old, left, key)
    pure_right = base != incoming and equivalent(old, right, key)
    if not (pure_left or pure_right):
        raise _Unproved
    semantic = right if pure_left else left
    try:
        lines = _diff3(base.lines, current.lines, incoming.lines)
    except _Unproved:
        # An aligned line can change both spacing and an identifier/literal. Project *both* raw
        # edits, then re-parse the complete output against the semantic side, never choose it alone.
        if not len(base.lines) == len(current.lines) == len(incoming.lines):
            raise
        merged = []
        for b, c, n in zip(base.lines, current.lines, incoming.lines, strict=True):
            if b == c or b == n or c == n:
                merged.append(_value(b, c, n))
            elif max(len(b), len(c), len(n)) <= 4096:
                merged.append("".join(_diff3(tuple(b), tuple(c), tuple(n))))
            else:
                raise _Unproved from None
        lines = tuple(merged)
    result = _layout(base, current, incoming, lines)
    if not equivalent(semantic, result.replace("\r\n", "\n"), _semantic_key(semantic, syntax.grammar)):
        raise _Unproved
    return result


_UNSPECIFIED = b"unspecified"
_NO_ATTR = (_UNSPECIFIED, b"unset")


def _text_policy(policy: PathAttrs) -> bool:
    return (
        policy.binary == _UNSPECIFIED
        and policy.diff != b"unset"
        and policy.text in (_UNSPECIFIED, b"set", b"auto")
        and policy.merge in (_UNSPECIFIED, b"set", b"text")
        and all(attr in _NO_ATTR for attr in (policy.filter, policy.encoding, policy.ident))
        and policy.crlf == _UNSPECIFIED
        and policy.eol in (*_NO_ATTR, b"lf", b"crlf")
    )


def _allowed(stop: Stop, path: bytes) -> PathAttrs:
    # Attribute definitions in the unmerged index are neither the current nor incoming policy.
    attrs_path = b".gitattributes"
    parts = path.split(b"/")[:-1]
    controls = {attrs_path, *(b"/".join((*parts[:i], attrs_path)) for i in range(1, len(parts) + 1))}
    if path in controls or any(conflict.path in controls for conflict in stop.conflicts):
        raise _Unproved
    policy = read_attrs(stop.work, (path,))[path]
    if not _text_policy(policy) or read_attrs(stop.work, (path,), cached=True)[path] != policy:
        raise _Unproved
    return policy


def structural_merge(
    path: bytes, base: bytes, current: bytes, incoming: bytes, policy: PathAttrs
) -> tuple[bytes, str] | None:
    """Prove a three-way content resolution from pinned regular blobs and their shared Git attributes."""
    if not _text_policy(policy):
        return None
    explicit_eol = policy.eol in (b"lf", b"crlf")
    if explicit_eol and any(b"\r" in data for data in (base, current, incoming)):
        return None
    try:
        if _changelog_name(path):
            candidate = merge_changelog(path, base, current, incoming)
            driver = "changelog"
        else:
            name = os.fsdecode(path)
            override = policy.lgit_format
            syntax = (
                _SYNTAX_BY_SUFFIX.get(
                    path_suffix(name) or shebang_suffix(base, current) or shebang_suffix(base, incoming)
                )
                if override == _UNSPECIFIED
                else _named_syntax(override.decode())
            )
            if syntax is None:
                return None
            markdown = syntax.grammar == "markdown"
            if markdown:
                texts, markers = _markdown_inputs(base, current, incoming)
            else:
                texts = (_Text.parse(_decode(base)), _Text.parse(_decode(current)), _Text.parse(_decode(incoming)))
                markers = ()
            result = None
            driver = ""
            if markdown:
                if path.rsplit(b"/", 1)[-1].lower() == b"readme.md":
                    try:
                        result = _merge_readme(*texts)
                        driver = "anchored-list"
                    except _Unproved:
                        pass
                if result is None:
                    try:
                        result = _merge_tables(*texts)
                        driver = "markdown-table"
                    except _Unproved:
                        pass
            elif syntax.grammar in _JS:
                try:
                    result, driver = _source(path, *texts, syntax.grammar)
                except _Unproved:
                    pass
            if result is None:
                result = _format_merge(*texts, syntax)
                driver = "format-only"
            if (markdown and _markers(result) != markers) or (not markdown and _MARKER.search(result)):
                return None
            candidate = result.encode()
    except UnicodeError, _Unproved:
        return None
    if candidate is None or (explicit_eol and b"\r" in candidate):
        return None
    return candidate, driver


def structural_resolution(stop: Stop, conflict: Conflict) -> Resolution | None:
    """Prove a full-file resolution only when the working, indexed and historical policies agree."""
    base, current, incoming = conflict.base, conflict.current, conflict.incoming
    if base is None or current is None or incoming is None:
        return None
    if base.mode not in ("100644", "100755") or not base.mode == current.mode == incoming.mode:
        return None
    path = conflict.path
    try:
        policy = _allowed(stop, path)
        stop.prefetch((base, current, incoming))
        proved = structural_merge(path, stop.blob(base), stop.blob(current), stop.blob(incoming), policy)
        if proved is None:
            return None
        origins = {stop.head, stop.plan.cut, stop.plan.source, stop.plan.target}
        if stop.live is not None:
            origins.update((*stop.live.bases, *stop.live.incoming))
            if stop.live.source is not None:
                origins.add(stop.live.source)
        if stop.original is not None:
            origins.add(stop.original)
            if stop.phase == "replay" and stop.original != stop.head:
                origins.add(f"{stop.original}^")
        if any(read_attrs(stop.work, (path,), source=origin)[path] != policy for origin in origins):
            return None
    except GitError, _Unproved:
        return None
    result, driver = proved
    return Resolution(path, base.mode, data=result, driver=driver)
