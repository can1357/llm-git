"""Line-aligned edit scopes derived from pinned conflict and checkpoint preimages."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

from .rebase_oracle import ProtocolError, digest

MAX_LINES = 12_000
MAX_REPLACEMENT = 12_000
_SLICE = 3_000
_NEIGHBORS = 220
_SIDE_NAMES = ("base", "current", "incoming")
INSERTION_ORDERS = ("current_then_incoming", "incoming_then_current")
_SYMBOL = re.compile(r"[A-Za-z_$][\w$]{3,}")
_FENCES = re.compile(r"(?m)^(?:<{7,}|>{7,}|\|{7,})(?: [^\r\n]*)?\r?$|^={7,}\r?$")
_FENCE = re.compile(r"(?:(?P<mark><{7,}|>{7,}|\|{7,})(?: [^\r\n]*)?|(?P<sep>={7,}))\r?\n?\Z")


def lf_lines(text: str) -> list[str]:
    # Git counts LF only (not Unicode separators or form feeds, which can occur in a line).
    return (
        text.splitlines(keepends=True)
        if all(c not in text for c in "\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")
        else [match[0] for match in re.finditer(r"[^\n]*\n|[^\n]+\Z", text)]
    )


@dataclass(slots=True)
class Lines:
    text: str
    rows: list[str]
    offsets: list[int]
    at: dict[int, int]

    @classmethod
    def split(cls, text: str) -> Lines:
        rows = lf_lines(text)
        if len(rows) > MAX_LINES:
            raise ProtocolError("text exceeds the scoped line budget")
        offsets = [0]
        for row in rows:
            offsets.append(offsets[-1] + len(row))
        return cls(text, rows, offsets, {offset: n for n, offset in enumerate(offsets)})

    def slice(self, start: int, end: int) -> str:
        return self.text[self.offsets[start] : self.offsets[end]]

    def project(self, source: Lines, start: int, end: int) -> tuple[int, int] | None:
        """Find exact whole lines, using adjacent source lines only to disambiguate."""
        if start == end:
            return None
        for radius in (0, 1, 2):
            left, right = max(0, start - radius), min(len(source.rows), end + radius)
            needle = source.slice(left, right)
            original = source.offsets[left]
            if source.text.find(needle) != original or source.text.find(needle, original + 1) >= 0:
                continue
            found = self.text.find(needle)
            if found < 0 or self.text.find(needle, found + 1) >= 0:
                continue
            if found in self.at and found + len(needle) in self.at:
                return self.at[found] + start - left, self.at[found] + end - left
        return None


@dataclass(frozen=True, slots=True)
class Region:
    id: str
    start: int
    end: int
    kind: str
    sides: tuple[str | None, str | None, str | None]  # base, current, incoming
    nearby: tuple[str, str]
    first_line: int
    last_line: int
    insertion_offset: int | None = None

    @property
    def required(self) -> bool:
        return self.kind == "conflict"

    def ordered_insertion(self, choice: str) -> str | None:
        at = self.insertion_offset
        if at is None or choice not in INSERTION_ORDERS:
            return None
        base, current, incoming = self.sides
        assert base is not None and current is not None and incoming is not None
        left, right = (
            current[at : at + len(current) - len(base)],
            incoming[at : at + len(incoming) - len(base)],
        )
        if choice == "incoming_then_current":
            left, right = right, left
        return "".join((base[:at], left, right, base[at:]))

    def wire(self, alias: str, *, required: bool, keep: bool, parent_api: str | None) -> dict[str, Any]:
        slices: dict[str, Any] = {}
        for label, text in zip(_SIDE_NAMES, self.sides, strict=True):
            if label != "current" and text is not None and text == self.sides[1]:
                slices[label] = {"same_as": "current"}
            elif text is not None and len(text.encode()) > _SLICE:
                slices[label] = {"prefix": text[:600], "suffix": text[-240:], "truncated": True}
            else:
                slices[label] = text
        return {
            "id": alias,
            "kind": self.kind,
            "required": required,
            "candidate_lines": [self.first_line, self.last_line],
            "before": self.nearby[0],
            "slices": slices,
            "after": self.nearby[1],
            "choices": [
                *(["keep"] if keep else []),
                *(
                    label
                    for label, text in zip(_SIDE_NAMES, self.sides, strict=True)
                    if self.required and text is not None
                ),
                *(INSERTION_ORDERS if self.insertion_offset is not None else ()),
                *(["parent_api"] if parent_api is not None else []),
            ],
            **({"parent_api": parent_api} if parent_api is not None else {}),
        }


def projected_dependencies(regions: Sequence[Region]) -> set[str]:
    """Symbols changed on only one side can couple otherwise-clean authored lines."""
    names: set[str] = set()
    for region in regions:
        if region.required:
            current, incoming = (set(_SYMBOL.findall(text or "")) for text in region.sides[1:])
            names.update(current ^ incoming)
    return names


def projects_dependency(region: Region, names: set[str]) -> bool:
    return bool(names and names.intersection(_SYMBOL.findall(region.sides[1] or "")))


def _insertion_range(base: str, side: str) -> tuple[int, int]:
    """Return the inclusive base offsets at which this side can be a single insertion."""
    prefix = next((i for i, (a, b) in enumerate(zip(base, side, strict=False)) if a != b), len(base))
    suffix = next(
        (i for i, (a, b) in enumerate(zip(reversed(base), reversed(side), strict=False)) if a != b),
        len(base),
    )
    return len(base) - suffix, prefix


def _pinned_slice(stage: str | None, text: str) -> bool:
    if stage is None:
        return False
    if not text:
        return True  # A diff3 marker can describe a zero-width gap in a present base.
    at = stage.find(text)
    while at >= 0:
        if (at == 0 or stage[at - 1] == "\n") and (text.endswith("\n") or at + len(text) == len(stage)):
            return True
        at = stage.find(text, at + 1)
    return False


def _insertion_offset(
    sides: tuple[str | None, str | None, str | None], trusted: tuple[str | None, str | None, str | None]
) -> int | None:
    base, current, incoming = sides
    if (
        base is None
        or current is None
        or incoming is None
        or current == incoming
        or min(len(current), len(incoming)) <= len(base)
        or max(len(current), len(incoming)) > _SLICE
    ):
        return None
    sizes = len(base.encode()), len(current.encode()), len(incoming.encode())
    if max(sizes) > _SLICE or sizes[1] + sizes[2] - sizes[0] > MAX_REPLACEMENT:
        return None
    c_min, c_max = _insertion_range(base, current)
    i_min, i_max = _insertion_range(base, incoming)
    at = min(c_max, i_max)
    if at < max(c_min, i_min):
        return None
    # The candidate is editable, so also require its exact slices to occur in the
    # pinned stages. A missing stage cannot be used as an empty ancestor.
    if not all(_pinned_slice(stage, text) for stage, text in zip(trusted, (base, current, incoming), strict=True)):
        return None
    return at


def _scope(
    binding: str,
    candidate: Lines,
    start: int,
    end: int,
    kind: str,
    sides: tuple[str | None, str | None, str | None],
) -> Region:
    left, right = candidate.offsets[start], candidate.offsets[end]
    before = candidate.slice(max(0, start - 2), start)[-_NEIGHBORS:]
    after = candidate.slice(end, min(len(candidate.rows), end + 2))[:_NEIGHBORS]
    if _FENCES.search(before):
        before = ""
    if _FENCES.search(after):
        after = ""
    return Region(
        "region-" + digest([binding, kind, left, right])[:24], left, right, kind, sides, (before, after), start, end
    )


def fence_counts(text: str) -> Counter[str]:
    return Counter(mark.rstrip("\r") for mark in _FENCES.findall(text))


def _marker_regions(binding: str, candidate: Lines, trusted: Sequence[str | None]) -> list[Region]:
    regions = []
    fences = [(i, m["mark"] or m["sep"]) for i, line in enumerate(candidate.rows) if (m := _FENCE.fullmatch(line))]
    i = 0
    while i < len(fences):
        start, first = fences[i]
        i += 1
        if first[0] != "<":
            continue
        width = len(first)
        base_line = sep = end = None
        j = i
        while j < len(fences):
            line, mark = fences[j]
            if len(mark) != width:
                j += 1
                continue
            if mark[0] == "|" and base_line is None and sep is None:
                base_line = line
            elif mark[0] == "=" and sep is None:
                sep = line
            elif mark[0] == ">" and sep is not None:
                end = line
                break
            else:
                break
            j += 1
        if end is None or sep is None:
            continue  # final file validation also rejects unmatched/untrusted fences
        i = j + 1
        full = candidate.slice(start, end + 1)
        if any(side is not None and full in side for side in trusted):
            continue
        base = candidate.slice(base_line + 1, sep) if base_line is not None else None
        current = candidate.slice(start + 1, sep if base_line is None else base_line)
        incoming = candidate.slice(sep + 1, end)

        def without_synthetic_lf(text: str | None, side: str | None) -> str | None:
            if text and text.endswith("\n") and side and not side.endswith("\n") and side.endswith(text[:-1]):
                return text[:-1]
            return text

        contents: tuple[str | None, str | None, str | None] = (base, current, incoming)
        if end + 1 == len(candidate.rows):
            # Git inserts a separator LF before fences when a side does not end in one.
            contents = (
                without_synthetic_lf(base, trusted[0]),
                without_synthetic_lf(current, trusted[1]),
                without_synthetic_lf(incoming, trusted[2]),
            )
        regions.append(_scope(binding, candidate, start, end + 1, "conflict", contents))
    return regions


def _changes(old: Lines, new: Lines) -> list[tuple[int, int, int, int]]:
    return [
        (a, b, c, d) for tag, a, b, c, d in SequenceMatcher(None, old.rows, new.rows).get_opcodes() if tag != "equal"
    ]


def _merge_style_base(
    candidate: Lines,
    base: Lines,
    sides: tuple[str | None, str | None],
    regions: list[Region],
) -> None:
    """Recover an omitted merge-style ancestor only when exact line projections agree."""
    projections: list[tuple[Lines, Sequence[tuple[str, int, int, int, int]]] | None] = []
    for text in sides:
        if text is not None:
            side = Lines.split(text)
            projections.append((side, SequenceMatcher(None, base.rows, side.rows).get_opcodes()))
        else:
            projections.append(None)
    for i, region in enumerate(regions):
        if region.sides[0] is not None:
            continue
        matches = set()
        for text, projection in zip(region.sides[1:], projections, strict=True):
            if text is None or projection is None:
                continue
            side, opcodes = projection
            left = right = None
            for radius in (2, 1, 0):
                before = candidate.slice(max(0, region.first_line - radius), region.first_line)
                after = candidate.slice(region.last_line, min(len(candidate.rows), region.last_line + radius))
                needle = before + text + after
                pos = side.text.find(needle) if needle else -1
                if pos < 0 or side.text.find(needle, pos + 1) >= 0:
                    continue
                left = side.at.get(pos + len(before))
                right = side.at.get(pos + len(before) + len(text))
                if left is not None and right is not None:
                    break
            if left is None or right is None:
                continue
            # A non-equal opcode may project as a whole, never as an invented fraction.
            spans = []
            for tag, a, b, c, d in opcodes:
                if c == d:
                    if left < c < right or left == c == right:
                        spans.append((a, b))
                elif c < right and left < d:
                    clipped = max(c, left), min(d, right)
                    if tag == "equal":
                        spans.append((a + clipped[0] - c, a + clipped[1] - c))
                    elif clipped == (c, d):
                        spans.append((a, b))
                    else:
                        spans.clear()
                        break
            if spans:
                matches.add((spans[0][0], spans[-1][1]))
        if len(matches) == 1:
            ((start, end),) = matches
            regions[i] = replace(region, sides=(base.slice(start, end), *region.sides[1:]))


def conflict_regions(
    binding: str,
    text: str,
    sides: tuple[str | None, str | None, str | None],
    *,
    migration_line: Callable[[str], bool] | None = None,
) -> tuple[Region, ...]:
    candidate = Lines.split(text)
    regions = _marker_regions(binding, candidate, sides)
    if not regions:
        return ()
    base, incoming = (Lines.split(value) for value in (sides[0] or "", sides[2] or ""))
    if sides[0] is not None and any(region.sides[0] is None for region in regions):
        _merge_style_base(candidate, base, (sides[1], sides[2]), regions)
    for i, region in enumerate(regions):
        if (at := _insertion_offset(region.sides, sides)) is not None:
            regions[i] = replace(region, insertion_offset=at)

    def add_projection(start: int, end: int, first: int, last: int, old: str | None) -> None:
        if migration_line is None:
            authored = incoming.slice(first, last)
            regions.append(_scope(binding, candidate, start, end, "projected", (old, authored, authored)))
            return
        # The containing hunk already proved a unique line-aligned projection.
        # Use its exact offset map, even where a participating line repeats elsewhere.
        for pos in range(first, last):
            line = incoming.rows[pos]
            if migration_line(line):
                left = start + pos - first
                ancestor = old if last == first + 1 else None
                regions.append(_scope(binding, candidate, left, left + 1, "projected", (ancestor, line, line)))

    marked = tuple(regions)
    matching = None
    match_index = 0
    for a, b, c, d in _changes(base, incoming):
        if c == d:
            continue
        projected = candidate.project(incoming, c, d)
        if projected and all(
            projected[1] <= region.first_line or region.last_line <= projected[0] for region in regions
        ):
            add_projection(*projected, c, d, base.slice(a, b))
            continue

        # Git can land only part of an authored hunk outside the fences. Scope those
        # unchanged projections, not the whole original patch or any neighboring text.
        if matching is None:
            matching = SequenceMatcher(None, incoming.rows, candidate.rows).get_matching_blocks()
        while match_index < len(matching) and matching[match_index].a + matching[match_index].size <= c:
            match_index += 1
        for idx in range(match_index, len(matching)):
            match = matching[idx]
            if match.a >= d:
                break
            source_left, source_right = max(c, match.a), min(d, match.a + match.size)
            left = match.b + source_left - match.a
            end = match.b + source_right - match.a
            clean = []
            for region in marked:
                if region.first_line >= end:
                    break
                if left < region.first_line:
                    clean.append((left, region.first_line))
                left = max(left, region.last_line)
            if left < end:
                clean.append((left, end))
            for start, stop in clean:
                first, last = match.a + start - match.b, match.a + stop - match.b
                if any(start < region.last_line and region.first_line < stop for region in regions):
                    continue
                if candidate.project(incoming, first, last) != (start, stop):
                    continue
                old = base.slice(a, b) if (first, last) == (c, d) else None
                add_projection(start, stop, first, last, old)
    return tuple(sorted(regions, key=lambda item: item.start))


def checkpoint_regions(binding: str, text: str, before: str, authored: str, rebased_parent: str) -> tuple[Region, ...]:
    """Land only in the checkpoint's delta or in a unique projection of an authored hunk."""
    landed, old, new, upstream = (Lines.split(value) for value in (text, before, authored, rebased_parent))
    originals = _changes(old, new)
    by_base: dict[str, str | None] = {}
    for a, b, c, d in originals:
        base = old.slice(a, b)
        by_base[base] = None if base in by_base else new.slice(c, d)
    regions = []
    for a, b, c, d in _changes(upstream, landed):
        base = upstream.slice(a, b)
        regions.append(_scope(binding, landed, c, d, "checkpoint", (base, landed.slice(c, d), by_base.get(base))))
    for a, b, c, d in originals:
        for source, start, end in ((old, a, b), (new, c, d)):
            projected = landed.project(source, start, end)
            if projected is None:
                continue
            left, right = projected
            start_at, end_at = landed.offsets[left], landed.offsets[right]
            if any(start_at <= item.end and item.start <= end_at for item in regions):
                continue
            regions.append(
                _scope(
                    binding,
                    landed,
                    left,
                    right,
                    "checkpoint",
                    (old.slice(a, b), landed.slice(left, right), new.slice(c, d)),
                )
            )
    return tuple(sorted(regions, key=lambda item: item.start))
