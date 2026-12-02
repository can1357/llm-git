from __future__ import annotations

from collections import Counter

from lgit.rebase_regions import conflict_regions, fence_counts


def test_blank_line_side_at_eof_keeps_its_newline() -> None:
    marked = "a\n<<<<<<< ours\n\n=======\nx\n>>>>>>> theirs\n"
    (region,) = conflict_regions("b", marked, ("a\n", "a\n\n", "a\nx\n"))
    assert region.sides == ("", "\n", "x\n")


def test_short_marker_lookalikes_are_not_conflict_fences() -> None:
    assert fence_counts("=== Heading\n===\n>>> doctest\n<<<\n") == Counter()
