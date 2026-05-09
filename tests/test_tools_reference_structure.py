"""Structural guard tests for ``docs/TOOLS_REFERENCE.md`` — issue #921.

Issue #921: the "Slack Messaging" section had been appended after the
first ``## See Also`` block, leaving a duplicate footer at the bottom
of the document.  Readers navigating the Table of Contents missed
the Slack section, and the duplicate ``See Also`` wasted space and
created confusion about where the document ended.

These tests pin three structural invariants so a future edit cannot
silently re-introduce the same defect:

  1. There is exactly one ``## Slack Messaging`` heading.
  2. There is exactly one ``## See Also`` heading and it is the
     final top-level section in the file.
  3. The order of top-level sections in the body matches the order
     in the Table of Contents at the top of the file.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_DOC_PATH = Path(__file__).parent.parent / "docs" / "TOOLS_REFERENCE.md"


def _read_lines() -> list[str]:
    return _DOC_PATH.read_text(encoding="utf-8").splitlines()


def _h2_headings(lines: list[str]) -> list[tuple[int, str]]:
    """Return ``(line_number, heading_text)`` pairs for every ``## `` heading
    that is NOT inside a fenced code block.
    """
    result: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(lines, start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.startswith("## ") and not line.startswith("## ##"):
            result.append((idx, line[3:].strip()))
    return result


def _toc_entries(lines: list[str]) -> list[str]:
    """Return the list of section titles in the Table of Contents.

    The TOC is the contiguous block of ``- [Title](#anchor)`` lines near
    the top of the file.  The block ends at the first non-list line.
    """
    pat = re.compile(r"^- \[([^\]]+)\]\(#[^)]+\)\s*$")
    in_toc = False
    titles: list[str] = []
    for line in lines:
        m = pat.match(line.strip())
        if m:
            in_toc = True
            titles.append(m.group(1))
        elif in_toc:
            # First non-matching line after we've started consuming TOC
            # entries marks the end of the TOC block.
            break
    return titles


def test_slack_messaging_section_appears_exactly_once() -> None:
    headings = [h for _, h in _h2_headings(_read_lines())]
    count = headings.count("Slack Messaging")
    assert count == 1, (
        f"'## Slack Messaging' must appear exactly once; got {count}.  "
        "See issue #921 — a duplicate appendix-style placement re-introduces the defect."
    )


def test_see_also_section_appears_exactly_once_at_end() -> None:
    h = _h2_headings(_read_lines())
    headings = [text for _, text in h]
    count = headings.count("See Also")
    assert count == 1, (
        f"'## See Also' must appear exactly once; got {count}.  "
        "Issue #921: a stray duplicate footer was left behind when the Slack "
        "section was appended out-of-order."
    )
    assert headings[-1] == "See Also", (
        f"'## See Also' must be the final ## heading; last seen: {headings[-1]!r}.  "
        "Anything appended after See Also re-creates the issue #921 structural defect."
    )


def test_body_section_order_matches_toc() -> None:
    """Every TOC entry that has a matching ``## <Title>`` heading in the
    body must appear in the body in the same relative order.
    """
    lines = _read_lines()
    toc = _toc_entries(lines)
    body = [text for _, text in _h2_headings(lines)]

    # The TOC may list entries that are skipped in the body for sub-grouping
    # reasons; we only enforce relative order on titles that exist in both.
    common_in_toc = [t for t in toc if t in body]
    body_filtered = [b for b in body if b in common_in_toc]

    assert (
        body_filtered == common_in_toc
    ), f"Body section order does not match the TOC.\nTOC:  {common_in_toc}\nBody: {body_filtered}"


@pytest.mark.parametrize(
    "title",
    [
        "WhatsApp Messaging",
        "Telegram Messaging",
        "Slack Messaging",
        "Scheduling",
    ],
)
def test_messaging_sections_listed_in_toc_and_body(title: str) -> None:
    """The four messaging-adjacent sections that share a footer must all
    be discoverable from the TOC and present in the body — pins issue
    #921's specific concern that 'Slack Messaging' had been orphaned
    after the first See Also."""
    lines = _read_lines()
    assert title in _toc_entries(lines), f"TOC missing entry: {title!r}"
    body = [text for _, text in _h2_headings(lines)]
    assert title in body, f"Body missing '## {title}' section"
