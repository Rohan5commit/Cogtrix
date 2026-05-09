"""Issue #922: VERSIONING.md cross-references MIGRATION.md by version.

The cross-reference and the actual migration-guide title must agree.
A drift between them sends users following the link to a document
that doesn't cover the version range they expected.

The previous defect: ``VERSIONING.md`` said *"v0.x → v0.2.0 migration
is fully documented in MIGRATION.md"* while ``MIGRATION.md`` was
titled *"Migration Guide: v0.x → v1.0"*.

This test pins the agreement so a future edit that touches one
without the other will fail CI.
"""

from __future__ import annotations

import re
from pathlib import Path

_DOCS = Path(__file__).parent.parent / "docs"
_VERSIONING = _DOCS / "VERSIONING.md"
_MIGRATION = _DOCS / "MIGRATION.md"

# Captures the right-hand version in a "v0.x → vX.Y(.Z)?" arrow
# expression — works in both files.
_VERSION_ARROW_RE = re.compile(r"v0\.x\s*(?:→|->|to)\s*(v\d+(?:\.\d+){0,2})", re.IGNORECASE)


def _migration_guide_target_version() -> str:
    """Return the target version named in MIGRATION.md's H1 title."""
    text = _MIGRATION.read_text(encoding="utf-8")
    # First non-empty line is expected to be the H1.
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _VERSION_ARROW_RE.search(line)
        assert m, f"MIGRATION.md H1 does not contain a v0.x → vX.Y arrow: {line!r}"
        return m.group(1)
    raise AssertionError("MIGRATION.md is empty")


def _versioning_xref_version() -> str:
    """Return the version named in VERSIONING.md's MIGRATION.md cross-reference."""
    text = _VERSIONING.read_text(encoding="utf-8")
    # The cross-reference line is the one that mentions MIGRATION.md AND
    # contains a v0.x → vX.Y arrow.  There may be other references
    # (the "Consult MIGRATION.md" bullet doesn't carry a version), so
    # we filter on both conditions.
    for line in text.splitlines():
        if "MIGRATION.md" not in line:
            continue
        m = _VERSION_ARROW_RE.search(line)
        if m:
            return m.group(1)
    raise AssertionError(
        "VERSIONING.md has no MIGRATION.md cross-reference with an arrow expression. "
        "Issue #922 expects exactly one such line; if you removed it intentionally, "
        "delete this test alongside the change."
    )


def test_versioning_xref_version_matches_migration_guide_title() -> None:
    """The version named in VERSIONING.md's MIGRATION.md cross-reference
    must match the version in MIGRATION.md's H1 title.  Drift between
    these two surfaces is the exact defect issue #922 reported.
    """
    expected = _migration_guide_target_version()
    actual = _versioning_xref_version()
    assert actual == expected, (
        f"VERSIONING.md cross-references MIGRATION.md as targeting {actual!r} "
        f"but MIGRATION.md's H1 says {expected!r}.  Either update the "
        f"VERSIONING.md cross-reference or revise the MIGRATION.md title — "
        f"both must agree.  See issue #922."
    )
