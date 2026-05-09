"""Tests for src.analysis.session_metrics."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.analysis.session_metrics import compute_session_metrics, write_session_metrics

SAMPLE_LOG = """\
2026-05-01 10:00:00.000 [INFO] [a1b2c3d4] TOOL_START: read_text_file
2026-05-01 10:00:01.000 [DEBUG] [a1b2c3d4] ⏱ call_model model.invoke: 1000ms
2026-05-01 10:00:02.000 [INFO] [a1b2c3d4] TOOL_START: search_web
2026-05-01 10:00:03.000 [DEBUG] [a1b2c3d4] ⏱ call_model model.invoke: 1000ms
2026-05-01 10:00:04.000 [INFO] [a1b2c3d4] TOOL_START: write_file
2026-05-01 10:00:05.000 [DEBUG] [a1b2c3d4] ⏱ call_model model.invoke: 1000ms
2026-05-01 10:00:06.000 [INFO] [a1b2c3d4] TOOL_START: checkpoint
2026-05-01 10:00:07.000 [INFO] [a1b2c3d4] TOOL_START: read_text_file
2026-05-01 10:00:08.000 [INFO] [a1b2c3d4] TOOL_START: search_web
2026-05-01 10:00:09.000 [INFO] [a1b2c3d4] TOOL_START: edit_file
2026-05-01 10:00:10.000 [INFO] [a1b2c3d4] Checkpoint nudge fired (calls_since=8, round=6)
2026-05-01 10:00:11.000 [INFO] [a1b2c3d4] Stuck detected — forcing thinking break
2026-05-01 10:00:12.000 [DEBUG] [a1b2c3d4] ⏱ call_model thinking_break: 2000ms
2026-05-01 10:00:13.000 [INFO] [a1b2c3d4] TOOL_START: create_directory
2026-05-01 10:00:14.000 [INFO] [a1b2c3d4] No new checkpoints in 20 rounds — forcing thinking break
"""


def _make_log_file(content: str) -> Path:
    path = Path(tempfile.gettempdir()) / "test_session.log"
    path.write_text(content, encoding="utf-8")
    return path


class TestComputeSessionMetrics:
    def test_basic_metrics(self):
        log_path = _make_log_file(SAMPLE_LOG)
        result = compute_session_metrics(str(log_path))

        assert result["session_id"] == "a1b2c3d4"
        assert result["total_tool_calls"] == 8
        # call_model rounds counted from "model.invoke" lines
        assert result["total_call_model_rounds"] == 3

        m = result["metrics"]

        # CD = 1 checkpoint / 8 tools = 12.5%
        assert m["checkpoint_density"]["value"] == pytest.approx(12.5, rel=0.01)

        # RBA = search_web before first non-discovery call
        # First call is read_text_file (discovery), second is search_web
        # First non-discovery is write_file at index 2
        # search_web at index 1 <= write_file at index 2 → 100%
        assert m["research_before_action"]["value"] == 100.0

        # TTFPA = first productive tool (search_web at index 1) → 2 rounds
        assert m["time_to_first_productive_action"]["value"] == 2

        # TCE proxy = non-discovery / total = 6 / 8 = 75.0%
        assert m["tool_call_efficiency"]["value"] == pytest.approx(75.0, rel=0.01)

        # WSHR = 2 searches, both followed by non-discovery within 5 calls
        assert m["web_search_hit_rate"]["value"] == 100.0

        # CRS proxy — read_text_file called 2× (<=2 threshold) → no violations
        assert m["context_retention_score"]["value"] == 100.0

    def test_no_search_web_returns_zero_rba(self):
        log = SAMPLE_LOG.replace("search_web", "read_text_file")
        log_path = _make_log_file(log)
        result = compute_session_metrics(str(log_path))
        assert result["metrics"]["research_before_action"]["value"] == 0.0

    def test_empty_log(self):
        log_path = _make_log_file("just some garbage\nno parseable lines\n")
        result = compute_session_metrics(str(log_path))
        assert "error" in result

    def test_manual_metrics_return_none_with_note(self):
        log_path = _make_log_file(SAMPLE_LOG)
        result = compute_session_metrics(str(log_path))
        m = result["metrics"]

        assert m["task_completion_rate"]["value"] is None
        assert "manual" in m["task_completion_rate"]["note"].lower()

        assert m["stuck_detection_accuracy"]["value"] is None
        assert "thinking breaks" in m["stuck_detection_accuracy"]["note"].lower()

        assert m["pivot_quality"]["value"] is None
        assert "manual" in m["pivot_quality"]["note"].lower()

        assert m["debug_loop_efficiency"]["value"] is None
        assert "diff" in m["debug_loop_efficiency"]["note"].lower()

    def test_composite_score_present(self):
        log_path = _make_log_file(SAMPLE_LOG)
        result = compute_session_metrics(str(log_path))
        assert "composite_score" in result
        assert isinstance(result["composite_score"], float)
        assert 0 <= result["composite_score"] <= 100

    def test_wshr_partial_hits(self):
        """Regression for #1011: WSHR must evaluate each search_web call, not always the first."""
        log = """\
2026-05-01 10:00:00.000 [INFO] [a1b2c3d4] TOOL_START: search_web
2026-05-01 10:00:01.000 [INFO] [a1b2c3d4] TOOL_START: read_text_file
2026-05-01 10:00:02.000 [INFO] [a1b2c3d4] TOOL_START: list_directory
2026-05-01 10:00:03.000 [INFO] [a1b2c3d4] TOOL_START: get_file_info
2026-05-01 10:00:04.000 [INFO] [a1b2c3d4] TOOL_START: read_text_file
2026-05-01 10:00:05.000 [INFO] [a1b2c3d4] TOOL_START: list_directory
2026-05-01 10:00:06.000 [INFO] [a1b2c3d4] TOOL_START: search_web
2026-05-01 10:00:07.000 [INFO] [a1b2c3d4] TOOL_START: write_file
"""
        log_path = _make_log_file(log)
        result = compute_session_metrics(str(log_path))
        # First search_web followed only by discovery tools → no hit
        # Second search_web followed by write_file → hit
        assert result["metrics"]["web_search_hit_rate"]["value"] == 50.0

    def test_multiple_sessions_picks_largest(self):
        log = SAMPLE_LOG + "2026-05-01 10:01:00.000 [INFO] [e5f6a7b8] TOOL_START: read_text_file\n"
        log_path = _make_log_file(log)
        result = compute_session_metrics(str(log_path))
        # a1b2c3d4 has 9 tools, e5f6a7b8 has 1
        assert result["session_id"] == "a1b2c3d4"


class TestWriteSessionMetrics:
    def test_writes_json_file(self, tmp_path: Path):
        log_path = _make_log_file(SAMPLE_LOG)
        out_dir = tmp_path / "metrics"
        out_file = write_session_metrics(str(log_path), str(out_dir))

        assert out_file.exists()
        assert out_file.name == "a1b2c3d4.json"

        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["session_id"] == "a1b2c3d4"
        assert "metrics" in data


# ── Issue #1011: _compute_wshr per-search isolation ──────────────────────────


class TestComputeWshrPerSearch:
    """Issue #1011: ``_compute_wshr`` previously called
    ``data.tool_calls.index("search_web", 0)`` on every loop
    iteration, always returning the index of the FIRST search_web.
    With N searches the result was always 0% or 100%, never a
    partial score.

    The fix uses ``start = idx + 1`` to advance past the previous
    match.  These tests exercise ``_compute_wshr`` directly (the
    existing integration test goes through the log parser);
    direct testing pins the function's contract in isolation so a
    refactor that breaks the offset advance would fail CI even if
    no full log fixture covered the case.
    """

    def _data(self, tool_calls: list[str]):  # type: ignore[no-untyped-def]
        """Build a minimal _SessionData stub with only the fields
        ``_compute_wshr`` reads.
        """
        from src.analysis.session_metrics import _SessionData

        return _SessionData(
            tool_calls=list(tool_calls),
            # ``searches`` carries one entry per search_web call —
            # the values (line numbers in the real parser) are not
            # read by _compute_wshr, only the count is.
            searches=[i for i, t in enumerate(tool_calls) if t == "search_web"],
        )

    def test_wshr_two_of_four_searches_hit_returns_50(self) -> None:
        """4 searches; HIT/MISS pattern alternating gives 50%.

        The "next 5 tool calls" window overlaps when searches are
        adjacent, so each search is padded with 5 discovery tools
        to isolate its evaluation window.
        """
        from src.analysis.session_metrics import _compute_wshr

        # Pattern: MISS, HIT, MISS, HIT — separated by 5 list_directory
        # padding so each search's next-5 window is isolated.
        ld5 = ["list_directory"] * 5
        tools = (
            ["search_web", *ld5]  # search 1 — all discovery → MISS
            + ["search_web", "write_file", *ld5[:4]]  # search 2 — HIT
            + ["search_web", *ld5]  # search 3 — MISS
            + ["search_web", "patch_file"]  # search 4 — HIT
        )
        data = self._data(tools)
        wshr = _compute_wshr(data)
        assert wshr == 50.0, (
            f"WSHR for 2-of-4 searches with hits should be 50.0, got {wshr}.  "
            "The pre-#1011 buggy implementation would have returned 0.0 or "
            "100.0 — a partial score is the actual proof the per-search "
            "offset advance is working."
        )

    def test_wshr_three_of_four_searches_hit_returns_75(self) -> None:
        """4 searches, 3 hits — guards that the partial score is not
        coincidentally always 50.0."""
        from src.analysis.session_metrics import _compute_wshr

        ld5 = ["list_directory"] * 5
        tools = (
            ["search_web", "write_file", *ld5[:4]]  # HIT
            + ["search_web", "patch_file", *ld5[:4]]  # HIT
            + ["search_web", *ld5]  # MISS
            + ["search_web", "edit_file"]  # HIT
        )
        data = self._data(tools)
        wshr = _compute_wshr(data)
        assert wshr == 75.0, f"WSHR for 3-of-4 searches with hits should be 75.0, got {wshr}"

    def test_wshr_no_searches_returns_none(self) -> None:
        """Empty input → None (no metric computable)."""
        from src.analysis.session_metrics import _compute_wshr

        data = self._data(["read_text_file", "list_directory"])
        assert _compute_wshr(data) is None

    def test_wshr_single_search_hit(self) -> None:
        """Single search followed by productive tool → 100%."""
        from src.analysis.session_metrics import _compute_wshr

        data = self._data(["search_web", "write_file"])
        assert _compute_wshr(data) == 100.0

    def test_wshr_single_search_miss(self) -> None:
        """Single search followed only by discovery → 0%."""
        from src.analysis.session_metrics import _compute_wshr

        data = self._data(["search_web", "list_directory", "read_text_file"])
        assert _compute_wshr(data) == 0.0

    def test_wshr_searches_in_different_positions_isolated(self) -> None:
        """The MOST important regression: two non-adjacent searches
        with different outcomes must produce different per-search
        results that sum correctly.

        Pre-fix: both iterations would inspect the FIRST search's
        next-5 slice (write_file present → HIT) and report 100%.
        Post-fix: second iteration finds search_web at the LATER
        position and inspects its specific next-5 slice (only
        discovery → MISS) so result is 50%.
        """
        from src.analysis.session_metrics import _compute_wshr

        data = self._data(
            [
                "search_web",  # First — followed by write_file (HIT)
                "write_file",
                "checkpoint",
                "read_text_file",
                "list_directory",
                "search_web",  # Second — followed only by discovery (MISS)
                "list_directory",
                "list_directory",
                "read_text_file",
            ]
        )
        wshr = _compute_wshr(data)
        assert wshr == 50.0, (
            f"Two-search test with HIT + MISS pattern should give 50%, got {wshr}.  "
            "The pre-#1011 bug would report 100% because both iterations "
            "would inspect the first search's slice."
        )
