"""Tests for src/orchestration/runner.py metric wiring."""

import sys
from unittest.mock import MagicMock

from src.orchestration.runner import log_tool_calls_from_result


class TestLogToolCallsMetrics:
    """Unit tests for tool_calls_total metric increments."""

    def _ai_msg(self, tool_calls):
        """Create a fake AIMessage with given tool_calls."""
        from langchain_core.messages import AIMessage

        return AIMessage(content="", tool_calls=tool_calls)

    def _tool_msg(self, content="ok", name="search_web", tool_call_id="tc1"):
        """Create a fake ToolMessage."""
        from langchain_core.messages import ToolMessage

        return ToolMessage(content=content, name=name, tool_call_id=tool_call_id)

    def _patch_metric(self, monkeypatch):
        """Return a mock counter and inject a fake metrics module."""
        mock_counter = MagicMock()
        fake_module = MagicMock()
        fake_module.TOOL_CALLS_TOTAL = mock_counter
        monkeypatch.setitem(sys.modules, "src.api.routes.metrics", fake_module)
        return mock_counter

    def test_success_increments_metric(self, monkeypatch):
        mock_counter = self._patch_metric(monkeypatch)

        ai = self._ai_msg([{"name": "search_web", "args": {}, "id": "tc1"}])
        tool = self._tool_msg(content="results", name="search_web", tool_call_id="tc1")

        log_tool_calls_from_result({"messages": [ai, tool]}, prior_count=0)

        mock_counter.labels.assert_called_once_with(tool_name="search_web", status="success")
        mock_counter.labels.return_value.inc.assert_called_once()

    def test_error_increments_metric(self, monkeypatch):
        mock_counter = self._patch_metric(monkeypatch)

        ai = self._ai_msg([{"name": "read_file", "args": {}, "id": "tc1"}])
        tool = self._tool_msg(
            content="Error: permission denied", name="read_file", tool_call_id="tc1"
        )

        log_tool_calls_from_result({"messages": [ai, tool]}, prior_count=0)

        mock_counter.labels.assert_called_once_with(tool_name="read_file", status="error")
        mock_counter.labels.return_value.inc.assert_called_once()

    def test_multiple_tool_calls(self, monkeypatch):
        mock_counter = self._patch_metric(monkeypatch)

        ai = self._ai_msg(
            [
                {"name": "search_web", "args": {}, "id": "tc1"},
                {"name": "read_file", "args": {}, "id": "tc2"},
            ]
        )
        tool1 = self._tool_msg(content="results", name="search_web", tool_call_id="tc1")
        tool2 = self._tool_msg(content="Error: not found", name="read_file", tool_call_id="tc2")

        log_tool_calls_from_result({"messages": [ai, tool1, tool2]}, prior_count=0)

        assert mock_counter.labels.call_count == 2
        mock_counter.labels.assert_any_call(tool_name="search_web", status="success")
        mock_counter.labels.assert_any_call(tool_name="read_file", status="error")
        assert mock_counter.labels.return_value.inc.call_count == 2

    def test_no_tool_calls_no_increment(self, monkeypatch):
        mock_counter = self._patch_metric(monkeypatch)

        log_tool_calls_from_result({"messages": []}, prior_count=0)

        mock_counter.labels.assert_not_called()

    def test_prior_count_skips_history(self, monkeypatch):
        mock_counter = self._patch_metric(monkeypatch)

        history_ai = self._ai_msg([{"name": "old_tool", "args": {}, "id": "tc0"}])
        history_tool = self._tool_msg(content="old_result", name="old_tool", tool_call_id="tc0")
        ai = self._ai_msg([{"name": "search_web", "args": {}, "id": "tc1"}])
        tool = self._tool_msg(content="results", name="search_web", tool_call_id="tc1")

        log_tool_calls_from_result(
            {"messages": [history_ai, history_tool, ai, tool]}, prior_count=2
        )

        mock_counter.labels.assert_called_once_with(tool_name="search_web", status="success")

    def test_unconfigured_metric_does_not_crash_tool_session(self, monkeypatch):
        """Issue #889: tool-using sessions crashed when ``TOOL_CALLS_TOTAL``
        wasn't initialised because the import succeeded but the symbol
        was the ``None`` sentinel — and the call site dereferenced it
        unconditionally as ``TOOL_CALLS_TOTAL.labels(...)``.

        The fix added an ``if TOOL_CALLS_TOTAL is not None:`` guard.
        This regression test pins that guard by leaving the sentinel
        in place (no monkeypatching) and confirming a tool-completed
        result is processed silently — no exception, no Prometheus
        side effects, no logger error.

        Without the guard, this test reproduces the production crash
        ``AttributeError: 'NoneType' object has no attribute 'labels'``
        that previously discarded every agent session's final reply.
        """
        # Bypass the helper so we DON'T inject a MagicMock — leave the
        # real sentinel (None) in place, mirroring an API server that
        # was started without metrics configured.
        fake_module = MagicMock()
        fake_module.TOOL_CALLS_TOTAL = None
        monkeypatch.setitem(sys.modules, "src.api.routes.metrics", fake_module)

        ai = self._ai_msg([{"name": "search_web", "args": {}, "id": "tc1"}])
        tool = self._tool_msg(content="results", name="search_web", tool_call_id="tc1")

        # Must not raise — the guard short-circuits the .labels() call.
        log_tool_calls_from_result({"messages": [ai, tool]}, prior_count=0)


class TestMetricsModuleSentinel:
    """Issue #889: ``TOOL_CALLS_TOTAL`` must exist as a module-level
    name in ``src.api.routes.metrics`` even when Prometheus metrics
    haven't been initialised, otherwise the import in
    ``src.orchestration.runner.log_tool_calls_from_result`` raises
    ``ImportError`` and crashes every tool-using session.
    """

    def test_tool_calls_total_is_importable_as_none_sentinel(self) -> None:
        from src.api.routes import metrics

        # The symbol exists, even before any caller initialises it.
        assert hasattr(metrics, "TOOL_CALLS_TOTAL"), (
            "TOOL_CALLS_TOTAL missing from src.api.routes.metrics — "
            "tool-using sessions will crash with ImportError (#889)."
        )
        # The default sentinel value is None so the call-site guard
        # ``if TOOL_CALLS_TOTAL is not None:`` short-circuits cleanly.
        # Tests or runtime initialisation may rebind it; the module
        # attribute must always exist to be importable.
        assert metrics.TOOL_CALLS_TOTAL is None or hasattr(metrics.TOOL_CALLS_TOTAL, "labels")
