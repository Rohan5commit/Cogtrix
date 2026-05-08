"""Tests for Gate 2 CI smoke runner."""

from __future__ import annotations

from tests.evaluation.ci_gate2 import run_gate2_smoke, score_result
from tests.evaluation.runner import EvalResult, EvalScenario, ModelConfig


def _scenario() -> EvalScenario:
    return EvalScenario(
        id="procurement_po_approval_basic",
        domain="procurement",
        title="PO approval",
        description="Create a PO from a supplier quote.",
        user_prompt="Create a PO.",
        system_prompt="You are Cogtrix.",
        tools_required=["create_po"],
        expected_outcome="PO created.",
        success_criteria=["contains:PO created"],
    )


def _model() -> ModelConfig:
    return ModelConfig(
        id="mock",
        provider="anthropic",
        display_name="Mock",
        tier="smoke",
        smoke=True,
        env_key="ANTHROPIC_API_KEY",
        model_id="mock-model",
        openrouter_model_id="anthropic/mock-model",
    )


def _result(
    passed: bool = True,
    error: str | None = None,
    *,
    task_completion: bool = True,
) -> EvalResult:
    """Build a mock EvalResult with task_completion mirroring tool_calls.

    The default is task_completion=True because tool_calls_made covers
    tool_calls_required.  Tests that need to exercise the partial-
    completion branch (issue #1268) pass task_completion=False
    explicitly.
    """
    return EvalResult(
        scenario_id="procurement_po_approval_basic",
        model_id="mock",
        model_display_name="Mock",
        passed=passed,
        tool_calls_made=["create_po"],
        tool_calls_required=["create_po"],
        turns_used=2,
        elapsed_seconds=0.1,
        final_response="PO created.",
        error=error,
        task_completion=task_completion,
        tool_selection_rate=100.0 if task_completion else 0.0,
    )


def test_score_result_uses_dict_payload(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_score_scenario(payload, judge_model="claude-sonnet-4-6"):
        captured["payload"] = payload
        captured["judge_model"] = judge_model
        return 0.75

    monkeypatch.setattr("tests.evaluation.ci_gate2.score_scenario", fake_score_scenario)

    assert score_result(_scenario(), _result(), judge_model="custom-judge") == 0.75
    assert captured["judge_model"] == "custom-judge"
    assert captured["payload"]["scenario"]["id"] == "procurement_po_approval_basic"
    assert captured["payload"]["scenario"]["tools_required"] == ["create_po"]


def test_run_gate2_smoke_logs_scores_and_failure(monkeypatch) -> None:
    # Isolate from real environment keys — only set the one we want.
    from tests.evaluation.runner import _KEY_PRIORITY

    for key in _KEY_PRIORITY:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-value")

    logs: list[str] = []
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.run_scenario",
        lambda scenario, model, active_key=None: _result(False),
    )
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.score_result",
        lambda scenario, result, judge_model="claude-sonnet-4-6": 0.25,
    )

    exit_code = run_gate2_smoke(
        scenarios=[_scenario()],
        models=[_model()],
        emit=logs.append,
    )

    assert exit_code == 1
    score_lines = [line for line in logs if "score=" in line]
    assert score_lines, f"No score line in logs{logs}"
    assert "score=0.25" in score_lines[0]
    assert "passed=False" in score_lines[0]


def test_run_gate2_smoke_judge_rescues_substring_mismatch(monkeypatch) -> None:
    """Substring success-criteria are too brittle for natural-language
    variation ("VP" vs "Vice President"); when the agent called every
    required tool AND the judge approves, a substring mismatch alone
    does not fail the run.

    Strict-gate behaviour (issue #1268): structural ``task_completion``
    is the floor, judge ≥ 0.5 is the ceiling — the substring check
    inside ``EvalResult.passed`` is allowed to flip False without
    failing the gate.  This test pins that allowance.
    """
    from tests.evaluation.runner import _KEY_PRIORITY

    for key in _KEY_PRIORITY:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-value")

    logs: list[str] = []
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.run_scenario",
        # passed=False (substring mismatch) but task_completion=True
        # (all required tools were actually called).
        lambda scenario, model, active_key=None: _result(passed=False, task_completion=True),
    )
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.score_result",
        lambda scenario, result, judge_model="claude-sonnet-4-6": 1.0,
    )

    exit_code = run_gate2_smoke(
        scenarios=[_scenario()],
        models=[_model()],
        emit=logs.append,
    )

    assert exit_code == 0, f"Judge score 1.0 should pass; logs={logs}"
    score_lines = [line for line in logs if "score=" in line]
    assert score_lines and "passed=True" in score_lines[0]


def test_run_gate2_smoke_judge_cannot_rescue_partial_completion(monkeypatch) -> None:
    """Issue #1268: a run that called only some required tools must fail
    even when the judge LLM gives a passing score on the prose response.

    DeepSeek-V3 once finished ``finance_invoice_approval_workflow`` after
    calling ``classify_invoice`` only — skipping ``route_for_approval``
    and ``notify_approver`` — yet the judge rated the summary at 0.50
    and the gate let it through.  The strict gate must instead require
    structural completion as a hard floor that the judge cannot lift.
    """
    from tests.evaluation.runner import _KEY_PRIORITY

    for key in _KEY_PRIORITY:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-value")

    logs: list[str] = []
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.run_scenario",
        # task_completion=False simulates the partial-completion path.
        lambda scenario, model, active_key=None: _result(passed=False, task_completion=False),
    )
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.score_result",
        # Judge generously gives 1.0 on prose alone.
        lambda scenario, result, judge_model="claude-sonnet-4-6": 1.0,
    )

    exit_code = run_gate2_smoke(
        scenarios=[_scenario()],
        models=[_model()],
        emit=logs.append,
    )

    assert exit_code == 1, (
        "Partial completion must fail the gate even with a perfect judge score; " f"logs={logs}"
    )
    # The PARTIAL_COMPLETION diagnostic line must be emitted so CI logs are
    # actionable when the gate flips from previously-passing to failing.
    assert any(
        "PARTIAL_COMPLETION" in line for line in logs
    ), f"Missing PARTIAL_COMPLETION diagnostic in logs: {logs}"


def test_run_gate2_smoke_retries_on_empty_response_flake(monkeypatch) -> None:
    """DeepSeek-V3 via OpenRouter occasionally returns an empty response
    (tools=0, content='', no error) on certain prompts.  This is the
    same class of transient flake as a network timeout — the agent
    produced nothing usable through no fault of the test.

    The smoke runner must retry once before flunking the run, matching
    the existing transient-error retry behaviour.  Without retry, every
    smoke run has a non-trivial chance of failing on whichever DeepSeek
    scenario hit the empty-response path.
    """
    from tests.evaluation.runner import _KEY_PRIORITY

    for key in _KEY_PRIORITY:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-value")

    call_count = {"n": 0}

    def fake_run_scenario(scenario, model, active_key=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            # Simulate the empty-response flake: no tools, no content,
            # no error.  Today this is reported as a clean run.
            return EvalResult(
                scenario_id=scenario.id,
                model_id=model.id,
                model_display_name=model.display_name,
                passed=False,
                tool_calls_made=[],
                tool_calls_required=list(scenario.tools_required),
                turns_used=1,
                elapsed_seconds=0.5,
                final_response="",
                error=None,
                task_completion=False,
                tool_selection_rate=0.0,
            )
        # Second attempt succeeds with full completion.
        return _result(passed=True, task_completion=True)

    logs: list[str] = []
    monkeypatch.setattr("tests.evaluation.ci_gate2.run_scenario", fake_run_scenario)
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.score_result",
        lambda scenario, result, judge_model="claude-sonnet-4-6": 1.0,
    )

    exit_code = run_gate2_smoke(
        scenarios=[_scenario()],
        models=[_model()],
        emit=logs.append,
    )

    assert call_count["n"] == 2, (
        f"Expected one retry after empty-response flake; got n={call_count['n']}. " f"Logs: {logs}"
    )
    assert exit_code == 0, f"Empty-response flake should retry and pass; logs={logs}"
    assert any(
        "RETRY" in line and "empty_response" in line.lower() for line in logs
    ), f"Expected RETRY ... empty_response log; logs={logs}"


def test_run_gate2_smoke_does_not_retry_genuine_partial_completion(monkeypatch) -> None:
    """Empty-response retry must NOT mask genuine partial completion —
    a run that called SOME tools but not all required ones is a real
    failure (issue #1268), not a flake.  Retrying it would defeat the
    strict gate's purpose.
    """
    from tests.evaluation.runner import _KEY_PRIORITY

    for key in _KEY_PRIORITY:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-value")

    call_count = {"n": 0}

    def fake_run_scenario(scenario, model, active_key=None):
        call_count["n"] += 1
        # Genuine partial completion: ONE tool was called and a final
        # response was generated, but other required tools were skipped.
        # This is the #1268 failure mode and must be reported as fail.
        return EvalResult(
            scenario_id=scenario.id,
            model_id=model.id,
            model_display_name=model.display_name,
            passed=False,
            tool_calls_made=["create_po"],
            tool_calls_required=["create_po", "route_approval_request"],
            turns_used=2,
            elapsed_seconds=1.0,
            final_response="PO created.",
            error=None,
            task_completion=False,
            tool_selection_rate=50.0,
        )

    logs: list[str] = []
    monkeypatch.setattr("tests.evaluation.ci_gate2.run_scenario", fake_run_scenario)
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.score_result",
        lambda scenario, result, judge_model="claude-sonnet-4-6": 1.0,
    )

    multi_tool_scenario = EvalScenario(
        id="procurement_po_approval_basic",
        domain="procurement",
        title="PO approval",
        description="",
        user_prompt="",
        system_prompt="",
        tools_required=["create_po", "route_approval_request"],
        expected_outcome="",
        success_criteria=[],
    )

    exit_code = run_gate2_smoke(
        scenarios=[multi_tool_scenario],
        models=[_model()],
        emit=logs.append,
    )

    assert call_count["n"] == 1, (
        "Genuine partial completion (some tools called, some missing) must NOT retry; "
        f"got n={call_count['n']}. Logs: {logs}"
    )
    assert exit_code == 1, f"Genuine partial completion must fail; logs={logs}"


def test_run_gate2_smoke_falls_back_on_captured_auth_error(monkeypatch) -> None:
    """When ``run_scenario`` catches a 402/credits error and stuffs it into
    ``EvalResult.error``, ``_try_run_with_key`` must still recognize it and
    fall back to the next priority key — otherwise the entire scenario fails
    on the first key when a later key would have worked."""
    from tests.evaluation.runner import _KEY_PRIORITY

    for key in _KEY_PRIORITY:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-broke-value")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-good-value")

    # First call (OpenRouter) returns a 402-credits error in EvalResult.error.
    # Second call (the next eligible key, OpenAI) returns a clean pass.
    call_count = {"n": 0}

    def fake_run_scenario(scenario, model, active_key=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return _result(
                passed=False,
                error=(
                    "Error code: 402 - {'error': {'message': "
                    "'This request requires more credits...'}}"
                ),
            )
        return _result(passed=True)

    logs: list[str] = []
    monkeypatch.setattr("tests.evaluation.ci_gate2.run_scenario", fake_run_scenario)
    monkeypatch.setattr(
        "tests.evaluation.ci_gate2.score_result",
        lambda scenario, result, judge_model="claude-sonnet-4-6": 1.0,
    )

    # Use an OpenAI-keyed model so OPENAI_API_KEY is eligible as the second key.
    openai_model = ModelConfig(
        id="gpt-4o",
        provider="openai",
        display_name="GPT-4o",
        tier="A",
        smoke=True,
        env_key="OPENAI_API_KEY",
        model_id="gpt-4o",
        openrouter_model_id="openai/gpt-4o",
    )

    exit_code = run_gate2_smoke(
        scenarios=[_scenario()],
        models=[openai_model],
        emit=logs.append,
    )

    assert (
        call_count["n"] == 2
    ), f"Expected fallback to second key (n=2 calls), got n={call_count['n']}. Logs: {logs}"
    assert exit_code == 0, f"Fallback path should succeed; logs={logs}"
    assert any(
        "KEY_FAIL" in line and "OPENROUTER_API_KEY" in line for line in logs
    ), f"Expected KEY_FAIL log for OpenRouter; logs={logs}"


def test_try_run_with_key_retries_on_transient_error(monkeypatch) -> None:
    """Transient errors (timeout, connection, rate-limit) should trigger one
    retry before giving up — this reduces flakiness from temporary provider
    issues (see issue #1124)."""
    from tests.evaluation.ci_gate2 import _try_run_with_key

    call_count = {"n": 0}

    def fake_run_scenario(scenario, model, active_key=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise TimeoutError("Connection timed out after 30s")
        return _result(passed=True)

    monkeypatch.setattr("tests.evaluation.ci_gate2.run_scenario", fake_run_scenario)

    logs: list[str] = []
    result = _try_run_with_key(
        _scenario(),
        _model(),
        ("ANTHROPIC_API_KEY", "sk-test"),
        emit=logs.append,
    )

    assert call_count["n"] == 2, f"Expected 2 calls (1 retry), got {call_count['n']}"
    assert result is not None
    assert result.passed is True
    assert any("RETRY" in line for line in logs), f"Expected RETRY log; logs={logs}"


def test_try_run_with_key_retries_on_transient_error_in_result(monkeypatch) -> None:
    """When ``run_scenario`` catches a transient error and stuffs it into
    ``EvalResult.error``, the retry logic must recognise it and retry."""
    from tests.evaluation.ci_gate2 import _try_run_with_key

    call_count = {"n": 0}

    def fake_run_scenario(scenario, model, active_key=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return _result(
                passed=False,
                error="Rate limit exceeded: 429 Too Many Requests",
            )
        return _result(passed=True)

    monkeypatch.setattr("tests.evaluation.ci_gate2.run_scenario", fake_run_scenario)

    logs: list[str] = []
    result = _try_run_with_key(
        _scenario(),
        _model(),
        ("ANTHROPIC_API_KEY", "sk-test"),
        emit=logs.append,
    )

    assert call_count["n"] == 2, f"Expected 2 calls (1 retry), got {call_count['n']}"
    assert result is not None
    assert result.passed is True
    assert any("RETRY" in line for line in logs), f"Expected RETRY log; logs={logs}"
