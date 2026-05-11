# Gate 2 Strict-Schema Canary Policy

This document defines a lightweight, process-level safeguard against
re-introducing the description-only stub-tool pathology that produced a
multi-month run of symptom patches before the May 2026 architectural fix
(PR #99 and follow-ups).  The canary policy is **process discipline, not
CI-enforced** — it lives here so reviewers and contributors can apply it
consistently.

## What the canaries are

Two smoke models in `tests/evaluation/models.yaml` act as strict-schema
canaries:

| Model | OpenRouter id | Role |
|---|---|---|
| `deepseek-v3` | `deepseek/deepseek-chat` | Strict-schema canary #1.  Surfaced the description-only pathology in the first place: it returned empty responses on `procurement_supplier_registration` and stopped after one tool call on `finance_invoice_approval_workflow`. |
| `kimi-k2-5` | `moonshotai/kimi-k2.5` | Strict-schema canary #2.  Independent confirmation that the fix is structural, not DeepSeek-specific.  Added May 2026. |

These two are *not* "weak reasoning" models to be patched around — they
are honest reporters of stub-tool design defects that more permissive
models (Claude-Sonnet, GPT-4o, Llama-Cerebras) mask by tolerating
schema/description mismatch.

## What the policy protects

The architectural fix landed in PR #99 has three load-bearing
properties:

1. **Per-tool typed pydantic schemas** in
   `tests/evaluation/stub_tool_registry.py` with at most two required
   fields, all others `Optional[T] = None`, and `extra="forbid"`.
2. **Structured return templates** that echo input + add `status` +
   synthetic id, with no domain inference or directive language.
3. **Description and schema co-located** in the registry, so changes
   move together.

If any of (1)–(3) silently regresses, DeepSeek-V3 / Kimi-K2.5 will fail
where they previously passed.  Other models will keep passing.

## Trigger for the canary check

Any PR that touches **any** of:

- `tests/evaluation/runner.py`
- `tests/evaluation/stub_tool_registry.py`
- `tests/evaluation/ci_gate2.py`
- `tests/evaluation/scenarios/*.yaml`
- `tests/evaluation/models.yaml`

…must include in the **PR description body**:

1. The output of one targeted run filtered to the two canary models.
2. A one-line confirmation that both passed 7/7, or, if not, an
   explanation of *why* the structural fix is preserved even with the
   regression.

## How to run the canary check locally

From the repo root:

```bash
# Roughly $0.05, ~3 minutes wall clock.
PYTHONUNBUFFERED=1 COGTRIX_DATA_DIR=/tmp/cogtrix-gate2-data \
  uv run python - <<'PY'
import os, sys
sys.path.insert(0, ".")
from tests.evaluation.ci_gate2 import run_gate2_smoke
from tests.evaluation.runner import load_all_scenarios, load_model_registry

models = [m for m in load_model_registry() if m.id in ("deepseek-v3", "kimi-k2-5")]
scenarios = [s for s in load_all_scenarios()
             if "smoke" in (s.tags or []) or not s.tags]
sys.exit(run_gate2_smoke(scenarios=scenarios, models=models))
PY
```

Acceptable output: all 14 (2 models × 7 scenarios) report
`passed=True score=1.00`.  The exit code is 0 on full pass, 1 on any
failure.

Authentication: needs at least `OPENROUTER_API_KEY` exported.  Both
canary models route via OpenRouter; no native DeepSeek / Moonshot key
is required.

## What to do when the canary fails

Diagnose at the **schema / return-template / description** layer first,
not the model layer.  Specifically:

1. Did a new tool get added to `stub_tool_registry.py` with the wrong
   shape?  Check that schemas have ≤ 2 required fields, that
   `extra="forbid"` is set, and that the return template only echoes
   provided input.
2. Did a scenario's `success_criteria` start asserting a substring
   that the agent has no way to produce without a domain hint?  See
   the **C1** constraint in `test_stub_tool_registry.py`.
3. Did `_build_stub_tools` get accidentally bypassed (e.g. someone
   wired in a different stub-building path for one scenario)?

Resist the temptation to add a per-scenario `tool_descriptions`
override to "fix" the canary.  That is the symptom-patching pattern
the architectural fix exists to prevent.  The test
`test_no_smoke_scenario_uses_tool_descriptions_override` enforces this.

If the failure is genuinely model-side (e.g. Moonshot ships a degraded
k2.5, OpenRouter changes routing), open an issue and consider
demoting the model from `smoke: true`.  Do **not** patch scenario YAMLs
to accommodate it.

## Why this is process-level rather than CI-enforced

A CI hook that automatically re-runs the canaries on every PR
touching the eval framework is a worthwhile future addition but
deferred for now.  Reasons:

- The full `ci_gate2` job already runs on every push to `next` /
  `main` / release branches, so a regression *will* fail Gate 2 — the
  manual canary in the PR body is a faster pre-merge signal, not the
  only signal.
- The current matrix size (5 smoke models × 7 scenarios = 35 runs,
  ~$0.45, ~17 min) is borderline for the 25-minute Gate 2 timeout.
  Adding a parallel canary-only job would double the API cost without
  changing the failure-detection surface — Gate 2 catches the same
  regressions.
- The scenarios eligible for canary protection may evolve; pinning
  the policy in CI before it has stabilised through real use risks
  forcing premature reformulation.

Promote to CI-enforced once the policy has been applied to ≥10 PRs
without significant churn, or if a canary-detectable regression slips
past Gate 2 (the latter has not happened to date).

## Cross-references

- The architectural fix and its proofs: `tests/evaluation/stub_tool_registry.py` header docstring and PR #99.
- The C1-C8 guardrails (tested in CI today): `tests/evaluation/test_stub_tool_registry.py`.
- The runner timeout-hang regression test:
  `tests/evaluation/test_runner_timeout.py`.
- The flush invariant for `ci_gate2` progress output:
  `tests/evaluation/test_ci_gate2.py::test_run_gate2_smoke_default_emit_flushes_each_line`.
