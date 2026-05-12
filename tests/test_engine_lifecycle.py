"""Regression tests for the async DB engine lifecycle.

These tests guard against a class of bugs where the module-level
``_engine`` / ``_session_factory`` cache in ``src.api.db.engine``
survives lifespan shutdown.  When that happens, a new ``TestClient``
(which spins up a fresh asyncio event loop via anyio's portal) reuses
a disposed engine whose aiosqlite worker threads are still bound to
the previous, now-closed loop.  Pending thread callbacks then fire on
the closed loop and Python emits
``PytestUnhandledThreadExceptionWarning: RuntimeError: Event loop is
closed``.

The production fix lives in ``src.api.app.lifespan``: after
``engine.dispose()``, the module-level cache is reset to ``None`` so
the next lifespan builds a fresh engine bound to its own loop.

Why behavioural-only assertions: ``tests/test_api_db_url_resolution.py``
deletes and re-imports ``src.api.db.engine`` mid-suite to test
``data_dir`` precedence.  Although it restores ``sys.modules`` on
teardown, the ``validate_connection`` function captured by ``app.py``
at import time still binds to the ORIGINAL module's closure, while
the lifespan's runtime ``import src.api.db.engine as _db_engine_mod``
resolves to whichever instance is currently in ``sys.modules``.  The
two references can diverge after the re-import class runs, which
makes direct ``_engine is None`` assertions flaky in the full suite.
These tests instead verify the user-facing guarantee: consecutive
``TestClient`` cycles serve requests without leaking
``PytestUnhandledThreadExceptionWarning``.
"""

from __future__ import annotations

import asyncio
import os
import warnings

import pytest

pytest.importorskip("fastapi")

_TEST_JWT_SECRET = "testsecret_mustbe32chars_minimum00"
os.environ.setdefault("COGTRIX_JWT_SECRET", _TEST_JWT_SECRET)
os.environ.setdefault("COGTRIX_DB_URL", "sqlite+aiosqlite:///:memory:")

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402


def test_consecutive_test_clients_work() -> None:
    """Two back-to-back TestClient cycles must both serve requests.

    This proves the second cycle gets a functional engine — either a
    fresh one (after the lifespan cache reset) or a reusable one.
    Verified via the database-touching readiness endpoint
    (``/api/v1/health/ready``).  What matters is the request does not
    crash with "Event loop is closed".
    """
    for _ in range(2):
        app = create_app()
        with TestClient(app, raise_server_exceptions=False) as client:
            r = client.get("/api/v1/health/ready")
            assert r.status_code in (200, 503), (
                f"second TestClient cycle failed: status={r.status_code}, " f"body={r.text}"
            )


def test_no_event_loop_closed_warning_across_clients() -> None:
    """Three consecutive TestClient cycles must not leak
    ``PytestUnhandledThreadExceptionWarning`` or ``RuntimeError: Event
    loop is closed`` from aiosqlite worker threads.

    The block re-enables ``PytestUnhandledThreadExceptionWarning`` as
    an error in case a global filter is masking it elsewhere — that
    way a regression here will fail loudly even if the project-wide
    ``filterwarnings`` config is later relaxed.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", pytest.PytestUnhandledThreadExceptionWarning)
        for _ in range(3):
            app = create_app()
            with TestClient(app, raise_server_exceptions=False) as client:
                r = client.get("/api/v1/health/ready")
                assert r.status_code in (200, 503)
        # Give any in-flight aiosqlite worker callbacks a tick to
        # surface before catch_warnings exits.
        asyncio.run(asyncio.sleep(0))
