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

import src.api.db.engine as db_engine_mod  # noqa: E402
from src.api.app import create_app  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_engine_cache():
    """Reset the module-level engine cache before AND after every test.

    The cache is intentionally global (singleton engine per process),
    which means an earlier test that imports / builds an engine and
    does not drive a full lifespan shutdown leaves ``_engine`` set
    when this file's tests run.  That pollution would make the
    post-lifespan reset assertions impossible to interpret — the
    assertion would have to distinguish ``the lifespan didn't reset``
    from ``a later test built a new engine after the reset``.

    Resetting the cache around each test scopes the assertion strictly
    to the lifespan we drive inside the test body.
    """
    db_engine_mod._engine = None
    db_engine_mod._session_factory = None
    yield
    db_engine_mod._engine = None
    db_engine_mod._session_factory = None


def _drive_one_lifespan() -> None:
    """Start and stop a single TestClient, exercising the full lifespan."""
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        # One trivial request to ensure the lifespan startup ran.
        r = client.get("/api/v1/health")
        assert r.status_code == 200


def test_engine_cache_reset_after_lifespan_shutdown() -> None:
    """After lifespan exits, ``_engine`` must be ``None``.

    Otherwise the next TestClient reuses the disposed engine whose
    aiosqlite threads still reference the closed event loop.
    """
    _drive_one_lifespan()
    assert db_engine_mod._engine is None, (
        "lifespan shutdown must reset _engine to None — got " f"{db_engine_mod._engine!r}"
    )


def test_session_factory_cache_reset_after_lifespan_shutdown() -> None:
    """After lifespan exits, ``_session_factory`` must be ``None``.

    The session factory holds a reference to the disposed engine; if
    it persists, ``get_db`` returns sessions bound to the dead engine.
    Explicitly builds the factory before lifespan exit so the assertion
    actually exercises the reset path (``/health`` alone does not use
    ``get_db`` and therefore would not build the factory).
    """
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        # Force the session factory into existence so the post-shutdown
        # reset has something to reset.
        _ = db_engine_mod._get_session_factory()
        assert db_engine_mod._session_factory is not None
    assert db_engine_mod._session_factory is None, (
        "lifespan shutdown must reset _session_factory to None — got "
        f"{db_engine_mod._session_factory!r}"
    )


def test_consecutive_test_clients_work() -> None:
    """Two back-to-back TestClient cycles must both serve requests.

    This proves the second cycle gets a fresh, functional engine
    rather than a disposed one.  Verified via the database-touching
    readiness endpoint (``/api/v1/health/ready``), not engine object
    identity — Python may reuse freed memory addresses after GC,
    making ``is not`` comparisons on disposed objects unreliable.
    """
    for _ in range(2):
        app = create_app()
        with TestClient(app, raise_server_exceptions=False) as client:
            r = client.get("/api/v1/health/ready")
            # 200 (ready) or 503 (not ready) both indicate the engine
            # responded; what matters is the request did not crash with
            # "Event loop is closed".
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
