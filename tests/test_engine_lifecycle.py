"""Regression tests for the lazy-engine lifecycle fix.

Background
----------
src/api/db/engine.py holds a module-level ``_engine`` cache that is
populated lazily on first access and disposed by the FastAPI lifespan
shutdown hook.  Before the fix, the cache was never reset to ``None``
after disposal.  Consecutive ``with TestClient(app)`` blocks in tests
therefore reused the disposed engine, whose aiosqlite worker thread was
tied to the *first* TestClient's (now-closed) event loop.  Any DB
operation in the *second* TestClient then triggered:

    RuntimeError: Event loop is closed

inside the aiosqlite worker thread, surfacing as
``PytestUnhandledThreadExceptionWarning``.

What these tests guard against
--------------------------------
1. ``_engine`` is ``None`` after every lifespan shutdown.
2. Consecutive TestClients each build a *distinct* engine object.
3. Three back-to-back TestClients that hit DB endpoints produce no
   ``PytestUnhandledThreadExceptionWarning`` (re-enables that warning
   category as an error for the duration of the test so the global
   filterwarning suppression does not hide a regression).
"""

from __future__ import annotations

import os
import warnings

import pytest

os.environ.setdefault("COGTRIX_DB_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("COGTRIX_JWT_SECRET", "testsecret_mustbe32chars_minimum00")

from fastapi.testclient import TestClient  # noqa: E402

import src.api.db.engine as _db_engine_mod  # noqa: F401, E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _app():
    from src.api.app import create_app

    return create_app()


# ---------------------------------------------------------------------------
# State-based regression tests (fast, deterministic)
# ---------------------------------------------------------------------------


class TestEngineResetAfterLifespan:
    def setup_method(self, _) -> None:
        # Start each test from a known-clean engine state regardless of
        # prior-test state.  The full test sweep can leave _engine non-None
        # if an earlier test's TestClient errored without completing its
        # lifespan shutdown (e.g. test_api_ws_assistant.py's module-level
        # ``app`` singleton tests that error in the full sweep context).
        # Resetting here keeps these tests independent of that pollution;
        # the invariant under test is the POST-condition (engine is None
        # after lifespan shutdown), not the pre-condition.
        _db_engine_mod._engine = None
        _db_engine_mod._session_factory = None

    def test_engine_is_none_after_first_testclient_exits(self):
        """_engine must be reset to None when a TestClient's lifespan
        shuts down so the next client starts with a clean slate."""
        with TestClient(_app(), raise_server_exceptions=False):
            assert (
                _db_engine_mod._engine is not None
            ), "_engine was never built during lifespan startup"

        assert _db_engine_mod._engine is None, (
            "_engine was not reset to None after lifespan shutdown; "
            "the next TestClient would reuse a disposed engine tied to a "
            "dead event loop (regression of the aiosqlite RuntimeError bug)."
        )

    def test_session_factory_is_none_after_first_testclient_exits(self):
        """_session_factory must also be reset so it does not keep a
        reference to the disposed engine."""
        with TestClient(_app(), raise_server_exceptions=False):
            pass

        assert (
            _db_engine_mod._session_factory is None
        ), "_session_factory was not reset to None after lifespan shutdown."

    def test_consecutive_testclients_use_functional_engines(self):
        """After the first TestClient resets _engine to None, the second
        must build a fresh, functional engine — not silently reuse the
        disposed one.

        We test functional correctness (DB health check succeeds) rather
        than object identity: Python may reuse the same memory address for
        a newly-allocated engine after the first is garbage-collected,
        making ``is not`` comparisons unreliable across GC boundaries.  A
        genuinely reused *disposed* engine would fail the health check.
        """
        with TestClient(_app(), raise_server_exceptions=False) as c1:
            r1 = c1.get("/api/v1/health/ready-full")
            assert r1.status_code == 200, "First client DB check failed"

        assert _db_engine_mod._engine is None  # reset confirmed

        with TestClient(_app(), raise_server_exceptions=False) as c2:
            assert (
                _db_engine_mod._engine is not None
            ), "Second TestClient did not build a new engine"
            r2 = c2.get("/api/v1/health/ready-full")
            assert (
                r2.status_code == 200
            ), "Second TestClient DB check failed — possible disposed-engine reuse"


# ---------------------------------------------------------------------------
# Warning-level regression test
# ---------------------------------------------------------------------------


class TestNoThreadExceptionAcrossClients:
    def test_no_event_loop_closed_warning(self):
        """Three consecutive TestClients that exercise the DB must not
        produce PytestUnhandledThreadExceptionWarning.

        The global filterwarnings entry in pyproject.toml silences this
        category to keep CI output clean.  This test re-enables it as an
        error for its own scope so a regression is caught even with the
        global suppressor in place.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error", pytest.PytestUnhandledThreadExceptionWarning)
            for _ in range(3):
                with TestClient(_app(), raise_server_exceptions=False) as c:
                    c.get("/api/v1/health/ready-full")
