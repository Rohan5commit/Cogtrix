"""Regression tests for org-scoping guards in assistant admin endpoints.

Tests the fix for issue #1136: security(api): restrict non-superadmin admins from
cross-tenant assistant/workflow data (ADR-0055 Phase 1).

All 5 assistant admin endpoints now enforce org-scoping:
- GET /chats (list_chats)
- GET /scheduled (list_scheduled)
- GET /deferred (list_deferred)
- GET /contacts (list_contacts)
- GET /guardrails (get_guardrails)

Superadmins see all orgs' data. Regular admins get 403 ORG_SCOPING_NOT_AVAILABLE.
"""

import uuid

from fastapi.testclient import TestClient

from src.api.auth import create_access_token


def _admin_token() -> str:
    """Return a valid regular admin JWT for test requests."""
    return create_access_token(
        user_id=str(uuid.uuid4()),
        role="admin",
    )


def _superadmin_token() -> str:
    """Return a valid superadmin JWT for test requests."""
    return create_access_token(
        user_id=str(uuid.uuid4()),
        role="superadmin",
    )


def _user_token() -> str:
    """Return a valid non-admin JWT for test requests."""
    return create_access_token(
        user_id=str(uuid.uuid4()),
        role="user",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAssistantAdminOrgScopingChats:
    """Tests for GET /chats endpoint."""

    def test_superadmin_gets_200_with_empty_list(self, client: TestClient) -> None:
        """Superadmin can list chats (empty list when none exist)."""
        response = client.get(
            "/api/v1/assistant/chats",
            headers={"Authorization": f"Bearer {_superadmin_token()}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "data" in data

    def test_regular_admin_gets_403_org_scoping_not_available(self, client: TestClient) -> None:
        """Regular admin (with org_id) gets 403 ORG_SCOPING_NOT_AVAILABLE."""
        response = client.get(
            "/api/v1/assistant/chats",
            headers={"Authorization": f"Bearer {_admin_token()}"},
        )
        assert response.status_code == 403
        data = response.json()
        assert data["error"]["code"] == "ORG_SCOPING_NOT_AVAILABLE"
        assert "not available for your account" in data["error"]["message"]

    def test_unauthenticated_gets_401(self, client: TestClient) -> None:
        """Unauthenticated users get 401 UNAUTHORIZED."""
        response = client.get("/api/v1/assistant/chats")
        assert response.status_code == 401


class TestAssistantAdminOrgScopingScheduled:
    """Tests for GET /scheduled endpoint."""

    def test_superadmin_gets_200_with_empty_list(self, client: TestClient) -> None:
        """Superadmin can list scheduled messages."""
        response = client.get(
            "/api/v1/assistant/scheduled",
            headers={"Authorization": f"Bearer {_superadmin_token()}"},
        )
        assert response.status_code == 200

    def test_regular_admin_gets_403_org_scoping_not_available(self, client: TestClient) -> None:
        """Regular admin gets 403 ORG_SCOPING_NOT_AVAILABLE."""
        response = client.get(
            "/api/v1/assistant/scheduled",
            headers={"Authorization": f"Bearer {_admin_token()}"},
        )
        assert response.status_code == 403
        data = response.json()
        assert data["error"]["code"] == "ORG_SCOPING_NOT_AVAILABLE"

    def test_unauthenticated_gets_401(self, client: TestClient) -> None:
        """Unauthenticated users get 401."""
        response = client.get("/api/v1/assistant/scheduled")
        assert response.status_code == 401


class TestAssistantAdminOrgScopingDeferred:
    """Tests for GET /deferred endpoint."""

    def test_superadmin_gets_200_with_empty_list(self, client: TestClient) -> None:
        """Superadmin can list deferred records."""
        response = client.get(
            "/api/v1/assistant/deferred",
            headers={"Authorization": f"Bearer {_superadmin_token()}"},
        )
        assert response.status_code == 200

    def test_regular_admin_gets_403_org_scoping_not_available(self, client: TestClient) -> None:
        """Regular admin gets 403 ORG_SCOPING_NOT_AVAILABLE."""
        response = client.get(
            "/api/v1/assistant/deferred",
            headers={"Authorization": f"Bearer {_admin_token()}"},
        )
        assert response.status_code == 403
        data = response.json()
        assert data["error"]["code"] == "ORG_SCOPING_NOT_AVAILABLE"

    def test_unauthenticated_gets_401(self, client: TestClient) -> None:
        """Unauthenticated users get 401."""
        response = client.get("/api/v1/assistant/deferred")
        assert response.status_code == 401


class TestAssistantAdminOrgScopingContacts:
    """Tests for GET /contacts endpoint."""

    def test_superadmin_gets_200_with_empty_list(self, client: TestClient) -> None:
        """Superadmin can list contacts."""
        response = client.get(
            "/api/v1/assistant/contacts",
            headers={"Authorization": f"Bearer {_superadmin_token()}"},
        )
        assert response.status_code == 200

    def test_regular_admin_gets_403_org_scoping_not_available(self, client: TestClient) -> None:
        """Regular admin gets 403 ORG_SCOPING_NOT_AVAILABLE."""
        response = client.get(
            "/api/v1/assistant/contacts",
            headers={"Authorization": f"Bearer {_admin_token()}"},
        )
        assert response.status_code == 403
        data = response.json()
        assert data["error"]["code"] == "ORG_SCOPING_NOT_AVAILABLE"

    def test_unauthenticated_gets_401(self, client: TestClient) -> None:
        """Unauthenticated users get 401."""
        response = client.get("/api/v1/assistant/contacts")
        assert response.status_code == 401


class TestAssistantAdminOrgScopingGuardrails:
    """Tests for GET /guardrails endpoint."""

    def test_superadmin_gets_200_with_empty_data(self, client: TestClient) -> None:
        """Superadmin can get guardrail status."""
        response = client.get(
            "/api/v1/assistant/guardrails",
            headers={"Authorization": f"Bearer {_superadmin_token()}"},
        )
        assert response.status_code == 200

    def test_regular_admin_gets_403_org_scoping_not_available(self, client: TestClient) -> None:
        """Regular admin gets 403 ORG_SCOPING_NOT_AVAILABLE."""
        response = client.get(
            "/api/v1/assistant/guardrails",
            headers={"Authorization": f"Bearer {_admin_token()}"},
        )
        assert response.status_code == 403
        data = response.json()
        assert data["error"]["code"] == "ORG_SCOPING_NOT_AVAILABLE"

    def test_unauthenticated_gets_401(self, client: TestClient) -> None:
        """Unauthenticated users get 401."""
        response = client.get("/api/v1/assistant/guardrails")
        assert response.status_code == 401
