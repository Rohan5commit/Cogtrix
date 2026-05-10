"""Tests for GET /api/v1/agents endpoints.

Coverage:
  - GET /api/v1/agents returns list of registered agents (list_agents route)
  - GET /api/v1/agents/{name} returns single agent by name (get_agent route)
  - 401 UNAUTHORIZED returned when no token provided
  - 404 NOT_FOUND returned for non-existent agent name
  - AgentOut schema fields match registry.AgentConfig
"""

from __future__ import annotations

import uuid

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from src.agent import registry as _reg  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.api.auth import create_access_token  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(engine):
    """Yield a TestClient with the async engine attached to app state."""
    import time
    from datetime import UTC, datetime

    # Create a fresh app with the test engine
    _app = create_app()

    from src.api.db import get_db

    async def _override_get_db():
        from sqlalchemy.ext.asyncio import async_sessionmaker

        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    _app.dependency_overrides[get_db] = _override_get_db
    # Initialize startup_time and started_at for uptime calculations
    _app.state.startup_time = time.monotonic()
    _app.state.started_at = datetime.now(UTC)
    try:
        yield TestClient(_app)
    finally:
        _app.dependency_overrides.clear()


@pytest.fixture(scope="module", autouse=True)
def _register_test_agent():
    """Register a test agent for agent-list and agent-get endpoint tests.

    The registry is module-scoped, so this runs once per test module.
    We clear and register a single test agent to ensure consistent test state.
    """
    from src.agent.registry import AgentConfig, clear, register

    clear()
    register(
        AgentConfig(
            name="test-agent",
            description="Test agent for API endpoint validation",
            system_prompt="You are a test agent.",
            tools_include=[],
            tools_exclude=[],
            model_alias="test-model",
            memory_mode="conversation",
            max_steps=10,
            temperature=0.7,
        )
    )


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------


def _admin_token() -> str:
    """Return a valid admin JWT for test requests."""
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


class TestListAgentsAuth:
    """Authentication tests for GET /api/v1/agents."""

    def test_unauthenticated_gets_401(self, client):
        """Requests without token should get 401 UNAUTHORIZED."""
        response = client.get("/api/v1/agents")
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "UNAUTHORIZED"

    def test_user_gets_200(self, client):
        """Regular users should get 200 OK (no role restriction)."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert isinstance(data, list)

    def test_admin_gets_200(self, client):
        """Admin users should get 200 OK."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_admin_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert isinstance(data, list)

    def test_superadmin_gets_200(self, client):
        """Superadmin users should get 200 OK."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_superadmin_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert isinstance(data, list)


class TestListAgentsResponse:
    """Response structure tests for GET /api/v1/agents."""

    def test_response_has_data_array(self, client):
        """Response must have data field containing list."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert isinstance(data, list)

    def test_each_item_has_required_fields(self, client):
        """Each agent item must have all required AgentOut fields."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert len(data) > 0, "No agents registered"
        for agent in data:
            assert "name" in agent, f"Missing 'name' in agent: {agent}"
            assert "description" in agent, f"Missing 'description' in agent: {agent}"
            assert "system_prompt" in agent, f"Missing 'system_prompt' in agent: {agent}"
            assert "tools_include" in agent, f"Missing 'tools_include' in agent: {agent}"
            assert "tools_exclude" in agent, f"Missing 'tools_exclude' in agent: {agent}"
            assert "model_alias" in agent, f"Missing 'model_alias' in agent: {agent}"
            assert "memory_mode" in agent, f"Missing 'memory_mode' in agent: {agent}"
            assert "max_steps" in agent, f"Missing 'max_steps' in agent: {agent}"
            assert "temperature" in agent, f"Missing 'temperature' in agent: {agent}"

    def test_tools_are_lists(self, client):
        """tools_include and tools_exclude must be lists."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert len(data) > 0, "No agents registered"
        for agent in data:
            assert isinstance(agent["tools_include"], list), f"tools_include not list: {agent}"
            assert isinstance(agent["tools_exclude"], list), f"tools_exclude not list: {agent}"

    def test_max_steps_is_integer(self, client):
        """max_steps must be an integer."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert len(data) > 0, "No agents registered"
        for agent in data:
            assert isinstance(agent["max_steps"], int), f"max_steps not int: {agent}"

    def test_temperature_is_float(self, client):
        """temperature must be a float."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert len(data) > 0, "No agents registered"
        for agent in data:
            assert isinstance(
                agent["temperature"], (int, float)
            ), f"temperature not numeric: {agent}"


class TestListAgentsContent:
    """Content verification tests for GET /api/v1/agents."""

    def test_agents_list_matches_registry(self, client):
        """Agents returned must match the registry list_agents()."""
        # Get agents from registry directly
        registry_agents = _reg.list_agents()

        # Get agents from API
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        api_agents = response.json()["data"]

        # Same count
        assert len(api_agents) == len(registry_agents)

        # All names present
        registry_names = {a.name for a in registry_agents}
        api_names = {a["name"] for a in api_agents}
        assert api_names == registry_names


class TestListAgentsSorting:
    """Sorting behavior tests for GET /api/v1/agents."""

    def test_agents_are_sorted_by_name(self, client):
        """Agents must be sorted alphabetically by name."""
        response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        names = [a["name"] for a in data]
        assert names == sorted(names)


class TestGetAgentAuth:
    """Authentication tests for GET /api/v1/agents/{name}."""

    def test_unauthenticated_gets_401(self, client):
        """Requests without token should get 401 UNAUTHORIZED."""
        response = client.get("/api/v1/agents/test-agent")
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "UNAUTHORIZED"

    def test_user_gets_200_for_existing(self, client):
        """Regular users should get 200 OK for existing agent."""
        # First get the list to find an existing agent name
        list_response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert list_response.status_code == 200
        data = list_response.json()["data"]
        assert len(data) > 0, "No agents registered — cannot test single-agent endpoint"
        agent_name = data[0]["name"]
        response = client.get(
            f"/api/v1/agents/{agent_name}",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200

    def test_user_gets_404_for_nonexistent(self, client):
        """Regular users should get 404 NOT_FOUND for non-existent agent."""
        response = client.get(
            "/api/v1/agents/nonexistent-agent-name-xyz",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 404
        error = response.json()["error"]
        assert error["code"] == "AGENT_NOT_FOUND"


class TestGetAgentResponse:
    """Response structure tests for GET /api/v1/agents/{name}."""

    def test_response_has_data_object(self, client):
        """Response must have data field containing object."""
        # First get the list to find an existing agent name
        list_response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert list_response.status_code == 200
        data = list_response.json()["data"]
        assert len(data) > 0, "No agents registered — cannot test single-agent endpoint"
        agent_name = data[0]["name"]

        response = client.get(
            f"/api/v1/agents/{agent_name}",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        agent = response.json()["data"]
        assert isinstance(agent, dict)

    def test_single_agent_has_required_fields(self, client):
        """Single agent response must have all required AgentOut fields."""
        # First get the list to find an existing agent name
        list_response = client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert list_response.status_code == 200
        data = list_response.json()["data"]
        assert len(data) > 0, "No agents registered — cannot test single-agent endpoint"
        agent_name = data[0]["name"]

        response = client.get(
            f"/api/v1/agents/{agent_name}",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 200
        agent = response.json()["data"]

        assert "name" in agent
        assert "description" in agent
        assert "system_prompt" in agent
        assert "tools_include" in agent
        assert "tools_exclude" in agent
        assert "model_alias" in agent
        assert "memory_mode" in agent
        assert "max_steps" in agent
        assert "temperature" in agent

    def test_not_found_error_has_correct_code(self, client):
        """404 response must have error.code = AGENT_NOT_FOUND."""
        response = client.get(
            "/api/v1/agents/nonexistent-agent-name-xyz",
            headers={"Authorization": f"Bearer {_user_token()}"},
        )
        assert response.status_code == 404
        error = response.json()["error"]
        assert error["code"] == "AGENT_NOT_FOUND"
        assert "message" in error


class TestAgentOutSchemaConsistency:
    """Schema consistency tests between registry and API."""

    def test_agent_out_fields_match_config_fields(self, client):
        """AgentOut fields must match AgentConfig dataclass fields."""

        from src.agent.registry import AgentConfig
        from src.api.schemas.agent import AgentOut

        # Get AgentOut model fields
        out_fields = set(AgentOut.model_fields.keys())

        # Get AgentConfig dataclass fields
        config_fields = {f.name for f in AgentConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]

        # Must be equal
        assert out_fields == config_fields
