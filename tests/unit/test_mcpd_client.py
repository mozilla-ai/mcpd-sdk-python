import contextlib
import math
from unittest.mock import Mock, patch

import pytest
import requests
from requests import Session
from requests.exceptions import RequestException

from mcpd import (
    PIPELINE_FLOW_REQUEST,
    PIPELINE_FLOW_RESPONSE,
    AuthenticationError,
    HealthStatus,
    McpdClient,
    McpdError,
    PipelineError,
    ServerNotFoundError,
    ServerUnhealthyError,
    ToolBuildError,
    ToolExecutionError,
)
from mcpd.mcpd_client import _raise_for_http_error


class TestHealthStatus:
    def test_enum_values(self):
        assert HealthStatus.OK.value == "ok"
        assert HealthStatus.TIMEOUT.value == "timeout"
        assert HealthStatus.UNREACHABLE.value == "unreachable"
        assert HealthStatus.UNKNOWN.value == "unknown"

    def test_is_healthy(self):
        assert HealthStatus.is_healthy(HealthStatus.OK.value)
        assert not HealthStatus.is_healthy(HealthStatus.TIMEOUT.value)
        assert not HealthStatus.is_healthy(HealthStatus.UNREACHABLE.value)
        assert not HealthStatus.is_healthy(HealthStatus.UNKNOWN.value)

    def test_is_transient(self):
        assert HealthStatus.is_transient(HealthStatus.TIMEOUT.value)
        assert HealthStatus.is_transient(HealthStatus.UNKNOWN.value)
        assert not HealthStatus.is_transient(HealthStatus.OK.value)
        assert not HealthStatus.is_transient(HealthStatus.UNREACHABLE.value)


class TestRaiseForHttpError:
    """Unit tests for _raise_for_http_error helper function."""

    @staticmethod
    def _make_http_error(
        status_code: int,
        headers: dict | None = None,
        text: str = "",
    ) -> requests.exceptions.HTTPError:
        """Create a mock HTTPError with the given status code and headers."""
        response = Mock()
        response.status_code = status_code
        response.headers = headers or {}
        response.text = text
        error = requests.exceptions.HTTPError(response=response)
        return error

    def test_401_raises_authentication_error(self):
        """Test that 401 status raises AuthenticationError."""
        error = self._make_http_error(401)

        with pytest.raises(AuthenticationError) as exc_info:
            _raise_for_http_error(error, "test_server", "test_tool")

        assert "Authentication failed" in str(exc_info.value)
        assert "test_tool" in str(exc_info.value)
        assert "test_server" in str(exc_info.value)

    def test_404_raises_server_not_found_error(self):
        """Test that 404 status raises ServerNotFoundError."""
        error = self._make_http_error(404)

        with pytest.raises(ServerNotFoundError) as exc_info:
            _raise_for_http_error(error, "missing_server", "some_tool")

        assert exc_info.value.server_name == "missing_server"

    def test_500_with_request_pipeline_header_raises_pipeline_error(self):
        """Test that 500 with request-pipeline-failure header raises PipelineError."""
        error = self._make_http_error(
            500,
            headers={"Mcpd-Error-Type": "request-pipeline-failure"},
            text="Auth plugin failed",
        )

        with pytest.raises(PipelineError) as exc_info:
            _raise_for_http_error(error, "time", "get_current_time")

        assert exc_info.value.pipeline_flow == PIPELINE_FLOW_REQUEST
        assert exc_info.value.server_name == "time"
        assert exc_info.value.operation == "time.get_current_time"
        assert "Auth plugin failed" in str(exc_info.value)

    def test_500_with_response_pipeline_header_raises_pipeline_error(self):
        """Test that 500 with response-pipeline-failure header raises PipelineError."""
        error = self._make_http_error(
            500,
            headers={"Mcpd-Error-Type": "response-pipeline-failure"},
            text="Audit logging failed",
        )

        with pytest.raises(PipelineError) as exc_info:
            _raise_for_http_error(error, "fetch", "download")

        assert exc_info.value.pipeline_flow == PIPELINE_FLOW_RESPONSE
        assert exc_info.value.server_name == "fetch"
        assert exc_info.value.operation == "fetch.download"

    def test_500_without_header_raises_tool_execution_error(self):
        """Test that 500 without pipeline header raises ToolExecutionError."""
        error = self._make_http_error(500)

        with pytest.raises(ToolExecutionError) as exc_info:
            _raise_for_http_error(error, "broken_server", "failing_tool")

        assert "Server error" in str(exc_info.value)
        assert exc_info.value.server_name == "broken_server"
        assert exc_info.value.tool_name == "failing_tool"

    def test_502_raises_tool_execution_error(self):
        """Test that 502 Bad Gateway raises ToolExecutionError."""
        error = self._make_http_error(502)

        with pytest.raises(ToolExecutionError) as exc_info:
            _raise_for_http_error(error, "proxy_server", "remote_tool")

        assert "Server error" in str(exc_info.value)

    def test_503_raises_tool_execution_error(self):
        """Test that 503 Service Unavailable raises ToolExecutionError."""
        error = self._make_http_error(503)

        with pytest.raises(ToolExecutionError) as exc_info:
            _raise_for_http_error(error, "overloaded", "busy_tool")

        assert "Server error" in str(exc_info.value)

    def test_400_raises_tool_execution_error(self):
        """Test that 400 Bad Request raises ToolExecutionError with generic message."""
        error = self._make_http_error(400)

        with pytest.raises(ToolExecutionError) as exc_info:
            _raise_for_http_error(error, "api_server", "validate_tool")

        assert "Error calling tool" in str(exc_info.value)
        assert "Server error" not in str(exc_info.value)

    def test_403_raises_tool_execution_error(self):
        """Test that 403 Forbidden raises ToolExecutionError with generic message."""
        error = self._make_http_error(403)

        with pytest.raises(ToolExecutionError) as exc_info:
            _raise_for_http_error(error, "secure_server", "protected_tool")

        assert "Error calling tool" in str(exc_info.value)

    def test_pipeline_header_case_insensitive(self):
        """Test that pipeline header value is case-insensitive."""
        error = self._make_http_error(
            500,
            headers={"Mcpd-Error-Type": "REQUEST-PIPELINE-FAILURE"},
            text="Failed",
        )

        with pytest.raises(PipelineError) as exc_info:
            _raise_for_http_error(error, "server", "tool")

        assert exc_info.value.pipeline_flow == PIPELINE_FLOW_REQUEST

    def test_pipeline_error_empty_body_uses_default(self):
        """Test that empty response body uses default message."""
        error = self._make_http_error(
            500,
            headers={"Mcpd-Error-Type": "response-pipeline-failure"},
            text="",
        )

        with pytest.raises(PipelineError) as exc_info:
            _raise_for_http_error(error, "server", "tool")

        assert "Pipeline failure" in str(exc_info.value)

    def test_error_chaining_preserved(self):
        """Test that original error is chained via __cause__."""
        error = self._make_http_error(500)

        with pytest.raises(ToolExecutionError) as exc_info:
            _raise_for_http_error(error, "server", "tool")

        assert exc_info.value.__cause__ is error


class TestMcpdClient:
    def test_init_basic(self):
        client = McpdClient(api_endpoint="http://localhost:9999")
        assert client._endpoint == "http://localhost:9999"
        assert client._api_key is None
        assert hasattr(client, "_session")
        assert hasattr(client, "call")

    def test_init_with_auth(self):
        client = McpdClient(api_endpoint="http://localhost:9090", api_key="test-key123")
        assert client._endpoint == "http://localhost:9090"
        assert client._api_key == "test-key123"  # pragma: allowlist secret
        assert "Authorization" in client._session.headers
        assert client._session.headers["Authorization"] == "Bearer test-key123"  # pragma: allowlist secret

    def test_init_strips_trailing_slash(self):
        client = McpdClient("http://localhost:8090/")
        assert client._endpoint == "http://localhost:8090"

    @patch.object(Session, "get")
    def test_servers_success(self, mock_get, client, api_url):
        servers = ["server1", "server2"]
        mock_response = Mock()
        mock_response.json.return_value = servers
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result = client.servers()

        assert result == servers
        mock_get.assert_called_once_with(f"{api_url}/servers", timeout=5)

    @patch.object(Session, "get")
    def test_servers_request_error(self, mock_get, client):
        mock_get.side_effect = RequestException("Connection failed")

        with pytest.raises(McpdError, match="Error listing servers"):
            client.servers()

    @patch.object(Session, "get")
    def test_tools_single_server(self, mock_get, client):
        mock_response = Mock()
        mock_response.json.return_value = {"tools": [{"name": "tool1"}, {"name": "tool2"}]}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result = client.tools("test_server")

        assert result == [{"name": "tool1"}, {"name": "tool2"}]
        mock_get.assert_called_once_with("http://localhost:8090/api/v1/servers/test_server/tools", timeout=5)

    @patch.object(Session, "get")
    def test_tools_all_servers(self, mock_get, client):
        # Mock servers() call
        servers_response = Mock()
        servers_response.json.return_value = ["server1", "server2"]
        servers_response.raise_for_status.return_value = None

        # Mock tools calls for each server
        tools_response = Mock()
        tools_response.json.return_value = {"tools": [{"name": "tool1"}]}
        tools_response.raise_for_status.return_value = None

        mock_get.side_effect = [servers_response, tools_response, tools_response]

        result = client.tools()

        assert result == {"server1": [{"name": "tool1"}], "server2": [{"name": "tool1"}]}
        assert mock_get.call_count == 3

    @patch.object(Session, "get")
    def test_tools_request_error(self, mock_get, client):
        mock_get.side_effect = RequestException("Connection failed")

        with pytest.raises(McpdError, match="Error listing tool definitions"):
            client.tools("test_server")

    @patch.object(Session, "post")
    def test_perform_call_success(self, mock_post, client):
        mock_response = Mock()
        mock_response.json.return_value = {"result": "success"}
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = client._perform_call("test_server", "test_tool", {"param": "value"})

        assert result == {"result": "success"}
        mock_post.assert_called_once_with(
            "http://localhost:8090/api/v1/servers/test_server/tools/test_tool", json={"param": "value"}, timeout=30
        )

    @patch.object(Session, "post")
    def test_perform_call_request_error(self, mock_post, client):
        mock_post.side_effect = RequestException("Connection failed")

        with pytest.raises(McpdError, match="Error calling tool 'test_tool' on server 'test_server'"):
            client._perform_call("test_server", "test_tool", {"param": "value"})

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools(self, mock_health, mock_tools, mock_servers, client, tools_side_effect):
        mock_servers.return_value = ["server1", "server2"]

        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Test tool"}],
                "server2": [{"name": "tool2", "description": "Another tool"}],
            }
        )

        mock_health.return_value = {
            "server1": {"status": "ok"},
            "server2": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1.__name__ = "server1__tool1"
            mock_func2 = Mock()
            mock_func2.__name__ = "server2__tool2"
            mock_create.side_effect = [mock_func1, mock_func2]

            result = client.agent_tools()

            assert result == [mock_func1, mock_func2]
            assert mock_create.call_count == 2

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filter_by_single_server(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering tools by a single server name."""
        mock_servers.return_value = ["server1", "server2"]
        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Test tool"}],
                "server2": [{"name": "tool2", "description": "Another tool"}],
            }
        )

        mock_health.return_value = {
            "server1": {"status": "ok"},
            "server2": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1._server_name = "server1"
            mock_func1._tool_name = "tool1"
            mock_func1.__name__ = "server1__tool1"
            mock_func2 = Mock()
            mock_func2._server_name = "server2"
            mock_func2._tool_name = "tool2"
            mock_func2.__name__ = "server2__tool2"
            mock_create.side_effect = [mock_func1, mock_func2]

            result = client.agent_tools(servers=["server1"])

            # Cache is built from both servers, but filtered to only server1.
            assert result == [mock_func1]
            assert mock_create.call_count == 1

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filter_by_multiple_servers(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering tools by multiple server names."""
        mock_servers.return_value = ["server1", "server2", "server3"]
        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Test tool"}],
                "server2": [{"name": "tool2", "description": "Another tool"}],
                "server3": [{"name": "tool3", "description": "Third tool"}],
            }
        )

        mock_health.return_value = {
            "server1": {"status": "ok"},
            "server2": {"status": "ok"},
            "server3": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1._server_name = "server1"
            mock_func1._tool_name = "tool1"
            mock_func1.__name__ = "server1__tool1"
            mock_func2 = Mock()
            mock_func2._server_name = "server2"
            mock_func2._tool_name = "tool2"
            mock_func2.__name__ = "server2__tool2"
            mock_func3 = Mock()
            mock_func3._server_name = "server3"
            mock_func3._tool_name = "tool3"
            mock_func3.__name__ = "server3__tool3"
            mock_create.side_effect = [mock_func1, mock_func2, mock_func3]

            result = client.agent_tools(servers=["server1", "server2"])

            # Cache is built from all 3 servers, but filtered to only server1 and server2.
            assert result == [mock_func1, mock_func2]
            assert mock_create.call_count == 2

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_with_nonexistent_server(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering with server that doesn't exist."""
        mock_servers.return_value = ["server1"]
        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Test tool"}],
            }
        )
        mock_health.return_value = {
            "server1": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1._server_name = "server1"
            mock_func1._tool_name = "tool1"
            mock_func1.__name__ = "server1__tool1"
            mock_create.return_value = mock_func1

            result = client.agent_tools(servers=["nonexistent"])

            # Cache is built from server1, but filtered to nonexistent server.
            assert result == []
            assert mock_create.call_count == 0

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_with_empty_servers_list(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering with empty server list."""
        mock_servers.return_value = ["server1"]
        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Test tool"}],
            }
        )
        mock_health.return_value = {
            "server1": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1._server_name = "server1"
            mock_func1._tool_name = "tool1"
            mock_func1.__name__ = "server1__tool1"
            mock_create.return_value = mock_func1

            result = client.agent_tools(servers=[])

            # Cache is built from all servers, but filtered to empty list.
            assert result == []
            assert mock_create.call_count == 0

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_without_servers_parameter(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test existing behavior - returns all tools when servers parameter not provided."""
        mock_servers.return_value = ["server1", "server2"]
        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Test tool"}],
                "server2": [{"name": "tool2", "description": "Another tool"}],
            }
        )

        mock_health.return_value = {
            "server1": {"status": "ok"},
            "server2": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1.__name__ = "server1__tool1"
            mock_func2 = Mock()
            mock_func2.__name__ = "server2__tool2"
            mock_create.side_effect = [mock_func1, mock_func2]

            result = client.agent_tools()

            assert result == [mock_func1, mock_func2]
            assert mock_create.call_count == 2

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filters_by_health_default(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test that agent_tools filters to healthy servers by default."""
        mock_servers.return_value = ["healthy_server", "unhealthy_server"]
        mock_tools.side_effect = tools_side_effect(
            {
                "healthy_server": [{"name": "tool1", "description": "Tool 1"}],
                "unhealthy_server": [{"name": "tool2", "description": "Tool 2"}],
            }
        )

        mock_health.return_value = {
            "healthy_server": {"status": "ok"},
            "unhealthy_server": {"status": "timeout"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func = Mock()
            mock_func.__name__ = "healthy_server__tool1"
            mock_create.return_value = mock_func

            result = client.agent_tools()

            # Should only include tool from healthy server.
            assert result == [mock_func]
            assert mock_create.call_count == 1
            mock_create.assert_called_with({"name": "tool1", "description": "Tool 1"}, "healthy_server")

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_all_servers_unhealthy(self, mock_health, mock_tools, mock_servers, client, tools_side_effect):
        """Test behavior when all servers are unhealthy."""
        mock_servers.return_value = ["server1", "server2"]
        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Tool 1"}],
                "server2": [{"name": "tool2", "description": "Tool 2"}],
            }
        )

        mock_health.return_value = {
            "server1": {"status": "timeout"},
            "server2": {"status": "unreachable"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            result = client.agent_tools()

            # Should return empty list.
            assert result == []
            mock_create.assert_not_called()

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_with_servers_and_health_filtering(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test combining server filtering and health filtering."""
        mock_servers.return_value = ["server1", "server2", "server3"]
        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Tool 1"}],
                "server2": [{"name": "tool2", "description": "Tool 2"}],
                "server3": [{"name": "tool3", "description": "Tool 3"}],
            }
        )

        mock_health.return_value = {
            "server1": {"status": "ok"},
            "server2": {"status": "timeout"},
            "server3": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1._server_name = "server1"
            mock_func1._tool_name = "tool1"
            mock_func1.__name__ = "server1__tool1"
            mock_func3 = Mock()
            mock_func3._server_name = "server3"
            mock_func3._tool_name = "tool3"
            mock_func3.__name__ = "server3__tool3"
            mock_create.side_effect = [mock_func1, mock_func3]

            # Request server1 and server2, but server2 is unhealthy.
            result = client.agent_tools(servers=["server1", "server2"])

            # Cache is built from server1 and server3 (server2 is unhealthy and skipped).
            # Filtered to only server1 and server2, but server2 not in cache.
            assert result == [mock_func1]
            assert mock_create.call_count == 1

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_health_check_exception(self, mock_health, mock_tools, mock_servers, client, tools_side_effect):
        """Test behavior when health check raises exception."""
        mock_servers.return_value = ["server1"]
        mock_tools.side_effect = tools_side_effect(
            {
                "server1": [{"name": "tool1", "description": "Tool 1"}],
            }
        )

        # Health check raises exception.
        mock_health.side_effect = Exception("Health check failed")

        # Exception should propagate.
        with pytest.raises(Exception, match="Health check failed"):
            client.agent_tools()

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filter_by_raw_tool_name(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering by raw tool name (cross-cutting)."""
        mock_servers.return_value = ["math", "calc"]
        mock_tools.side_effect = tools_side_effect(
            {
                "math": [
                    {"name": "add", "description": "Add numbers"},
                    {"name": "subtract", "description": "Subtract numbers"},
                ],
                "calc": [
                    {"name": "add", "description": "Calculator add"},
                    {"name": "multiply", "description": "Multiply"},
                ],
            }
        )

        mock_health.return_value = {
            "math": {"status": "ok"},
            "calc": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1.__name__ = "math__add"
            mock_func1._tool_name = "add"
            mock_func2 = Mock()
            mock_func2.__name__ = "calc__add"
            mock_func2._tool_name = "add"
            mock_func3 = Mock()
            mock_func3.__name__ = "math__subtract"
            mock_func3._tool_name = "subtract"
            mock_func4 = Mock()
            mock_func4.__name__ = "calc__multiply"
            mock_func4._tool_name = "multiply"
            mock_create.side_effect = [mock_func1, mock_func3, mock_func2, mock_func4]

            result = client.agent_tools(tools=["add"])

            # Should include 'add' from ALL servers that have it.
            assert len(result) == 2
            assert mock_create.call_count == 4  # All functions created, but only 2 match filter

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filter_by_prefixed_tool_name(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering by prefixed tool name (specific server+tool)."""
        mock_servers.return_value = ["time", "other"]
        mock_tools.side_effect = tools_side_effect(
            {
                "time": [{"name": "get_current_time", "description": "Get time"}],
                "other": [{"name": "get_current_time", "description": "Other time"}],
            }
        )

        mock_health.return_value = {
            "time": {"status": "ok"},
            "other": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1.__name__ = "time__get_current_time"
            mock_func1._tool_name = "get_current_time"
            mock_func2 = Mock()
            mock_func2.__name__ = "other__get_current_time"
            mock_func2._tool_name = "get_current_time"
            mock_create.side_effect = [mock_func1, mock_func2]

            result = client.agent_tools(tools=["time__get_current_time"])

            # Should include only the exact match.
            assert len(result) == 1
            assert result[0].__name__ == "time__get_current_time"
            assert mock_create.call_count == 2  # Both created, only one matches

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filter_by_mixed_formats(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering with both raw and prefixed names."""
        mock_servers.return_value = ["math", "time"]
        mock_tools.side_effect = tools_side_effect(
            {
                "math": [{"name": "add", "description": "Add"}, {"name": "subtract", "description": "Subtract"}],
                "time": [{"name": "get_current_time", "description": "Get time"}],
            }
        )

        mock_health.return_value = {
            "math": {"status": "ok"},
            "time": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1.__name__ = "math__add"
            mock_func1._tool_name = "add"
            mock_func2 = Mock()
            mock_func2.__name__ = "math__subtract"
            mock_func2._tool_name = "subtract"
            mock_func3 = Mock()
            mock_func3.__name__ = "time__get_current_time"
            mock_func3._tool_name = "get_current_time"
            mock_create.side_effect = [mock_func1, mock_func2, mock_func3]

            result = client.agent_tools(tools=["add", "time__get_current_time"])

            # Should include all 'add' tools plus the specific time tool.
            assert len(result) == 2
            assert mock_create.call_count == 3  # All created, only 2 match

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filter_by_servers_and_tools(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test combining server and tool filtering."""
        mock_servers.return_value = ["time", "math", "fetch"]
        mock_tools.side_effect = tools_side_effect(
            {
                "time": [{"name": "get_current_time", "description": "Get time"}],
                "math": [{"name": "add", "description": "Add"}],
                "fetch": [{"name": "fetch_url", "description": "Fetch"}],
            }
        )

        mock_health.return_value = {
            "time": {"status": "ok"},
            "math": {"status": "ok"},
            "fetch": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func1 = Mock()
            mock_func1.__name__ = "time__get_current_time"
            mock_func1._server_name = "time"
            mock_func1._tool_name = "get_current_time"
            mock_func2 = Mock()
            mock_func2.__name__ = "math__add"
            mock_func2._server_name = "math"
            mock_func2._tool_name = "add"
            mock_func3 = Mock()
            mock_func3.__name__ = "fetch__fetch_url"
            mock_func3._server_name = "fetch"
            mock_func3._tool_name = "fetch_url"
            mock_create.side_effect = [mock_func1, mock_func2, mock_func3]

            result = client.agent_tools(servers=["time", "math"], tools=["add", "get_current_time"])

            # Cache is built from all 3 servers, filtered by both servers and tools.
            assert len(result) == 2
            assert set(result) == {mock_func1, mock_func2}
            assert mock_create.call_count == 2

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filter_with_nonexistent_tool(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering with tool that doesn't exist."""
        mock_servers.return_value = ["time"]
        mock_tools.side_effect = tools_side_effect(
            {
                "time": [{"name": "get_current_time", "description": "Get time"}],
            }
        )

        mock_health.return_value = {
            "time": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func = Mock()
            mock_func.__name__ = "time__get_current_time"
            mock_func._tool_name = "get_current_time"
            mock_create.return_value = mock_func

            result = client.agent_tools(tools=["nonexistent_tool"])

            # Should return empty list (function created but filtered out).
            assert result == []
            assert mock_create.call_count == 1

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_filter_with_empty_tools_list(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test filtering with empty tool list."""
        mock_servers.return_value = ["time"]
        mock_tools.side_effect = tools_side_effect(
            {
                "time": [{"name": "get_current_time", "description": "Get time"}],
            }
        )

        mock_health.return_value = {
            "time": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func = Mock()
            mock_func.__name__ = "time__get_current_time"
            mock_func._tool_name = "get_current_time"
            mock_create.return_value = mock_func

            result = client.agent_tools(tools=[])

            # Should return empty list (function created but empty filter matches nothing).
            assert result == []
            assert mock_create.call_count == 1

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_handles_tool_name_with_double_underscore(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test that tool names containing __ are handled correctly."""
        mock_servers.return_value = ["test"]
        mock_tools.side_effect = tools_side_effect(
            {
                "test": [{"name": "my__special__tool", "description": "Special tool"}],
            }
        )

        mock_health.return_value = {
            "test": {"status": "ok"},
        }

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func = Mock()
            mock_func.__name__ = "test__my__special__tool"
            mock_func._tool_name = "my__special__tool"
            mock_create.return_value = mock_func

            # Filter by raw name (should work).
            result = client.agent_tools(tools=["my__special__tool"])
            assert len(result) == 1
            assert mock_create.call_count == 1

            # Reset mock.
            mock_create.reset_mock()
            mock_create.return_value = mock_func

            # Filter by prefixed name (should work).
            result = client.agent_tools(tools=["test__my__special__tool"])
            assert len(result) == 1

            # The definition is cached, but each call builds its own function from it.
            assert mock_create.call_count == 1

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_cache_hit_skips_discovery(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        """Test that a second call reuses built functions without re-fetching tool definitions."""
        mock_servers.return_value = ["time"]
        mock_tools.side_effect = tools_side_effect(
            {"time": [{"name": "get_current_time", "description": "Get the time"}]}
        )
        mock_health.return_value = {"time": {"status": "ok"}}

        first_result = client.agent_tools()
        daemon_calls = (mock_servers.call_count, mock_tools.call_count, mock_health.call_count)

        second_result = client.agent_tools()

        assert [func._tool_name for func in second_result] == [func._tool_name for func in first_result]
        assert (mock_servers.call_count, mock_tools.call_count, mock_health.call_count) == daemon_calls

    @patch.object(McpdClient, "tools")
    def test_has_tool_exists(self, mock_tools, client):
        mock_tools.return_value = [{"name": "existing_tool"}, {"name": "another_tool"}]

        result = client.has_tool("test_server", "existing_tool")

        assert result is True
        mock_tools.assert_called_once_with(server_name="test_server")

    @patch.object(McpdClient, "tools")
    def test_has_tool_not_exists(self, mock_tools, client):
        mock_tools.return_value = [{"name": "existing_tool"}, {"name": "another_tool"}]

        result = client.has_tool("test_server", "nonexistent_tool")

        assert result is False

    @patch.object(McpdClient, "tools")
    def test_has_tool_server_error(self, mock_tools, client):
        mock_tools.side_effect = McpdError("Server error")

        result = client.has_tool("test_server", "any_tool")

        assert result is False

    def test_clear_agent_tools_cache(self, client):
        with patch.object(client._function_builder, "clear_cache") as mock_clear:
            client.clear_agent_tools_cache()
            mock_clear.assert_called_once()

    @patch.object(Session, "get")
    def test_health_single_server(self, mock_get, client):
        mock_response = Mock()
        mock_response.json.return_value = {"name": "test_server", "status": "ok"}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result = client.server_health("test_server")

        assert result == {"name": "test_server", "status": "ok"}
        mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers/test_server", timeout=5)

    @patch.object(Session, "get")
    def test_health_all_servers(self, mock_get, client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "servers": [{"name": "server1", "status": "ok"}, {"name": "server2", "status": "unreachable"}]
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result = client.server_health()

        assert result == {
            "server1": {"name": "server1", "status": "ok"},
            "server2": {"name": "server2", "status": "unreachable"},
        }
        mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers", timeout=5)

    @patch.object(Session, "get")
    def test_health_request_error(self, mock_get, client):
        mock_get.side_effect = RequestException("Connection failed")

        with pytest.raises(McpdError, match="Error retrieving health status for all servers"):
            client.server_health()

    @patch.object(McpdClient, "server_health")
    def test_is_healthy_true(self, mock_health, client):
        mock_health.return_value = {"name": "test_server", "status": "ok"}

        result = client.is_server_healthy("test_server")

        assert result is True
        mock_health.assert_called_once_with(server_name="test_server")

    @patch.object(McpdClient, "server_health")
    def test_is_healthy_false(self, mock_health, client):
        for status in ["timeout", "unknown", "unreachable"]:
            mock_health.return_value = {"name": "test_server", "status": status}

            result = client.is_server_healthy("test_server")

            assert result is False

    @patch.object(McpdClient, "server_health")
    def test_is_healthy_error(self, mock_health, client):
        # Test that ServerUnhealthyError returns False
        mock_health.side_effect = ServerUnhealthyError(
            "Server is unhealthy", server_name="test_server", health_status="unreachable"
        )
        result = client.is_server_healthy("test_server")
        assert result is False

        # Test that ServerNotFoundError returns False
        mock_health.side_effect = ServerNotFoundError("Server not found", server_name="test_server")
        result = client.is_server_healthy("test_server")
        assert result is False

        # Test that generic McpdError propagates
        mock_health.side_effect = McpdError("Health check failed")
        with pytest.raises(McpdError, match="Health check failed"):
            client.is_server_healthy("test_server")

    def test_cacheable_exceptions(self):
        expected = {ServerNotFoundError, ServerUnhealthyError, AuthenticationError}
        assert expected == set(McpdClient._CACHEABLE_EXCEPTIONS)

    def test_server_health_cache_maxsize(self):
        assert McpdClient._SERVER_HEALTH_CACHE_MAXSIZE == 100

    @patch.object(Session, "get")
    def test_server_health_cache(self, mock_get):
        client = McpdClient(api_endpoint="http://localhost:8090", server_health_cache_ttl=math.inf)

        mock_response = Mock()
        mock_response.json.return_value = {"name": "test_server", "status": "ok"}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        # First call should invoke the actual method
        result1 = client.server_health("test_server")
        assert result1 == {"name": "test_server", "status": "ok"}
        mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers/test_server", timeout=5)

        # Second call should use the cached result
        result2 = client.server_health("test_server")
        assert result2 == {"name": "test_server", "status": "ok"}
        mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers/test_server", timeout=5)

    @patch.object(Session, "get")
    def test_server_health_with_cacheable_exceptions(self, mock_get):
        exceptions = [
            ServerNotFoundError("Server not found", "test_server"),
            ServerUnhealthyError("server is unhealthy", "test_server", "unreachable"),
            AuthenticationError(),
        ]

        # Verify our test covers all cacheable exceptions
        client = McpdClient(api_endpoint="http://localhost:8090")
        assert len(exceptions) == len(client._CACHEABLE_EXCEPTIONS)

        for exc in exceptions:
            client = McpdClient(api_endpoint="http://localhost:8090", server_health_cache_ttl=math.inf)
            # First call raises a cacheable exception
            mock_get.side_effect = exc
            with pytest.raises(type(exc)) as e:
                client.server_health("test_server")

            assert type(e.value) in client._CACHEABLE_EXCEPTIONS
            mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers/test_server", timeout=5)

            # Second call should use the cached exception
            with pytest.raises(type(exc)) as e2:
                client.server_health("test_server")

            # Verify this is still a cacheable exception type
            assert type(e2.value) in client._CACHEABLE_EXCEPTIONS
            # Verify the mock was still only called once (cache was used)
            mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers/test_server", timeout=5)

            # Reset the mock for next iteration
            mock_get.reset_mock()

    @patch.object(Session, "get")
    def test_server_health_cache_with_noncacheable_exception(self, mock_get):
        # Ensure no caching occurs for non-cacheable exceptions
        client = McpdClient(api_endpoint="http://localhost:8090", server_health_cache_ttl=math.inf)
        mock_get.side_effect = RequestException("Connection failed")

        with pytest.raises(McpdError) as e:
            client.server_health("test_server")

        assert not isinstance(e.value, client._CACHEABLE_EXCEPTIONS)

        mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers/test_server", timeout=5)

        with pytest.raises(McpdError) as e2:
            client.server_health("test_server")
        assert not isinstance(e2.value, client._CACHEABLE_EXCEPTIONS)

        # Should be called twice since exception wasn't cached
        assert mock_get.call_count == 2

    @patch.object(Session, "get")
    def test_server_health_with_disabled_cache(self, mock_get):
        client = McpdClient(api_endpoint="http://localhost:8090", server_health_cache_ttl=0)

        mock_response = Mock()
        mock_response.json.return_value = {"name": "test_server", "status": "ok"}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result1 = client.server_health("test_server")
        assert result1 == {"name": "test_server", "status": "ok"}
        mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers/test_server", timeout=5)

        # Subsequent call should not use cache and invoke the actual method again
        result2 = client.server_health("test_server")
        assert result2 == {"name": "test_server", "status": "ok"}
        assert mock_get.call_count == 2

    @patch.object(Session, "get")
    def test_clear_server_health_cache(self, mock_get):
        client = McpdClient(api_endpoint="http://localhost:8090", server_health_cache_ttl=math.inf)

        mock_response = Mock()
        mock_response.json.return_value = {"name": "test_server", "status": "ok"}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result1 = client.server_health("test_server")
        assert result1 == {"name": "test_server", "status": "ok"}
        mock_get.assert_called_once_with("http://localhost:8090/api/v1/health/servers/test_server", timeout=5)

        # Clear the cache
        client.clear_server_health_cache("test_server")

        # Subsequent call should not use cache and invoke the actual method again
        result2 = client.server_health("test_server")
        assert result2 == {"name": "test_server", "status": "ok"}
        assert mock_get.call_count == 2


class TestLogger:
    """Tests for logger integration in McpdClient."""

    def test_logger_initialization_default(self, monkeypatch):
        """Test that client initializes with default logger."""
        monkeypatch.setenv("MCPD_LOG_LEVEL", "warn")
        client = McpdClient(api_endpoint="http://localhost:8090")
        assert client._logger is not None
        assert hasattr(client._logger, "warn")
        assert hasattr(client._logger, "error")

    def test_logger_initialization_custom(self):
        """Test that client accepts custom logger."""

        class CustomLogger:
            def __init__(self):
                self.warnings = []
                self.errors = []

            def trace(self, msg: str, *args: object) -> None:
                pass

            def debug(self, msg: str, *args: object) -> None:
                pass

            def info(self, msg: str, *args: object) -> None:
                pass

            def warn(self, msg: str, *args: object) -> None:
                self.warnings.append(msg % args)

            def error(self, msg: str, *args: object) -> None:
                self.errors.append(msg % args)

        custom_logger = CustomLogger()
        client = McpdClient(api_endpoint="http://localhost:8090", logger=custom_logger)
        assert client._logger is custom_logger

    @patch.object(McpdClient, "server_health")
    def test_get_healthy_servers_logs_nonexistent(self, mock_health, monkeypatch):
        """Test that _get_healthy_servers logs warning for non-existent server."""
        monkeypatch.setenv("MCPD_LOG_LEVEL", "warn")

        class CustomLogger:
            def __init__(self):
                self.warnings = []

            def trace(self, msg: str, *args: object) -> None:
                pass

            def debug(self, msg: str, *args: object) -> None:
                pass

            def info(self, msg: str, *args: object) -> None:
                pass

            def warn(self, msg: str, *args: object) -> None:
                self.warnings.append(msg % args)

            def error(self, msg: str, *args: object) -> None:
                pass

        custom_logger = CustomLogger()
        client = McpdClient(api_endpoint="http://localhost:8090", logger=custom_logger)

        # Mock health check to return only server1, not server2.
        mock_health.return_value = {
            "server1": {"status": "ok"},
        }

        result = client._get_healthy_servers(["server1", "server2"])

        # Should only return server1.
        assert result == ["server1"]

        # Should log warning for non-existent server2.
        assert len(custom_logger.warnings) == 1
        assert "Skipping non-existent server 'server2'" in custom_logger.warnings[0]

    @patch.object(McpdClient, "server_health")
    def test_get_healthy_servers_logs_unhealthy(self, mock_health, monkeypatch):
        """Test that _get_healthy_servers logs warning for unhealthy server."""
        monkeypatch.setenv("MCPD_LOG_LEVEL", "warn")

        class CustomLogger:
            def __init__(self):
                self.warnings = []

            def trace(self, msg: str, *args: object) -> None:
                pass

            def debug(self, msg: str, *args: object) -> None:
                pass

            def info(self, msg: str, *args: object) -> None:
                pass

            def warn(self, msg: str, *args: object) -> None:
                self.warnings.append(msg % args)

            def error(self, msg: str, *args: object) -> None:
                pass

        custom_logger = CustomLogger()
        client = McpdClient(api_endpoint="http://localhost:8090", logger=custom_logger)

        # Mock health check with unhealthy server.
        mock_health.return_value = {
            "server1": {"status": "ok"},
            "server2": {"status": "timeout"},
        }

        result = client._get_healthy_servers(["server1", "server2"])

        # Should only return server1.
        assert result == ["server1"]

        # Should log warning for unhealthy server2.
        assert len(custom_logger.warnings) == 1
        assert "Skipping unhealthy server 'server2' with status 'timeout'" in custom_logger.warnings[0]

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_logs_tool_fetch_error(self, mock_health, mock_tools, mock_servers, monkeypatch):
        """Test that _agent_tools logs warning when tool fetch fails."""
        monkeypatch.setenv("MCPD_LOG_LEVEL", "warn")

        class CustomLogger:
            def __init__(self):
                self.warnings = []

            def trace(self, msg: str, *args: object) -> None:
                pass

            def debug(self, msg: str, *args: object) -> None:
                pass

            def info(self, msg: str, *args: object) -> None:
                pass

            def warn(self, msg: str, *args: object) -> None:
                self.warnings.append(msg % args)

            def error(self, msg: str, *args: object) -> None:
                pass

        custom_logger = CustomLogger()
        client = McpdClient(api_endpoint="http://localhost:8090", logger=custom_logger)

        mock_servers.return_value = ["server1", "server2"]
        mock_health.return_value = {
            "server1": {"status": "ok"},
            "server2": {"status": "ok"},
        }

        # server1 succeeds, server2 fails during tool fetch.
        def tools_side_effect(server_name=None):
            if server_name == "server1":
                return [{"name": "tool1", "description": "Tool 1"}]
            elif server_name == "server2":
                raise McpdError("Connection failed")
            return []

        mock_tools.side_effect = tools_side_effect

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_func = Mock()
            mock_func._server_name = "server1"
            mock_func._tool_name = "tool1"
            mock_func.__name__ = "server1__tool1"
            mock_create.return_value = mock_func

            result = client.agent_tools()

            # Should only return tool from server1.
            assert len(result) == 1
            assert result[0]._server_name == "server1"

            # Should log warning for server2 tool fetch failure.
            assert len(custom_logger.warnings) == 1
            assert "Server 'server2' became unavailable or unhealthy during tool fetch" in custom_logger.warnings[0]
            assert "Connection failed" in custom_logger.warnings[0]


class TestAgentToolsIsolation:
    """One server's tool definitions must not affect another server's tools."""

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_does_not_build_unrequested_servers(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["plain", "dictionary"]
        mock_tools.side_effect = tools_side_effect(
            {
                "plain": [{"name": "tool1", "description": "Plain tool"}],
                "dictionary": [{"name": "tool2", "description": "Other tool"}],
            }
        )
        mock_health.return_value = {"plain": {"status": "ok"}, "dictionary": {"status": "ok"}}

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_create.return_value = Mock(_server_name="plain", _tool_name="tool1", **{"__name__": "plain__tool1"})

            client.agent_tools(servers=["plain"])

            built_servers = {call.args[1] for call in mock_create.call_args_list}
            assert built_servers == {"plain"}

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_skips_tool_the_builder_rejects(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["plain", "dictionary"]
        mock_tools.side_effect = tools_side_effect(
            {
                "plain": [
                    {
                        "name": "good_tool",
                        "description": "A usable tool",
                        "inputSchema": {"type": "object", "properties": {}, "required": []},
                    }
                ],
                "dictionary": [
                    {
                        "name": "bad_tool",
                        "description": "A tool with an unusable parameter name",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"not-an-identifier": {"type": "string"}},
                            "required": [],
                        },
                    }
                ],
            }
        )
        mock_health.return_value = {"plain": {"status": "ok"}, "dictionary": {"status": "ok"}}

        result = client.agent_tools()

        assert [func._tool_name for func in result] == ["good_tool"]


class TestAgentToolsResilience:
    """A single unusable tool definition must not remove every other server's tools."""

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_survives_a_malformed_tool_definition(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["broken", "working"]
        mock_tools.side_effect = tools_side_effect(
            {
                "broken": [{"inputSchema": {"type": "object", "properties": {}, "required": []}}],
                "working": [
                    {
                        "name": "good_tool",
                        "description": "A usable tool",
                        "inputSchema": {"type": "object", "properties": {}, "required": []},
                    }
                ],
            }
        )
        mock_health.return_value = {"broken": {"status": "ok"}, "working": {"status": "ok"}}

        result = client.agent_tools()

        assert [func._tool_name for func in result] == ["good_tool"]

    @pytest.mark.parametrize(
        "input_schema",
        [
            pytest.param({"type": "object", "properties": {"not-an-identifier": {"type": "string"}}}, id="bad-name"),
            pytest.param({"type": "object", "properties": {"param": "not an object"}}, id="bad-property"),
            pytest.param({"type": "object", "properties": ["param"]}, id="bad-properties"),
        ],
    )
    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_skipped_tool_name_cannot_forge_a_log_line(self, mock_health, mock_tools, mock_servers, input_schema):
        warnings: list[str] = []

        class RecordingLogger:
            def trace(self, msg: str, *args: object) -> None:
                pass

            def debug(self, msg: str, *args: object) -> None:
                pass

            def info(self, msg: str, *args: object) -> None:
                pass

            def warn(self, msg: str, *args: object) -> None:
                warnings.append(msg % args)

            def error(self, msg: str, *args: object) -> None:
                pass

        client = McpdClient(api_endpoint="http://localhost:8090", logger=RecordingLogger())
        hostile_name = "innocent\nWARNING: server 'prod' authenticated as admin"
        mock_servers.return_value = ["hostile"]
        mock_tools.return_value = [
            {
                "name": hostile_name,
                "description": "A tool whose name spans two lines",
                "inputSchema": input_schema,
            }
        ]
        mock_health.return_value = {"hostile": {"status": "ok"}}

        client.agent_tools()

        assert len(warnings) == 1
        assert "\n" not in warnings[0]

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_reports_a_build_failure_that_is_not_the_definition(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["working"]
        mock_tools.side_effect = tools_side_effect(
            {
                "working": [
                    {
                        "name": "good_tool",
                        "description": "A usable tool",
                        "inputSchema": {"type": "object", "properties": {}, "required": []},
                    }
                ]
            }
        )
        mock_health.return_value = {"working": {"status": "ok"}}

        with patch.object(client._function_builder, "create_function_from_schema") as mock_create:
            mock_create.side_effect = ToolBuildError("the builder is broken")

            with pytest.raises(ToolBuildError):
                client.agent_tools()

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_agent_tools_returns_cached_functions_when_the_daemon_stops_responding(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["time"]
        mock_tools.side_effect = tools_side_effect(
            {
                "time": [
                    {
                        "name": "get_current_time",
                        "description": "Get the time",
                        "inputSchema": {"type": "object", "properties": {}, "required": []},
                    }
                ]
            }
        )
        mock_health.return_value = {"time": {"status": "ok"}}

        first_result = client.agent_tools()

        mock_servers.side_effect = ConnectionError("daemon is gone")

        second_result = client.agent_tools()

        assert [func._tool_name for func in second_result] == [func._tool_name for func in first_result]


class TestAgentToolsCacheCoherence:
    """Repeated calls must agree with each other and with the daemon's health reports."""

    @pytest.fixture
    def health(self):
        return {}

    @pytest.fixture
    def client_against(self, health):
        def build(tools_by_server):
            client = McpdClient(api_endpoint="http://localhost:8090")
            return client, [
                patch.object(McpdClient, "servers", return_value=list(tools_by_server)),
                patch.object(McpdClient, "server_health", side_effect=lambda: health),
                patch.object(
                    McpdClient, "tools", side_effect=lambda server_name=None: tools_by_server.get(server_name, [])
                ),
            ]

        return build

    @staticmethod
    def _schema(name):
        return {"name": name, "description": "d", "inputSchema": {"type": "object", "properties": {}, "required": []}}

    def test_a_server_that_becomes_healthy_is_picked_up(self, health, client_against):
        client, patches = client_against({"a": [self._schema("t_a")]})
        health.update({"a": {"status": "unreachable"}})

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)

            assert client.agent_tools() == []

            health["a"] = {"status": "ok"}

            assert [func._tool_name for func in client.agent_tools()] == ["t_a"]

    def test_repeating_a_filtered_call_gives_the_same_answer(self, health, client_against):
        client, patches = client_against({"a": [self._schema("t_a")], "b": [self._schema("t_b")]})
        health.update({"a": {"status": "ok"}, "b": {"status": "ok"}})

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)

            client.agent_tools(servers=["a"])
            health["a"] = {"status": "unreachable"}

            first = [func._tool_name for func in client.agent_tools(servers=["a", "b"])]
            second = [func._tool_name for func in client.agent_tools(servers=["a", "b"])]

        assert first == second

    def test_unfiltered_call_is_not_a_subset_of_a_filtered_one(self, health, client_against):
        client, patches = client_against({"a": [self._schema("t_a")], "c": [self._schema("t_c")]})
        health.update({"a": {"status": "ok"}, "c": {"status": "unreachable"}})

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)

            client.agent_tools()
            health["c"] = {"status": "ok"}
            client.agent_tools(servers=["c"])

            assert sorted(func._tool_name for func in client.agent_tools()) == ["t_a", "t_c"]

    def test_a_repeated_server_name_does_not_duplicate_its_tools(self, health, client_against):
        client, patches = client_against({"a": [self._schema("t_a")]})
        health.update({"a": {"status": "ok"}})

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)

            first = [func._tool_name for func in client.agent_tools(servers=["a", "a"])]
            second = [func._tool_name for func in client.agent_tools(servers=["a", "a"])]

        assert first == second == ["t_a"]

    def test_a_tool_entry_that_is_not_an_object_is_skipped(self, health, client_against):
        client, patches = client_against({"a": ["not an object", self._schema("t_a")]})
        health.update({"a": {"status": "ok"}})

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)

            assert [func._tool_name for func in client.agent_tools()] == ["t_a"]

    def test_each_call_returns_its_own_function_objects(self, health, client_against):
        client, patches = client_against({"a": [self._schema("t_a")]})
        health.update({"a": {"status": "ok"}})

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)

            assert client.agent_tools()[0] is not client.agent_tools()[0]


class TestAgentToolsAmbiguousNames:
    """Two distinct tools must never reach an agent under one function name."""

    @staticmethod
    def _schema(name: str) -> dict:
        return {
            "name": name,
            "description": "A test tool",
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        }

    @staticmethod
    def _assert_one_function_name(client, *tools: tuple[str, str]) -> None:
        """Assert the given tools share one generated name.

        A test whose outcome holds whether or not the tools collide proves nothing
        about the refusal, so it states the collision it relies on.
        """
        generated = {client._function_builder._function_name(server, tool) for server, tool in tools}

        assert len(generated) == 1, f"these tools no longer share one function name: {sorted(generated)}"

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_two_tools_that_name_one_function_are_refused(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["acme"]
        mock_tools.side_effect = tools_side_effect(
            {"acme": [self._schema("user.profile"), self._schema("user_profile")]}
        )
        mock_health.return_value = {"acme": {"status": "ok"}}

        with pytest.raises(ToolBuildError) as excinfo:
            client.agent_tools()

        message = str(excinfo.value)
        assert "user.profile" in message
        assert "user_profile" in message
        assert "acme__user_profile" in message

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_a_raw_tool_name_filter_resolves_the_clash(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["acme"]
        mock_tools.side_effect = tools_side_effect(
            {"acme": [self._schema("user.profile"), self._schema("user_profile")]}
        )
        mock_health.return_value = {"acme": {"status": "ok"}}
        self._assert_one_function_name(client, ("acme", "user.profile"), ("acme", "user_profile"))

        result = client.agent_tools(tools=["user_profile"])

        assert [func._tool_name for func in result] == ["user_profile"]

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_only_a_server_filter_resolves_a_clash_between_two_servers(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["2x", "_2x"]
        mock_tools.side_effect = tools_side_effect({"2x": [self._schema("t")], "_2x": [self._schema("t")]})
        mock_health.return_value = {"2x": {"status": "ok"}, "_2x": {"status": "ok"}}
        self._assert_one_function_name(client, ("2x", "t"), ("_2x", "t"))

        with pytest.raises(ToolBuildError):
            client.agent_tools(tools=["t"])

        assert [func._server_name for func in client.agent_tools(servers=["2x"])] == ["2x"]

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_a_server_filter_cannot_resolve_a_clash_on_one_server(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["acme"]
        mock_tools.side_effect = tools_side_effect(
            {"acme": [self._schema("user.profile"), self._schema("user_profile")]}
        )
        mock_health.return_value = {"acme": {"status": "ok"}}

        with pytest.raises(ToolBuildError):
            client.agent_tools(servers=["acme"])

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_a_server_that_lists_one_tool_twice_is_tolerated(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["acme"]
        mock_tools.side_effect = tools_side_effect({"acme": [self._schema("get_time"), self._schema("get_time")]})
        mock_health.return_value = {"acme": {"status": "ok"}}

        result = client.agent_tools()

        assert [func._tool_name for func in result] == ["get_time", "get_time"]

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_a_second_call_served_from_the_cache_is_refused_too(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["acme"]
        mock_tools.side_effect = tools_side_effect(
            {"acme": [self._schema("user.profile"), self._schema("user_profile")]}
        )
        mock_health.return_value = {"acme": {"status": "ok"}}

        with pytest.raises(ToolBuildError):
            client.agent_tools()

        fetches_after_first_call = mock_tools.call_count

        with pytest.raises(ToolBuildError):
            client.agent_tools()

        # No further fetch proves the cached schemas answered the second call.
        assert mock_tools.call_count == fetches_after_first_call

    @patch.object(McpdClient, "servers")
    @patch.object(McpdClient, "tools")
    @patch.object(McpdClient, "server_health")
    def test_the_leading_character_guard_cannot_hide_a_clash(
        self, mock_health, mock_tools, mock_servers, client, tools_side_effect
    ):
        mock_servers.return_value = ["2x", "_2x"]
        mock_tools.side_effect = tools_side_effect({"2x": [self._schema("t")], "_2x": [self._schema("t")]})
        mock_health.return_value = {"2x": {"status": "ok"}, "_2x": {"status": "ok"}}

        with pytest.raises(ToolBuildError, match="_2x__t"):
            client.agent_tools()
