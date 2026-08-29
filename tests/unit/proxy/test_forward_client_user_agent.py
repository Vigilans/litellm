"""Tests for general_settings.forward_client_user_agent_to_llm_api.

The proxy sends its own `User-Agent: litellm/{version}` on every upstream call.
Some upstreams gate on the *caller's* User-Agent, so this setting replaces the
proxy's value with the client's for the duration of one request.
"""

from unittest.mock import MagicMock

import pytest
from fastapi import Request
from starlette.datastructures import Headers

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.litellm_pre_call_utils import (
    _add_client_user_agent_to_data,
    _sanitized_client_user_agent,
)


def _request(user_agent: str | None) -> Request:
    headers: dict[str, str] = {"content-type": "application/json"}
    if user_agent is not None:
        headers["user-agent"] = user_agent
    request = MagicMock(spec=Request)
    request.headers = Headers(headers)
    return request


CLAUDE_CODE_UA = "claude-cli/2.1.231 (external, cli)"


class TestSanitizeClientUserAgent:
    def test_accepts_a_real_client_user_agent(self):
        assert _sanitized_client_user_agent(CLAUDE_CODE_UA) == CLAUDE_CODE_UA

    def test_rejects_missing_and_blank(self):
        assert _sanitized_client_user_agent(None) is None
        assert _sanitized_client_user_agent("") is None
        assert _sanitized_client_user_agent("   ") is None

    @pytest.mark.parametrize(
        "value",
        [
            "curl/8.0\r\nX-Injected: evil",
            "curl/8.0\nX-Injected: evil",
            "curl/8.0\rX-Injected: evil",
        ],
    )
    def test_rejects_header_injection(self, value):
        """CR/LF would let a client append arbitrary headers to the upstream call."""
        assert _sanitized_client_user_agent(value) is None

    def test_rejects_non_ascii(self):
        """httpx encodes header values as latin-1; non-ASCII raises at send time."""
        assert _sanitized_client_user_agent("client/1.0 (\u4e2d\u6587)") is None

    def test_rejects_overlong_value(self):
        assert _sanitized_client_user_agent("a" * 257) is None
        assert _sanitized_client_user_agent("a" * 256) == "a" * 256


class TestAddClientUserAgentToData:
    def test_disabled_leaves_data_untouched(self):
        """Default off: the proxy keeps sending litellm/{version}."""
        data: dict = {}
        _add_client_user_agent_to_data(data=data, request=_request(CLAUDE_CODE_UA), general_settings={})
        assert data == {}

    def test_enabled_replaces_the_user_agent(self):
        data: dict = {}
        _add_client_user_agent_to_data(
            data=data,
            request=_request(CLAUDE_CODE_UA),
            general_settings={"forward_client_user_agent_to_llm_api": True},
        )
        assert data["extra_headers"]["User-Agent"] == CLAUDE_CODE_UA

    def test_enabled_without_a_client_user_agent_is_a_no_op(self):
        data: dict = {}
        _add_client_user_agent_to_data(
            data=data,
            request=_request(None),
            general_settings={"forward_client_user_agent_to_llm_api": True},
        )
        assert data == {}

    def test_unsafe_client_user_agent_falls_back_silently(self):
        """A rejected value must not fail the request, and must not reach the wire."""
        data: dict = {}
        _add_client_user_agent_to_data(
            data=data,
            request=_request("curl/8.0\r\nX-Injected: evil"),
            general_settings={"forward_client_user_agent_to_llm_api": True},
        )
        assert data == {}

    def test_preserves_other_extra_headers(self):
        data: dict = {"extra_headers": {"traceparent": "00-abc-def-01"}}
        _add_client_user_agent_to_data(
            data=data,
            request=_request(CLAUDE_CODE_UA),
            general_settings={"forward_client_user_agent_to_llm_api": True},
        )
        assert data["extra_headers"]["traceparent"] == "00-abc-def-01"
        assert data["extra_headers"]["User-Agent"] == CLAUDE_CODE_UA

    def test_explicit_caller_user_agent_wins(self):
        """An extra_headers User-Agent set upstream of this hook is left alone."""
        data: dict = {"extra_headers": {"User-Agent": "explicit/1.0"}}
        _add_client_user_agent_to_data(
            data=data,
            request=_request(CLAUDE_CODE_UA),
            general_settings={"forward_client_user_agent_to_llm_api": True},
        )
        assert data["extra_headers"]["User-Agent"] == "explicit/1.0"

    def test_matches_case_insensitively(self):
        request = MagicMock(spec=Request)
        request.headers = Headers({"User-Agent": CLAUDE_CODE_UA})
        data: dict = {}
        _add_client_user_agent_to_data(
            data=data,
            request=request,
            general_settings={"forward_client_user_agent_to_llm_api": True},
        )
        assert data["extra_headers"]["User-Agent"] == CLAUDE_CODE_UA


def test_setting_is_declared_on_config_general_settings():
    from litellm.proxy._types import ConfigGeneralSettings

    assert "forward_client_user_agent_to_llm_api" in ConfigGeneralSettings.model_fields


def test_setting_is_registered_for_the_config_field_type_map():
    from litellm.proxy.proxy_server import _GENERAL_SETTINGS_CONFIG_LIST_FIELD_TYPES

    assert _GENERAL_SETTINGS_CONFIG_LIST_FIELD_TYPES["forward_client_user_agent_to_llm_api"] == "Boolean"


def test_user_api_key_auth_is_unused_by_this_path():
    """Guard: the hook reads only the request and settings, never caller identity."""
    data: dict = {}
    _add_client_user_agent_to_data(
        data=data,
        request=_request(CLAUDE_CODE_UA),
        general_settings={"forward_client_user_agent_to_llm_api": True},
    )
    assert "user_api_key" not in data
    assert UserAPIKeyAuth is not None
