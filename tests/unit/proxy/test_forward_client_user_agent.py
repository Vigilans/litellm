"""Tests for general_settings.forward_client_user_agent_to_llm_api.

The proxy sends its own `User-Agent: litellm/{version}` on every upstream call.
Some upstreams gate on the *caller's* User-Agent, so this setting replaces the
proxy's value with the client's for the duration of one request.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from fastapi import Request
from starlette.datastructures import Headers

import litellm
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


def _forwarding_wire_response(request: httpx.Request) -> httpx.Response:
    body: Final = json.loads(request.content)
    model: Final = body["model"]
    if request.url.path == "/embeddings":
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": model,
                "data": [{"object": "embedding", "index": 0, "embedding": [0.25, 0.75]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )
    if request.url.path == "/responses":
        part: Final = {"type": "output_text", "text": "OK", "annotations": []}
        item: Final = {
            "id": "msg_headers",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [part],
        }
        response: Final = {
            "id": "resp_headers",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": model,
            "output": [item],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        events: Final = (
            {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**item, "status": "in_progress", "content": []},
            },
            {
                "type": "response.output_text.delta",
                "item_id": item["id"],
                "output_index": 0,
                "content_index": 0,
                "delta": "OK",
            },
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": response},
        )
    elif request.url.path == "/v1/messages":
        response = {
            "id": "msg_headers",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        events = (
            {"type": "message_start", "message": {**response, "content": [], "stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "OK"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        )
    else:
        response = {
            "id": "chatcmpl_headers",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        events = (
            {
                **response,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}],
            },
            {
                **response,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        )
    if not body.get("stream"):
        return httpx.Response(200, json=response)
    payload: Final = "".join(
        (f"event: {event['type']}\n" if "type" in event else "") + f"data: {json.dumps(event)}\n\n" for event in events
    )
    return httpx.Response(200, text=payload, headers={"content-type": "text/event-stream"})


@pytest.fixture
def copilot_forwarding_wire(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[respx.MockRouter]:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.delenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", raising=False)
    (tmp_path / "api-key.json").write_text(
        json.dumps(
            {
                "token": "test-copilot-provider-token",
                "expires_at": 4102444800,
                "endpoints": {"api": "https://copilot.invalid"},
            }
        )
    )
    with respx.mock(assert_all_called=False) as wire:
        wire.post(url__regex=r"https://copilot\.invalid/(chat/completions|responses|v1/messages|embeddings)$").mock(
            side_effect=_forwarding_wire_response
        )
        yield wire


async def _call_forwarding_router(
    surface: str,
    model: str,
    mode: str | None,
    stream: bool,
    client_ua: str | None = CLAUDE_CODE_UA,
    enabled: bool = True,
    explicit_ua: str | None = None,
    provider: str = "github_copilot",
    api_base: str = "https://copilot.invalid",
) -> None:
    deployment_headers: Final = {
        "copilot-integration-id": "copilot-developer-cli",
        "editor-version": "copilot-cli/1.0",
        "editor-plugin-version": "copilot-cli/1.0",
        "user-agent": "deployment/1.0",
        "x-deployment-probe": "deployment-sentinel",
    }
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model,
                "litellm_params": {
                    "model": f"{provider}/{model}",
                    "api_key": "test-provider-token",
                    "api_base": api_base,
                    "extra_headers": deployment_headers,
                },
                "model_info": {"mode": mode} if mode else {},
            }
        ],
        num_retries=0,
    )
    data: Final = {
        "extra_headers": {"x-request-probe": "request-sentinel", **({"uSeR-aGeNt": explicit_ua} if explicit_ua else {})}
    }
    request: Final = _request(client_ua)
    request.headers = Headers(
        {
            **dict(request.headers),
            "authorization": "Bearer test-gateway-token",
            "x-litellm-api-key": "test-gateway-token",
        }
    )
    _add_client_user_agent_to_data(
        data=data,
        request=request,
        general_settings={"forward_client_user_agent_to_llm_api": enabled},
    )
    if surface == "chat":
        result = await router.acompletion(
            model=model, messages=[{"role": "user", "content": "Reply OK"}], max_tokens=32, stream=stream, **data
        )
    elif surface == "responses":
        result = await router.aresponses(model=model, input="Reply OK", max_output_tokens=32, stream=stream, **data)
    else:
        result = await router.anthropic_messages(
            model=model, messages=[{"role": "user", "content": "Reply OK"}], max_tokens=32, stream=stream, **data
        )
    if stream:
        chunks: Final = [chunk async for chunk in result]
        assert chunks
    assert result is not None
    assert deployment_headers["user-agent"] == "deployment/1.0"
    assert data["extra_headers"] == {
        "x-request-probe": "request-sentinel",
        **({"uSeR-aGeNt": explicit_ua} if explicit_ua else {}),
        **(
            {"User-Agent": _sanitized_client_user_agent(client_ua)}
            if enabled and not explicit_ua and _sanitized_client_user_agent(client_ua)
            else {}
        ),
    }


def _assert_forwarded_wire(
    wire: respx.MockRouter, expected_path: str, expected_ua: str, provider: str = "github_copilot"
) -> None:
    assert len(wire.calls) == 1
    request: Final = wire.calls[0].request
    assert request.url.path == expected_path
    assert request.headers.get_list("user-agent") == [expected_ua]
    assert request.headers["editor-version"] == "copilot-cli/1.0"
    assert request.headers["editor-plugin-version"] == "copilot-cli/1.0"
    assert request.headers["copilot-integration-id"] == "copilot-developer-cli"
    assert request.headers["x-deployment-probe"] == "deployment-sentinel"
    assert request.headers["x-request-probe"] == "request-sentinel"
    if provider == "anthropic":
        assert request.headers["x-api-key"] == "test-provider-token"
        assert "authorization" not in request.headers
    else:
        token: Final = "test-copilot-provider-token" if provider == "github_copilot" else "test-provider-token"
        assert request.headers.get_list("authorization") == [f"Bearer {token}"]
    assert "x-litellm-api-key" not in request.headers
    assert b"test-gateway-token" not in request.content


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("surface", "model", "mode", "expected_path"),
    [
        ("chat", "gpt-4.1", "chat", "/chat/completions"),
        ("responses", "gpt-4.1", "chat", "/chat/completions"),
        ("messages", "gpt-4.1", "chat", "/chat/completions"),
        ("responses", "gpt-5.3-codex", "responses", "/responses"),
        ("messages", "claude-sonnet-5", None, "/v1/messages"),
        ("responses", "claude-sonnet-5", None, "/v1/messages"),
    ],
)
async def test_forwarding_preserves_deployment_headers_on_wire(
    copilot_forwarding_wire: respx.MockRouter,
    local_model_cost_map,
    surface: str,
    model: str,
    mode: str | None,
    expected_path: str,
    stream: bool,
) -> None:
    await _call_forwarding_router(surface, model, mode, stream)
    _assert_forwarded_wire(copilot_forwarding_wire, expected_path, CLAUDE_CODE_UA)
    assert json.loads(copilot_forwarding_wire.calls[0].request.content).get("stream", False) is stream


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("surface", ["chat", "responses", "messages"])
async def test_forwarding_preserves_headers_on_experimental_chat_wire(
    copilot_forwarding_wire: respx.MockRouter,
    local_model_cost_map,
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
    stream: bool,
) -> None:
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", "True")
    await _call_forwarding_router(
        surface, "gpt-4.1", "chat", stream, api_base="https://copilot.invalid/chat/completions"
    )
    _assert_forwarded_wire(copilot_forwarding_wire, "/chat/completions", CLAUDE_CODE_UA)
    assert json.loads(copilot_forwarding_wire.calls[0].request.content).get("stream", False) is stream


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_ua", "enabled", "explicit_ua", "expected_ua"),
    [
        (CLAUDE_CODE_UA, False, None, "deployment/1.0"),
        (None, True, None, "deployment/1.0"),
        ("a" * 257, True, None, "deployment/1.0"),
        ("client/1.0\r\nInjected: header", True, None, "deployment/1.0"),
        (CLAUDE_CODE_UA, True, "explicit/1.0", "explicit/1.0"),
    ],
)
async def test_forwarding_wire_user_agent_precedence(
    copilot_forwarding_wire: respx.MockRouter,
    local_model_cost_map,
    client_ua: str | None,
    enabled: bool,
    explicit_ua: str | None,
    expected_ua: str,
) -> None:
    await _call_forwarding_router("messages", "claude-sonnet-5", None, False, client_ua, enabled, explicit_ua)
    _assert_forwarded_wire(copilot_forwarding_wire, "/v1/messages", expected_ua)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("surface", "provider", "model", "mode", "expected_path"),
    [
        ("chat", "openai", "gpt-4.1", "chat", "/chat/completions"),
        ("responses", "openai", "gpt-5.3-codex", "responses", "/responses"),
        ("messages", "anthropic", "claude-sonnet-5", None, "/v1/messages"),
        ("responses", "anthropic", "claude-sonnet-5", None, "/v1/messages"),
    ],
)
async def test_forwarding_preserves_other_provider_headers_on_wire(
    copilot_forwarding_wire: respx.MockRouter,
    local_model_cost_map,
    surface: str,
    provider: str,
    model: str,
    mode: str | None,
    expected_path: str,
    stream: bool,
) -> None:
    await _call_forwarding_router(surface, model, mode, stream, provider=provider)
    _assert_forwarded_wire(copilot_forwarding_wire, expected_path, CLAUDE_CODE_UA, provider)


@pytest.mark.asyncio
async def test_forwarding_keeps_concurrent_user_agents_separate(
    copilot_forwarding_wire: respx.MockRouter, local_model_cost_map
) -> None:
    await asyncio.gather(
        _call_forwarding_router("responses", "gpt-5.3-codex", "responses", False, client_ua="client-a/1.0"),
        _call_forwarding_router("responses", "gpt-5.3-codex", "responses", False, client_ua="client-b/1.0"),
    )
    assert len(copilot_forwarding_wire.calls) == 2
    assert sorted(call.request.headers.get_list("user-agent") for call in copilot_forwarding_wire.calls) == [
        ["client-a/1.0"],
        ["client-b/1.0"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["text-embedding-3-small", "text-embedding-ada-002"])
async def test_forwarding_keeps_copilot_embeddings_working(
    copilot_forwarding_wire: respx.MockRouter, local_model_cost_map, model: str
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model,
                "litellm_params": {"model": f"github_copilot/{model}"},
                "model_info": {"mode": "embedding"},
            }
        ],
        num_retries=0,
    )
    data: Final = {}
    _add_client_user_agent_to_data(
        data=data,
        request=_request(CLAUDE_CODE_UA),
        general_settings={"forward_client_user_agent_to_llm_api": True},
    )
    result: Final = await router.aembedding(model=model, input=["hello"], **data)
    assert result.data[0]["embedding"] == [0.25, 0.75]
    assert len(copilot_forwarding_wire.calls) == 1
    request: Final = copilot_forwarding_wire.calls[0].request
    assert request.url.path == "/embeddings"
    assert request.headers.get_list("authorization") == ["Bearer test-copilot-provider-token"]
