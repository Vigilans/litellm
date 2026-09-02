"""
Tests for hosted_vllm native Anthropic Messages support.

vLLM serves /v1/messages itself, so an inbound Anthropic request for a
hosted_vllm model must reach that endpoint with its payload intact instead of
going through the Anthropic -> chat/completions bridge.
"""

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.hosted_vllm.messages.transformation import (
    HostedVLLMAnthropicMessagesConfig,
)
from litellm.utils import ProviderConfigManager

API_BASE = "https://vllm.test"
MESSAGES_URL = "https://vllm.test/v1/messages"


def _anthropic_response() -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "id": "msg_vllm_1",
            "type": "message",
            "role": "assistant",
            "model": "qwen3.8-27b",
            "content": [{"type": "text", "text": "hi there"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 2},
        },
        request=httpx.Request("POST", MESSAGES_URL),
    )


def test_hosted_vllm_provider_uses_native_anthropic_messages_config():
    config = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="qwen3.8-27b",
        provider=litellm.LlmProviders.HOSTED_VLLM,
    )

    assert isinstance(config, HostedVLLMAnthropicMessagesConfig)
    assert config.custom_llm_provider == "hosted_vllm"


@pytest.mark.asyncio
async def test_hosted_vllm_messages_posts_the_anthropic_payload_to_vllm():
    with (
        patch.object(AsyncHTTPHandler, "post", new_callable=AsyncMock) as mock_post,
        patch.object(litellm, "acompletion", new_callable=AsyncMock) as mock_acompletion,
    ):
        mock_post.return_value = _anthropic_response()

        response = await litellm.anthropic.messages.acreate(
            max_tokens=64,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hi",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            ],
            model="hosted_vllm/qwen3.8-27b",
            system="You are terse.",
            thinking={"type": "enabled", "budget_tokens": 1024},
            api_base=API_BASE,
        )

    mock_acompletion.assert_not_called()
    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["url"] == MESSAGES_URL

    request_body = json.loads(mock_post.call_args.kwargs["data"])
    assert request_body["model"] == "qwen3.8-27b"
    assert request_body["system"] == "You are terse."
    assert request_body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert request_body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert response["content"][0]["text"] == "hi there"


@pytest.mark.asyncio
async def test_hosted_vllm_messages_streams_native_anthropic_events():
    events = [
        'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_vllm_2", "type": "message", "role": "assistant", "model": "qwen3.8-27b", "content": [], "usage": {"input_tokens": 5, "output_tokens": 0}}}\n\n',
        'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}\n\n',
        'event: message_stop\ndata: {"type": "message_stop"}\n\n',
    ]

    async def aiter_bytes():
        for event in events:
            yield event.encode()

    streaming_response = httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", MESSAGES_URL),
    )
    streaming_response.aiter_bytes = aiter_bytes  # type: ignore[method-assign]

    with (
        patch.object(AsyncHTTPHandler, "post", new_callable=AsyncMock) as mock_post,
        patch.object(litellm, "acompletion", new_callable=AsyncMock) as mock_acompletion,
    ):
        mock_post.return_value = streaming_response

        stream = await litellm.anthropic.messages.acreate(
            max_tokens=64,
            messages=[{"role": "user", "content": "hi"}],
            model="hosted_vllm/qwen3.8-27b",
            api_base=API_BASE,
            stream=True,
        )
        collected = [chunk async for chunk in stream]

    mock_acompletion.assert_not_called()
    assert mock_post.call_args.kwargs["url"] == MESSAGES_URL
    assert mock_post.call_args.kwargs["stream"] is True
    assert b"".join(collected) == "".join(events).encode()


@pytest.mark.parametrize(
    "api_base",
    [API_BASE, "https://vllm.test/", "https://vllm.test/v1", MESSAGES_URL],
)
def test_hosted_vllm_messages_url_variants(api_base):
    config = HostedVLLMAnthropicMessagesConfig()

    assert (
        config.get_complete_url(
            api_base=api_base,
            api_key=None,
            model="qwen3.8-27b",
            optional_params={},
            litellm_params={},
        )
        == MESSAGES_URL
    )


def test_hosted_vllm_messages_requires_api_base():
    config = HostedVLLMAnthropicMessagesConfig()

    with pytest.raises(ValueError, match="api_base not set"):
        config.get_complete_url(
            api_base=None,
            api_key=None,
            model="qwen3.8-27b",
            optional_params={},
            litellm_params={},
        )


def test_hosted_vllm_messages_defaults_to_fake_api_key():
    config = HostedVLLMAnthropicMessagesConfig()

    headers, _ = config.validate_anthropic_messages_environment(
        headers={},
        model="qwen3.8-27b",
        messages=[],
        optional_params={},
        litellm_params={},
        api_base=API_BASE,
    )

    assert headers["authorization"] == "Bearer fake-api-key"
