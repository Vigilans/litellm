import httpx
import pytest

import litellm
from litellm.llms.deepseek.responses.transformation import (
    DeepSeekResponsesAPIConfig,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager


class _TestLogger:
    @staticmethod
    def post_call(**kwargs):
        return None


def _config_with_custom_exec() -> DeepSeekResponsesAPIConfig:
    config = DeepSeekResponsesAPIConfig()
    config.transform_responses_api_request(
        model="deepseek-v4-flash",
        input="Run a command",
        response_api_optional_request_params={
            "tools": [
                {
                    "type": "custom",
                    "name": "exec",
                    "description": "Run Codex tool orchestration code.",
                }
            ]
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    return config


def test_deepseek_responses_config_is_registered_for_create_only():
    config = ProviderConfigManager.get_provider_responses_api_config(
        provider=LlmProviders.DEEPSEEK,
        model="deepseek/any-model",
    )

    assert config is not None
    assert config.__class__.__name__ == "DeepSeekResponsesAPIConfig"
    assert (
        ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.DEEPSEEK,
            model=None,
        )
        is None
    )


@pytest.mark.parametrize(
    "api_base",
    [
        None,
        "https://api.deepseek.com",
        "https://api.deepseek.com/v1",
        "https://api.deepseek.com/beta",
        "https://api.deepseek.com/responses",
    ],
)
def test_deepseek_responses_url_normalization(api_base: str | None):
    assert DeepSeekResponsesAPIConfig().get_complete_url(api_base=api_base, litellm_params={}) == (
        "https://api.deepseek.com/responses"
    )


def test_deepseek_responses_uses_deepseek_auth_and_http_streaming(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)

    config = DeepSeekResponsesAPIConfig()
    headers = config.validate_environment(
        headers={},
        model="deepseek/any-model",
        litellm_params=GenericLiteLLMParams(),
    )

    assert headers["Authorization"] == "Bearer deepseek-test-key"
    assert headers["Content-Type"] == "application/json"
    assert config.supports_native_websocket() is False


def test_deepseek_responses_uses_native_streaming_for_unregistered_models():
    assert (
        DeepSeekResponsesAPIConfig().should_fake_stream(
            model="deepseek/future-model",
            stream=True,
            custom_llm_provider="deepseek",
        )
        is False
    )


def test_deepseek_responses_lowers_custom_exec_request_and_history():
    config = DeepSeekResponsesAPIConfig()
    request = config.transform_responses_api_request(
        model="deepseek-v4-flash",
        input=[
            {
                "type": "custom_tool_call",
                "id": "item_exec",
                "call_id": "call_exec",
                "name": "exec",
                "input": "const result = await tools.exec_command({cmd: 'pwd'});",
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_exec",
                "output": "Process exited with code 0",
            },
        ],
        response_api_optional_request_params={
            "tool_choice": {"type": "custom", "name": "exec"},
            "tools": [
                {
                    "type": "custom",
                    "name": "exec",
                    "description": "Run Codex tool orchestration code.",
                    "format": {
                        "type": "grammar",
                        "syntax": "lark",
                        "definition": "start: /.+/",
                    },
                },
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a patch.",
                },
            ],
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert request["tools"] == [
        {
            "type": "function",
            "name": "exec",
            "description": "Run Codex tool orchestration code.",
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            },
        },
        {
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a patch.",
        },
    ]
    assert request["tool_choice"] == {"type": "function", "name": "exec"}
    assert request["input"] == [
        {
            "type": "function_call",
            "id": "item_exec",
            "call_id": "call_exec",
            "name": "exec",
            "arguments": '{"input":"const result = await tools.exec_command({cmd: \'pwd\'});"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_exec",
            "output": "Process exited with code 0",
        },
    ]


def test_deepseek_responses_restores_custom_exec_non_streaming_response():
    response = _config_with_custom_exec().transform_response_api_response(
        model="deepseek-v4-flash",
        raw_response=httpx.Response(
            status_code=200,
            json={
                "id": "resp_exec",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "deepseek-v4-flash",
                "output": [
                    {
                        "type": "function_call",
                        "id": "item_exec",
                        "call_id": "call_exec",
                        "name": "exec",
                        "arguments": '{"input":"await tools.exec_command({cmd: \'pwd\'});"}',
                        "status": "completed",
                    },
                    {
                        "type": "function_call",
                        "id": "item_wait",
                        "call_id": "call_wait",
                        "name": "wait",
                        "arguments": '{"cell_id":"1"}',
                        "status": "completed",
                    },
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
            request=httpx.Request("POST", "https://api.deepseek.com/responses"),
        ),
        logging_obj=_TestLogger(),
    )

    assert response.output[0].model_dump(exclude_none=True) == {
        "type": "custom_tool_call",
        "id": "item_exec",
        "call_id": "call_exec",
        "name": "exec",
        "input": "await tools.exec_command({cmd: 'pwd'});",
        "status": "completed",
    }
    assert response.output[1].type == "function_call"
    assert response.output[1].name == "wait"


def test_deepseek_responses_restores_custom_exec_stream_events():
    config = _config_with_custom_exec()

    added = config.transform_streaming_response(
        model="deepseek-v4-flash",
        parsed_chunk={
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "item_exec",
                "call_id": "call_exec",
                "name": "exec",
                "arguments": "",
                "status": "in_progress",
            },
        },
        logging_obj=_TestLogger(),
    )
    partial_delta = config.transform_streaming_response(
        model="deepseek-v4-flash",
        parsed_chunk={
            "type": "response.function_call_arguments.delta",
            "sequence_number": 2,
            "output_index": 0,
            "item_id": "item_exec",
            "delta": '{"input":"await tools.exec_command(',
        },
        logging_obj=_TestLogger(),
    )
    final_delta = config.transform_streaming_response(
        model="deepseek-v4-flash",
        parsed_chunk={
            "type": "response.function_call_arguments.delta",
            "sequence_number": 3,
            "output_index": 0,
            "item_id": "item_exec",
            "delta": "{cmd: 'pwd'});\"}",
        },
        logging_obj=_TestLogger(),
    )
    arguments_done = config.transform_streaming_response(
        model="deepseek-v4-flash",
        parsed_chunk={
            "type": "response.function_call_arguments.done",
            "sequence_number": 4,
            "output_index": 0,
            "item_id": "item_exec",
            "arguments": '{"input":"await tools.exec_command({cmd: \'pwd\'});"}',
        },
        logging_obj=_TestLogger(),
    )
    item_done = config.transform_streaming_response(
        model="deepseek-v4-flash",
        parsed_chunk={
            "type": "response.output_item.done",
            "sequence_number": 5,
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "item_exec",
                "call_id": "call_exec",
                "name": "exec",
                "arguments": '{"input":"await tools.exec_command({cmd: \'pwd\'});"}',
                "status": "completed",
            },
        },
        logging_obj=_TestLogger(),
    )
    completed = config.transform_streaming_response(
        model="deepseek-v4-flash",
        parsed_chunk={
            "type": "response.completed",
            "sequence_number": 6,
            "response": {
                "id": "resp_exec",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "deepseek-v4-flash",
                "output": [
                    {
                        "type": "function_call",
                        "id": "item_exec",
                        "call_id": "call_exec",
                        "name": "exec",
                        "arguments": '{"input":"await tools.exec_command({cmd: \'pwd\'});"}',
                        "status": "completed",
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        },
        logging_obj=_TestLogger(),
    )

    assert added.item.model_dump(exclude_none=True) == {
        "type": "custom_tool_call",
        "id": "item_exec",
        "call_id": "call_exec",
        "name": "exec",
        "input": "",
        "status": "in_progress",
    }
    assert partial_delta is None
    assert final_delta.type == "response.custom_tool_call_input.delta"
    assert final_delta.item_id == "item_exec"
    assert final_delta.delta == "await tools.exec_command({cmd: 'pwd'});"
    assert arguments_done.type == "response.custom_tool_call_input.done"
    assert arguments_done.item_id == "item_exec"
    assert arguments_done.input == "await tools.exec_command({cmd: 'pwd'});"
    assert item_done.item.type == "custom_tool_call"
    assert item_done.item.input == "await tools.exec_command({cmd: 'pwd'});"
    assert completed.response.output[0].type == "custom_tool_call"
    assert completed.response.output[0].input == "await tools.exec_command({cmd: 'pwd'});"
