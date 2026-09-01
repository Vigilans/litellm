import json
from typing import Any, Final

import httpx

import litellm
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    ResponseInputParam,
    ResponsesAPIResponse,
    ResponsesAPIStreamingResponse,
)
from litellm.types.responses.main import CustomToolCallOutputItem
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders


class DeepSeekResponsesAPIConfig(OpenAIResponsesAPIConfig):
    _CUSTOM_EXEC_FUNCTION_PARAMETERS: Final = {
        "type": "object",
        "properties": {"input": {"type": "string"}},
        "required": ["input"],
        "additionalProperties": False,
    }

    def __init__(self):
        super().__init__()
        self._custom_exec_enabled = False
        self._custom_exec_item_ids: set[str] = set()
        self._custom_exec_argument_buffers: dict[str, str] = {}
        self._custom_exec_emitted_inputs: dict[str, str] = {}

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.DEEPSEEK

    def get_complete_url(self, api_base: str | None, litellm_params: dict) -> str:
        base_url: Final = (api_base or get_secret_str("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/")
        root_url: Final = base_url.removesuffix("/responses").removesuffix("/v1").removesuffix("/beta")
        return f"{root_url}/responses"

    def validate_environment(
        self,
        headers: dict,
        model: str,
        litellm_params: GenericLiteLLMParams | None,
    ) -> dict:
        resolved_params: Final = litellm_params or GenericLiteLLMParams()
        api_key: Final = resolved_params.api_key or get_secret_str("DEEPSEEK_API_KEY") or litellm.api_key
        return {
            "Content-Type": "application/json",
            **headers,
            "Authorization": f"Bearer {api_key}",
        }

    @staticmethod
    def _is_custom_exec_tool(tool: object) -> bool:
        return isinstance(tool, dict) and tool.get("type") == "custom" and tool.get("name") == "exec"

    @classmethod
    def _lower_custom_exec_tool(cls, tool: dict[str, Any]) -> dict[str, Any]:
        lowered: Final[dict[str, Any]] = {
            "type": "function",
            "name": "exec",
            "parameters": cls._CUSTOM_EXEC_FUNCTION_PARAMETERS,
        }
        description: Final = tool.get("description")
        if isinstance(description, str):
            lowered["description"] = description
        return lowered

    @staticmethod
    def _lower_custom_exec_input(input: object) -> object:
        if not isinstance(input, list):
            return input

        exec_call_ids: Final = {
            item.get("call_id")
            for item in input
            if isinstance(item, dict) and item.get("type") == "custom_tool_call" and item.get("name") == "exec"
        }
        lowered_input: Final[list[object]] = []
        for item in input:
            if not isinstance(item, dict):
                lowered_input.append(item)
            elif item.get("type") == "custom_tool_call" and item.get("name") == "exec":
                lowered_input.append(
                    {
                        **{key: value for key, value in item.items() if key != "input"},
                        "type": "function_call",
                        "arguments": json.dumps(
                            {"input": item.get("input", "")},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    }
                )
            elif item.get("type") == "custom_tool_call_output" and item.get("call_id") in exec_call_ids:
                lowered_input.append({**item, "type": "function_call_output"})
            else:
                lowered_input.append(item)
        return lowered_input

    def transform_responses_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> dict:
        request: Final = super().transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        tools: Final = request.get("tools")
        self._custom_exec_enabled = isinstance(tools, list) and any(self._is_custom_exec_tool(tool) for tool in tools)
        if not self._custom_exec_enabled:
            return request

        request["tools"] = [
            self._lower_custom_exec_tool(tool) if self._is_custom_exec_tool(tool) else tool for tool in tools
        ]
        tool_choice: Final = request.get("tool_choice")
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "custom" and tool_choice.get("name") == "exec":
            request["tool_choice"] = {**tool_choice, "type": "function"}
        request["input"] = self._lower_custom_exec_input(request.get("input"))
        return request

    @staticmethod
    def _custom_exec_input_from_arguments(arguments: object) -> str | None:
        if arguments == "":
            return ""
        if not isinstance(arguments, str):
            return None
        try:
            parsed_arguments: Final = json.loads(arguments)
        except json.JSONDecodeError:
            return None
        input_value: Final = parsed_arguments.get("input") if isinstance(parsed_arguments, dict) else None
        return input_value if isinstance(input_value, str) else None

    @classmethod
    def _restore_custom_exec_item(cls, item: object) -> object:
        if not isinstance(item, dict) or item.get("type") != "function_call" or item.get("name") != "exec":
            return item
        input_value: Final = cls._custom_exec_input_from_arguments(item.get("arguments"))
        if input_value is None:
            return item
        return {
            **{key: value for key, value in item.items() if key != "arguments"},
            "type": "custom_tool_call",
            "input": input_value,
        }

    @classmethod
    def _restore_custom_exec_response_dict(cls, response: dict[str, Any]) -> dict[str, Any]:
        output: Final = response.get("output")
        if not isinstance(output, list):
            return response
        return {
            **response,
            "output": [cls._restore_custom_exec_item(item) for item in output],
        }

    def transform_response_api_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: Any,
    ) -> ResponsesAPIResponse:
        response: Final = super().transform_response_api_response(
            model=model,
            raw_response=raw_response,
            logging_obj=logging_obj,
        )
        if not self._custom_exec_enabled:
            return response

        restored_output: Final[list[Any]] = []
        for item in response.output:
            item_dict: Final = item if isinstance(item, dict) else item.model_dump(exclude_none=True)
            restored_item: Final = self._restore_custom_exec_item(item_dict)
            if restored_item is item_dict:
                restored_output.append(item)
            else:
                restored_output.append(CustomToolCallOutputItem.model_validate(restored_item))
        response.output = restored_output
        return response

    def transform_streaming_response(
        self,
        model: str,
        parsed_chunk: dict,
        logging_obj: Any,
    ) -> ResponsesAPIStreamingResponse | None:
        if not self._custom_exec_enabled:
            return super().transform_streaming_response(
                model=model,
                parsed_chunk=parsed_chunk,
                logging_obj=logging_obj,
            )

        event_type: Final = parsed_chunk.get("type")
        if event_type in {"response.output_item.added", "response.output_item.done"}:
            item: Final = parsed_chunk.get("item")
            restored_item: Final = self._restore_custom_exec_item(item)
            if restored_item is not item:
                parsed_chunk = {**parsed_chunk, "item": restored_item}
                item_id: Final = restored_item.get("id")
                if isinstance(item_id, str):
                    self._custom_exec_item_ids.add(item_id)

        elif event_type == "response.function_call_arguments.delta":
            item_id = parsed_chunk.get("item_id")
            if isinstance(item_id, str) and item_id in self._custom_exec_item_ids:
                arguments: Final = self._custom_exec_argument_buffers.get(item_id, "") + str(
                    parsed_chunk.get("delta", "")
                )
                self._custom_exec_argument_buffers[item_id] = arguments
                input_value: Final = self._custom_exec_input_from_arguments(arguments)
                if input_value is None:
                    return None
                emitted_input: Final = self._custom_exec_emitted_inputs.get(item_id, "")
                delta: Final = input_value.removeprefix(emitted_input)
                self._custom_exec_emitted_inputs[item_id] = input_value
                if not delta:
                    return None
                parsed_chunk = {
                    **parsed_chunk,
                    "type": "response.custom_tool_call_input.delta",
                    "delta": delta,
                }

        elif event_type == "response.function_call_arguments.done":
            item_id = parsed_chunk.get("item_id")
            if isinstance(item_id, str) and item_id in self._custom_exec_item_ids:
                input_value = self._custom_exec_input_from_arguments(parsed_chunk.get("arguments"))
                if input_value is not None:
                    parsed_chunk = {
                        **{key: value for key, value in parsed_chunk.items() if key != "arguments"},
                        "type": "response.custom_tool_call_input.done",
                        "input": input_value,
                    }

        response_body: Final = parsed_chunk.get("response")
        if isinstance(response_body, dict):
            parsed_chunk = {
                **parsed_chunk,
                "response": self._restore_custom_exec_response_dict(response_body),
            }

        return super().transform_streaming_response(
            model=model,
            parsed_chunk=parsed_chunk,
            logging_obj=logging_obj,
        )

    def supports_native_websocket(self) -> bool:
        return False

    def should_fake_stream(
        self,
        model: str | None,
        stream: bool | None,
        custom_llm_provider: str | None = None,
    ) -> bool:
        return False
