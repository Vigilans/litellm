import copy
import json
import os
from collections.abc import AsyncIterator, Collection, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast  # noqa: TID251  # spread dict loses the role literal without a cast

import httpx
from pydantic import TypeAdapter

from litellm._logging import WarningLogger, verbose_logger

from litellm.exceptions import AuthenticationError, InternalServerError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, merge_headers
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    _audio_or_image_in_message_content,
    convert_content_list_to_str,
    drop_tool_reference_parts_from_tool_messages,
    handle_messages_with_text_only_content_lists_as_str,
    hoist_images_from_tool_messages,
)
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    drop_non_python_regex_patterns,
    schema_has_node_matching,
    tool_with_sanitized_parameters,
)
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.openai.common_utils import decoded_json_object
from litellm.llms.openai.openai import OpenAIChatCompletionResponseIterator, OpenAIConfig
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolCallChunk
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ModelResponse, ModelResponseStream

from ..authenticator import get_authenticator, get_profile_name
from ..common_utils import (
    DEFAULT_GITHUB_COPILOT_API_BASE,
    GetAccessTokenError,
    get_copilot_default_headers,
    pin_session_authorization,
)
from ..per_user_auth import require_github_copilot_user_session
from ..usage import chat_usage_with_copilot_cache

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding

_DECODED_JSON: Final = TypeAdapter(object)
_UNSAFE_SCHEMA_KEYWORDS: Final = frozenset({"$ref", "oneOf", "not", "if", "then", "else"})


def _skip_schema_sanitization(node: Mapping[str, object]) -> bool:
    return not _UNSAFE_SCHEMA_KEYWORDS.isdisjoint(node) or (
        isinstance(node.get("additionalProperties"), dict) and bool(as_str_mapping(node.get("patternProperties")))
    )


def _sanitize_tool_schema(schema: Mapping[str, object]) -> Mapping[str, object]:
    if schema_has_node_matching(schema, _skip_schema_sanitization):
        return schema
    return drop_non_python_regex_patterns(schema)


def _block_cache_control(message: Mapping[str, object]) -> object:
    if "cache_control" in message:
        return None
    parts: Final = as_object_list(message.get("content"))
    return next(
        (
            block["cache_control"]
            for part in reversed(parts or ())
            if (block := as_str_mapping(part)) is not None and "cache_control" in block
        ),
        None,
    )


def _system_message_for_copilot(message: AllMessageValues, role: str) -> AllMessageValues:
    (normalized,) = handle_messages_with_text_only_content_lists_as_str((message,))
    if normalized is message and role == "system":
        return message
    cache_control: Final = _block_cache_control(message) if normalized is not message else None
    return cast(  # cast-ok: keeps the message fields with a valid Copilot role and optional cache marker
        AllMessageValues,
        {**normalized, "role": role, **({"cache_control": cache_control} if cache_control is not None else {})},
    )


def _tool_message_for_copilot(message: AllMessageValues) -> AllMessageValues:
    (normalized,) = handle_messages_with_text_only_content_lists_as_str((message,))
    cache_control: Final = _block_cache_control(message) if normalized is not message else None
    if cache_control is None:
        return normalized
    return cast(  # cast-ok: keeps the flattened tool message with the cache marker its text parts carried
        AllMessageValues, {**normalized, "cache_control": cache_control}
    )


def _text_only_message_for_copilot(message: AllMessageValues) -> AllMessageValues:
    if _audio_or_image_in_message_content(message):
        return message
    if not isinstance(message.get("content"), list):
        return message
    texts: Final = convert_content_list_to_str(message=message)
    if not texts:
        return message
    cache_control: Final = _block_cache_control(message)
    return cast(  # cast-ok: keeps the message fields with text-only content flattened to a string
        AllMessageValues,
        {**message, "content": texts, **({"cache_control": cache_control} if cache_control is not None else {})},
    )


def _message_for_copilot(message: AllMessageValues, system_role: str) -> AllMessageValues:
    match message.get("role"):
        case "system":
            return _system_message_for_copilot(message, system_role)
        case "tool":
            return _tool_message_for_copilot(message)
        case "assistant" | "developer":
            return _text_only_message_for_copilot(message)
        case _:
            return message


def _move_post_user_instruction_runs_before_user(
    messages: list[AllMessageValues],
) -> list[AllMessageValues]:
    """Place instruction runs that follow a user run before that user run.

    Gemini requests must end with the user turn. Codex appends a developer time
    context after the user turn on resume and a developer tool-state update
    after tool results. LiteLLM translates developer to system before this
    provider transformation. Moving instruction runs before their user turn
    keeps tool calls adjacent to tool results and keeps the transformed prefix
    stable when the next turn replays the same sequence.
    """
    ordered_messages: list[AllMessageValues] = []
    index = 0
    while index < len(messages):
        if messages[index].get("role") != "user":
            ordered_messages.append(messages[index])
            index += 1
            continue

        user_start = index
        while index < len(messages) and messages[index].get("role") == "user":
            index += 1
        user_end = index

        segment_end = index
        while segment_end < len(messages) and messages[segment_end].get("role") != "user":
            segment_end += 1

        instruction_messages: list[AllMessageValues] = []
        other_messages: list[AllMessageValues] = []
        for message in messages[index:segment_end]:
            if message.get("role") in {"developer", "system"}:
                instruction_messages.append(message)
            else:
                other_messages.append(message)

        ordered_messages.extend(instruction_messages)
        ordered_messages.extend(messages[user_start:user_end])
        ordered_messages.extend(other_messages)
        index = segment_end

    return ordered_messages


def _raise_for_error_finish_reason(response: Mapping[str, object]) -> None:
    choices = response.get("choices")
    if isinstance(choices, list) and any(
        isinstance(choice, Mapping) and choice.get("finish_reason") == "error" for choice in choices
    ):
        model_name = response.get("model")
        raise InternalServerError(
            message="GitHub Copilot returned finish_reason=error",
            llm_provider="github_copilot",
            model=model_name if isinstance(model_name, str) else None,
        )


class GithubCopilotChatResponseIterator(OpenAIChatCompletionResponseIterator):
    def chunk_parser(self, chunk: dict) -> ModelResponseStream:
        _raise_for_error_finish_reason(chunk)
        return super().chunk_parser(chunk)


class GithubCopilotConfig(OpenAIConfig):
    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        custom_llm_provider: str = "openai",
    ) -> None:
        super().__init__()
        self.authenticator = get_authenticator()

    def api_base_without_login(
        self, api_base: str | None = None, litellm_params: GenericLiteLLMParams | None = None
    ) -> str:
        profile_name: Final = get_profile_name(litellm_params)
        authenticator: Final = get_authenticator(profile_name) if profile_name else self.authenticator
        return (
            api_base
            or authenticator.get_api_base()
            or os.getenv("GITHUB_COPILOT_API_BASE")
            or DEFAULT_GITHUB_COPILOT_API_BASE
        )

    def _get_openai_compatible_provider_info(
        self,
        model: str,
        api_base: str | None,
        api_key: str | None,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> tuple[str | None, str | None, str]:
        profile_name: Final = get_profile_name(litellm_params)
        authenticator: Final = get_authenticator(profile_name) if profile_name else self.authenticator
        try:
            dynamic_api_key: Final = authenticator.get_api_key()
        except GetAccessTokenError as e:
            raise AuthenticationError(
                model=model,
                llm_provider=custom_llm_provider,
                message=str(e),
            )
        dynamic_api_base: Final = self.api_base_without_login(api_base, litellm_params)
        return dynamic_api_base, dynamic_api_key, custom_llm_provider

    def get_openai_compatible_provider_info(
        self,
        model: str,
        api_base: str | None,
        api_key: str | None,
        custom_llm_provider: str,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> tuple[str | None, str | None, str]:
        return self._get_openai_compatible_provider_info(
            model, api_base, api_key, custom_llm_provider, litellm_params=litellm_params
        )

    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
    ) -> list[AllMessageValues]:
        import litellm

        supported_messages: Final = drop_tool_reference_parts_from_tool_messages(messages)
        hoisted_messages: Final = hoist_images_from_tool_messages(supported_messages)
        ordered_messages: Final = (
            _move_post_user_instruction_runs_before_user(hoisted_messages)
            if "gemini" in model.lower()
            else hoisted_messages
        )
        role: Final = "system" if litellm.disable_copilot_system_to_assistant else "assistant"
        return [_message_for_copilot(message, role) for message in ordered_messages]

    def _transform_chat_request_params(
        self, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
    ) -> Mapping[str, object]:
        tools: Final = as_object_list(optional_params.get("tools"))
        if litellm_params.get("custom_llm_provider") != "github_copilot" or tools is None:
            return optional_params
        sanitized: Final = [
            tool_with_sanitized_parameters(tool_map, _sanitize_tool_schema)
            if (tool_map := as_str_mapping(tool)) is not None
            else tool
            for tool in tools
        ]
        return MappingProxyType({**optional_params, "tools": sanitized})

    def _copilot_headers(
        self,
        session_token: str | None,
        litellm_params: dict | None = None,
    ) -> Mapping[str, str]:
        if session_token is not None:
            return get_copilot_default_headers(session_token)
        profile_name: Final = get_profile_name(litellm_params)
        authenticator: Final = get_authenticator(profile_name) if profile_name else self.authenticator
        try:
            return get_copilot_default_headers(authenticator.get_api_key())
        except GetAccessTokenError:
            return {}

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        parent_headers: Final = cast(  # cast-ok: the parent validate_environment returns a plain dict at runtime
            "dict[str, str]",
            super().validate_environment(headers, model, messages, optional_params, litellm_params, api_key, api_base),
        )
        user_session: Final = require_github_copilot_user_session(
            cast("dict[str, object]", litellm_params)  # cast-ok: litellm_params arrives as an untyped request dict
        )
        session_token: Final = user_session.token if user_session is not None else None
        validated_headers: Final = merge_headers(self._copilot_headers(session_token, litellm_params), parent_headers)
        if user_session is not None:
            # the caller's stored session token wins unconditionally, even over a
            # caller-supplied api_key or the parent's placeholder Authorization
            pin_session_authorization(validated_headers, user_session.token, user_session.integration_id)

        # Add X-Initiator header based on message roles
        initiator: Final = self._determine_initiator(messages)
        validated_headers["X-Initiator"] = initiator

        # Add Copilot-Vision-Request header if request contains images
        if self._has_vision_content(messages):
            validated_headers["Copilot-Vision-Request"] = "true"

        return validated_headers

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
        *,
        reasoning_drop_logger: WarningLogger = verbose_logger,
        declared_reasoning_efforts: Collection[str] | None = None,
        allowed_openai_params: Collection[str] = (),
    ) -> dict:
        result = super().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            reasoning_drop_logger=reasoning_drop_logger,
            declared_reasoning_efforts=declared_reasoning_efforts,
            allowed_openai_params=allowed_openai_params,
        )

        if "gemini" in model.lower() and "reasoning_effort" in non_default_params:
            result["reasoning_effort"] = non_default_params["reasoning_effort"]

        # ── Convert thinking → reasoning_effort (all models) ──
        # Copilot's chat/completions only recognises reasoning_effort — even for
        # Claude models. Convert thinking → reasoning_effort for all families.
        thinking = result.pop("thinking", None) or non_default_params.get("thinking")
        if thinking is not None and "reasoning_effort" not in result:
            from litellm.llms.anthropic.messages.adapters.transformation import (
                LiteLLMAnthropicMessagesAdapter,
            )
            from litellm.llms.anthropic.messages.utils import (
                is_reasoning_auto_summary_enabled,
            )

            effort = LiteLLMAnthropicMessagesAdapter.translate_anthropic_thinking_to_reasoning_effort(
                thinking, model=model
            )
            if effort is not None:
                summary = thinking.get("summary") if isinstance(thinking, dict) else None
                auto_summary = is_reasoning_auto_summary_enabled()
                if summary:
                    result["reasoning_effort"] = {"effort": effort, "summary": summary}
                elif auto_summary:
                    result["reasoning_effort"] = {"effort": effort, "summary": "detailed"}
                else:
                    result["reasoning_effort"] = effort

        # ── Model-family adjustments ──
        if "claude" in model.lower():
            # Copilot Claude rejects dict reasoning_effort ({"effort":…,"summary":…})
            # with 400 "got object, want string". Flatten to plain string.
            if "reasoning_effort" in result and isinstance(result["reasoning_effort"], dict):
                result["reasoning_effort"] = result["reasoning_effort"].get("effort", "high")

            # context_management: move into extra_body for Claude models
            # (Copilot Claude uses Anthropic-format context_management)
            extra_body = result.get("extra_body", {}) or {}
            cm = result.pop("context_management", None) or non_default_params.get("context_management")
            if cm is not None:
                extra_body["context_management"] = cm
            if extra_body:
                result["extra_body"] = extra_body

        elif model.lower().startswith(("gpt-", "o1", "o3", "o4")):
            # super() may flatten dict reasoning_effort to a plain string,
            # losing the "summary" field. Restore the original dict if needed.
            if "reasoning_effort" in result:
                original = non_default_params.get("reasoning_effort")
                if isinstance(original, dict) and isinstance(result["reasoning_effort"], str):
                    result["reasoning_effort"] = original

            # context_management: convert Anthropic format → OpenAI format if needed
            # Anthropic: {"edits": [{"type": "compact_20260112", "trigger": {...}}]}
            # OpenAI:   [{"type": "compaction", "compact_threshold": 200000}]
            cm = result.pop("context_management", None) or non_default_params.get("context_management")
            if cm is not None:
                if isinstance(cm, dict) and "edits" in cm:
                    from litellm.llms.anthropic.messages.responses_adapters.transformation import (
                        LiteLLMAnthropicToResponsesAPIAdapter,
                    )
                    converted = LiteLLMAnthropicToResponsesAPIAdapter.translate_context_management_to_responses_api(cm)
                    if converted is not None:
                        result["context_management"] = converted
                elif isinstance(cm, list):
                    # Already in OpenAI format — pass through
                    result["context_management"] = cm

        # ── Universal constraints ──
        # Clamp max_tokens / max_output_tokens to Copilot's minimum (16).
        for key in ("max_tokens", "max_output_tokens", "max_completion_tokens"):
            if key in result and isinstance(result[key], int) and result[key] < 16:
                result[key] = 16

        return result

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        request: Final = super().transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        if "gemini" not in model.lower():
            return request

        # Copilot rejects a Gemini tool schema whose array has no items, as Vertex does.
        from litellm.llms.vertex_ai.common_utils import process_items

        tools: Final = request.get("tools")
        if isinstance(tools, list):
            copied_tools: Final = copy.deepcopy(tools)
            for tool in copied_tools:
                function = tool.get("function") if isinstance(tool, dict) else None
                if isinstance(function, dict):
                    process_items(function.get("parameters"))
            request["tools"] = copied_tools

        reasoning: Final = request.get("reasoning_effort")
        summary: Final = reasoning.get("summary") if isinstance(reasoning, dict) else None
        effort: Final = reasoning.get("effort") if isinstance(reasoning, dict) else reasoning
        if isinstance(reasoning, dict):
            if effort is None:
                request.pop("reasoning_effort", None)
            else:
                request["reasoning_effort"] = effort

        extra_body: Final = request.get("extra_body")
        provider_body: Final = extra_body.get("extra_body") if isinstance(extra_body, dict) else None
        google: Final = provider_body.get("google") if isinstance(provider_body, dict) else None
        thinking_config: Final = google.get("thinking_config") if isinstance(google, dict) else None
        if isinstance(thinking_config, dict) and "include_thoughts" in thinking_config:
            return request

        summary_requested: Final = summary in ("auto", "concise", "detailed")
        reasoning_enabled: Final = effort is not None and effort not in ("none", "disable", "disabled")
        from litellm.llms.anthropic.messages.utils import (
            is_reasoning_auto_summary_enabled,
        )

        auto_summary_requested: Final = (
            reasoning_enabled and not summary_requested and is_reasoning_auto_summary_enabled()
        )
        if not summary_requested and not auto_summary_requested:
            return request

        copied_extra_body: Final = dict(extra_body) if isinstance(extra_body, dict) else {}
        copied_provider_body: Final = dict(provider_body) if isinstance(provider_body, dict) else {}
        copied_google: Final = dict(google) if isinstance(google, dict) else {}
        copied_thinking_config: Final = dict(thinking_config) if isinstance(thinking_config, dict) else {}
        copied_thinking_config["include_thoughts"] = True
        copied_google["thinking_config"] = copied_thinking_config
        copied_provider_body["google"] = copied_google
        copied_extra_body["extra_body"] = copied_provider_body
        request["extra_body"] = copied_extra_body
        return request

    @staticmethod
    def _normalize_claude_model_name(model: str) -> str:
        """
        Normalize Claude model names from Copilot's dot notation to litellm's
        hyphen notation for capability lookups.

        e.g. "claude-sonnet-4.6" -> "claude-sonnet-4-6"
             "claude-opus-4.6" -> "claude-opus-4-6"
             "claude-opus-4.6-xxxx" -> "claude-opus-4-6"
        """
        import re

        normalized = model.lower()
        # Strip trailing context-window suffixes (e.g. "-1m")
        normalized = re.sub(r"-\d+m$", "", normalized)
        # Replace dot between major.minor version with hyphen
        # e.g. "claude-opus-4.6" -> "claude-opus-4-6"
        normalized = re.sub(r"(\d+)\.(\d+)$", r"\1-\2", normalized)
        return normalized

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get supported OpenAI parameters for GitHub Copilot.
        Branches by model family to add family-specific params.
        """
        from litellm.utils import supports_reasoning

        # Get base OpenAI parameters
        base_params: Final = super().get_supported_openai_params(model)

        if "claude" in model.lower():
            claude_model = self._normalize_claude_model_name(model)
            if supports_reasoning(model=claude_model):
                if "thinking" not in base_params:
                    base_params.append("thinking")
                if "reasoning_effort" not in base_params:
                    base_params.append("reasoning_effort")
            if "context_management" not in base_params:
                base_params.append("context_management")

        elif "gemini" in model.lower():
            if "reasoning_effort" not in base_params:
                base_params.append("reasoning_effort")

        elif model.lower().startswith(("gpt-", "o1", "o3", "o4")):
            if "context_management" not in base_params:
                base_params.append("context_management")

        return base_params

    def _determine_initiator(self, messages: list[AllMessageValues]) -> str:
        """
        Determine if request is user or agent initiated based on message roles.
        Returns 'agent' if any message has role 'tool' or 'assistant', otherwise 'user'.
        """
        for message in messages:
            role = message.get("role")
            if role in ["tool", "assistant"]:
                return "agent"
        return "user"

    def _has_vision_content(self, messages: list[AllMessageValues]) -> bool:
        """
        Check if any message contains vision content (images).
        Returns True if any message has content with vision-related types, otherwise False.

        Checks for:
        - image_url content type (OpenAI format)
        - Content items with type 'image_url'
        """
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                # Check if any content item indicates vision content
                for content_item in content:
                    if isinstance(content_item, dict):
                        # Check for image_url field (direct image URL)
                        if "image_url" in content_item:
                            return True
                        # Check for type field indicating image content
                        content_type = content_item.get("type")
                        if content_type == "image_url":
                            return True
        return False

    @staticmethod
    def _parse_anthropic_native_content(
        content_blocks: list[object],
    ) -> tuple[str, list[ChatCompletionToolCallChunk], Sequence[object] | None]:
        """
        Parse Anthropic-native content blocks into OpenAI-compatible fields.

        Concatenates all text blocks, extracts tool_use blocks as tool_calls, and
        preserves thinking blocks when present.
        """
        (
            text_content,
            _citations,
            thinking_blocks,
            _reasoning_content,
            tool_calls,
            _web_search_results,
            _tool_results,
            _compaction_blocks,
        ) = AnthropicConfig().extract_response_content(completion_response={"content": content_blocks})
        return text_content, tool_calls, thinking_blocks

    @staticmethod
    def _normalize_anthropic_usage(usage: Mapping[str, object]) -> dict[str, object]:
        normalized: Final = dict(usage)
        if "output_tokens" in usage and "completion_tokens" not in usage:
            normalized["completion_tokens"] = usage["output_tokens"]
        if isinstance(input_tokens := usage.get("input_tokens"), int) and "prompt_tokens" not in usage:
            cache_tokens: Final = sum(
                count
                for key in ("cache_read_input_tokens", "cache_creation_input_tokens")
                if isinstance(count := usage.get(key), int)
            )
            normalized["prompt_tokens"] = input_tokens + cache_tokens
            completion_tokens: Final = normalized.get("completion_tokens")
            if (
                cache_tokens > 0
                and isinstance(completion_tokens, int)
                and usage.get("total_tokens") == input_tokens + completion_tokens
            ):
                normalized["total_tokens"] = input_tokens + cache_tokens + completion_tokens
        if "total_tokens" not in normalized:
            normalized["total_tokens"] = sum(
                total_count
                for key in ("prompt_tokens", "completion_tokens")
                if isinstance(total_count := normalized.get(key), int)
            )
        return normalized

    @classmethod
    def _synthesize_choices_for_anthropic_native(cls, response_json: dict[str, object]) -> dict[str, object]:
        """
        Synthesize a `choices` array from an Anthropic-native Copilot response.

        Newer Copilot Claude models (e.g. opus-4.7, opus-4.8) return content
        blocks and `stop_reason` without an OpenAI-style `choices` array, and the
        max_tokens=1 probe returns no content at all. Returns the response
        unchanged when it already carries choices.

        See: https://github.com/BerriAI/litellm/issues/29391
        """
        if response_json.get("choices"):
            return response_json

        raw_content: Final = response_json.get("content")
        blocks: Final = as_object_list(raw_content)
        content, tool_calls, thinking_blocks = (
            cls._parse_anthropic_native_content(list(blocks))
            if blocks is not None
            else (raw_content if isinstance(raw_content, str) else "", (), None)
        )

        stop_reason: Final = response_json.get("stop_reason")
        finish_reason_map: Final = {
            "end_turn": "stop",
            "max_tokens": "length",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
        }
        if tool_calls:
            finish_reason = "tool_calls"
        elif isinstance(stop_reason, str) and stop_reason in finish_reason_map:
            finish_reason = finish_reason_map[stop_reason]
        elif content:
            finish_reason = "stop"
        else:
            finish_reason = "length"

        message: Final[dict[str, object]] = {
            "role": "assistant",
            "content": content if content or not tool_calls else None,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        if thinking_blocks:
            message["thinking_blocks"] = thinking_blocks

        synthesized: Final[dict[str, object]] = {
            **response_json,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        }
        usage: Final = as_str_mapping(response_json.get("usage"))
        if usage is not None:
            synthesized["usage"] = cls._normalize_anthropic_usage(usage)
        return synthesized

    def transform_parsed_response_dict(self, parsed_response: dict[str, object]) -> dict[str, object]:
        """
        Repair the OpenAI-SDK-parsed response on the handler path that bypasses
        transform_response. See: https://github.com/BerriAI/litellm/issues/30927
        """
        _raise_for_error_finish_reason(parsed_response)
        usage: Final = as_str_mapping(parsed_response.get("usage"))
        normalized_usage: Final = (
            chat_usage_with_copilot_cache(usage, parsed_response.get("copilot_usage")) if usage is not None else usage
        )
        with_cache: Final = (
            {**parsed_response, "usage": normalized_usage} if normalized_usage is not usage else parsed_response
        )
        return self._synthesize_choices_for_anthropic_native(with_cache)

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> GithubCopilotChatResponseIterator:
        return GithubCopilotChatResponseIterator(streaming_response, sync_stream, json_mode)

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: "ModelResponse",
        logging_obj: "LiteLLMLoggingObj",
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Encoding | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> "ModelResponse":
        try:
            decoded_response: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            return super().transform_response(
                model=model,
                raw_response=raw_response,
                model_response=model_response,
                logging_obj=logging_obj,
                request_data=request_data,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                encoding=encoding,
                api_key=api_key,
                json_mode=json_mode,
            )

        response_json: Final = dict(decoded_json_object(decoded_response))
        normalized: Final = self.transform_parsed_response_dict(response_json)
        if normalized is not response_json:
            raw_response = httpx.Response(
                status_code=raw_response.status_code,
                headers=raw_response.headers,
                content=json.dumps(normalized).encode(),
            )

        return super().transform_response(
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )
