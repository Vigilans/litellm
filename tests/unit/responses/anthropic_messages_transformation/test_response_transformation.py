import json

from litellm.responses.anthropic_messages_transformation.tool_translation import (
    translate_tools,
)
from litellm.responses.anthropic_messages_transformation.transformation import (
    translate_anthropic_messages_response_to_responses_api_response,
)

FUNCTION_TOOL = {"type": "function", "name": "wait", "parameters": {"type": "object"}}
CUSTOM_TOOL = {"type": "custom", "name": "exec"}
NAMESPACE_TOOL = {
    "type": "namespace",
    "name": "collab",
    "description": "d",
    "tools": [{"type": "function", "name": "spawn", "parameters": {}}],
}


def anthropic_response(content, **overrides):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5",
        "content": content,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
        **overrides,
    }


def translate(content, tools=None, request=None, **overrides):
    context = translate_tools(tools or [], None).context
    return translate_anthropic_messages_response_to_responses_api_response(
        response=anthropic_response(content, **overrides),
        tool_context=context,
        request=request or {},
        created_at=1700000000,
    )


def output_items(content, **kwargs):
    """``ResponsesAPIResponse`` coerces the raw output dicts into the openai SDK
    item models, so the discriminated union picking the right model is itself
    part of what these assertions check."""
    return [item.model_dump() for item in translate(content, **kwargs).output]


class TestContentBlockMapping:
    def test_text_becomes_a_message_item(self):
        output = output_items([{"type": "text", "text": "hello"}])
        assert output[0]["type"] == "message"
        assert output[0]["id"] == "msg_1_0"
        assert output[0]["role"] == "assistant"
        assert output[0]["status"] == "completed"
        assert output[0]["content"][0]["type"] == "output_text"
        assert output[0]["content"][0]["text"] == "hello"

    def test_thinking_signature_lands_in_encrypted_content(self):
        """The client replays this field, and Anthropic rejects a thinking block
        whose signature is missing on the next turn."""
        output = output_items(
            [{"type": "thinking", "thinking": "hmm", "signature": "sig-abc"}]
        )
        assert output[0]["type"] == "reasoning"
        assert output[0]["encrypted_content"] == "sig-abc"
        assert output[0]["summary"] == [{"type": "summary_text", "text": "hmm"}]

    def test_redacted_thinking_carries_its_data(self):
        output = output_items([{"type": "redacted_thinking", "data": "enc"}])
        assert output[0]["type"] == "reasoning"
        assert output[0]["encrypted_content"] == "enc"
        assert output[0]["summary"] == []

    def test_block_order_is_preserved(self):
        """Interleaved thinking/text/tool_use is the shape Claude actually emits;
        reordering changes what the client replays next turn."""
        output = output_items(
            [
                {"type": "thinking", "thinking": "t", "signature": "s"},
                {"type": "text", "text": "a"},
                {"type": "tool_use", "id": "tu_1", "name": "wait", "input": {}},
                {"type": "text", "text": "b"},
            ],
            tools=[FUNCTION_TOOL],
        )
        assert [item["type"] for item in output] == [
            "reasoning",
            "message",
            "function_call",
            "message",
        ]

    def test_unknown_blocks_are_dropped_without_losing_the_rest(self):
        output = output_items(
            [
                {"type": "server_tool_use", "id": "st_1", "name": "code_execution"},
                {"type": "text", "text": "kept"},
            ]
        )
        assert len(output) == 1
        assert output[0]["content"][0]["text"] == "kept"

    def test_item_ids_are_unique(self):
        output = output_items(
            [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
        )
        assert output[0]["id"] != output[1]["id"]


class TestWebSearchTranslation:
    """A search the provider ran arrives as a server_tool_use / web_search_tool_result
    pair; the Responses shape for it is a single web_search_call item."""

    def test_server_tool_use_becomes_a_web_search_call(self):
        output = output_items(
            [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "latest ai news"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [
                        {
                            "type": "web_search_result",
                            "url": "https://example.com",
                            "title": "Example",
                        }
                    ],
                },
                {"type": "text", "text": "answer"},
            ]
        )
        assert [item["type"] for item in output] == ["web_search_call", "message"]
        assert output[0]["id"] == "srvtoolu_1"
        assert output[0]["status"] == "completed"
        assert output[0]["action"]["type"] == "search"
        assert output[0]["action"]["query"] == "latest ai news"

    def test_failed_search_is_reported_on_the_call(self):
        output = output_items(
            [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "latest ai news"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": {
                        "type": "web_search_tool_result_error",
                        "error_code": "max_uses_exceeded",
                    },
                },
            ]
        )
        assert [item["type"] for item in output] == ["web_search_call"]
        assert output[0]["status"] == "failed"


class TestToolUseRestoration:
    def test_function_tool_use_becomes_function_call(self):
        output = output_items(
            [{"type": "tool_use", "id": "tu_1", "name": "wait", "input": {"s": 3}}],
            tools=[FUNCTION_TOOL],
        )
        assert output[0]["type"] == "function_call"
        assert output[0]["call_id"] == "tu_1"
        assert output[0]["name"] == "wait"
        assert json.loads(output[0]["arguments"]) == {"s": 3}

    def test_custom_tool_use_becomes_custom_tool_call_with_raw_input(self):
        output = output_items(
            [
                {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "exec",
                    "input": {"input": "echo hi"},
                }
            ],
            tools=[CUSTOM_TOOL],
        )
        assert output[0]["type"] == "custom_tool_call"
        assert output[0]["input"] == "echo hi"
        assert output[0]["name"] == "exec"

    def test_custom_tool_input_off_schema_falls_back_to_json(self):
        output = output_items(
            [
                {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "exec",
                    "input": {"cmd": "ls", "cwd": "/"},
                }
            ],
            tools=[CUSTOM_TOOL],
        )
        assert json.loads(output[0]["input"]) == {"cmd": "ls", "cwd": "/"}

    def test_namespaced_tool_use_restores_name_and_namespace(self):
        output = output_items(
            [{"type": "tool_use", "id": "tu_1", "name": "collab__spawn", "input": {}}],
            tools=[NAMESPACE_TOOL],
        )
        assert output[0]["name"] == "spawn"
        assert output[0]["namespace"] == "collab"

    def test_function_call_reports_no_encrypted_arguments(self):
        """Codex marks its inter-agent tools as taking an encrypted argument and,
        absent this field, delivers the plaintext as ciphertext the receiving
        backend cannot decrypt."""
        output = output_items(
            [
                {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "collab__spawn",
                    "input": {"message": "plain delegated task"},
                }
            ],
            tools=[NAMESPACE_TOOL],
        )
        assert output[0]["encrypted_function_args"] == []
        assert "encrypted_function_args" not in output[0]["arguments"]

    def test_no_encrypted_arguments_is_an_empty_list_not_null(self):
        """Codex reads a missing or null field as unknown and keeps the encrypted
        path, so only an explicit empty list selects plaintext delivery."""
        item = output_items(
            [{"type": "tool_use", "id": "tu_1", "name": "wait", "input": {}}],
            tools=[FUNCTION_TOOL],
        )[0]
        assert "encrypted_function_args" in item
        assert item["encrypted_function_args"] == []

    def test_custom_tool_call_has_no_encrypted_arguments_field(self):
        """The field describes `arguments`, which a custom tool call does not have."""
        output = output_items(
            [
                {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "exec",
                    "input": {"input": "echo hi"},
                }
            ],
            tools=[CUSTOM_TOOL],
        )
        assert "encrypted_function_args" not in output[0]

    def test_unknown_tool_name_falls_back_to_function_call(self):
        """A server-side tool we never mapped must still reach the client rather
        than disappear from the output."""
        output = output_items(
            [{"type": "tool_use", "id": "tu_1", "name": "surprise", "input": {"a": 1}}],
            tools=[FUNCTION_TOOL],
        )
        assert output[0]["type"] == "function_call"
        assert output[0]["name"] == "surprise"

    def test_missing_input_becomes_empty_arguments_object(self):
        output = output_items(
            [{"type": "tool_use", "id": "tu_1", "name": "wait"}], tools=[FUNCTION_TOOL]
        )
        assert output[0]["arguments"] == "{}"


class TestStatusAndUsage:
    def test_end_turn_is_completed(self):
        assert translate([], stop_reason="end_turn").status == "completed"

    def test_tool_use_stop_reason_is_completed(self):
        assert translate([], stop_reason="tool_use").status == "completed"

    def test_max_tokens_is_incomplete_with_a_reason(self):
        response = translate([], stop_reason="max_tokens")
        assert response.status == "incomplete"
        assert response.incomplete_details.reason == "max_output_tokens"

    def test_exhausted_context_window_without_output_is_an_error(self):
        """Reporting the live failure as `max_output_tokens` sent callers after
        an output limit they never set, when the input was what overflowed."""
        response = translate([], stop_reason="model_context_window_exceeded")
        assert response.status == "failed"
        assert response.error["code"] == "context_length_exceeded"
        assert "context window" in response.error["message"]

    def test_exhausted_context_window_keeps_a_partial_answer(self):
        response = translate(
            [{"type": "text", "text": "partial"}],
            stop_reason="model_context_window_exceeded",
        )
        assert response.status == "incomplete"
        assert response.incomplete_details.reason == "max_output_tokens"
        assert response.output[0].content[0].text == "partial"

    def test_refusal_is_a_failed_response_carrying_an_error(self):
        """Anthropic returns a 200 with an empty body here; reporting it as a
        completed empty turn left the caller ending silently with no report."""
        response = translate([], stop_reason="refusal")
        assert response.status == "failed"
        assert "cybersecurity" in response.error["message"]

    def test_refusal_names_the_backend_content_policy_code(self):
        """A client that cannot classify the failure treats the turn as a broken
        stream and retries; ``cyber_policy`` is the code the Copilot backend
        already raises for the equivalent block on its native models."""
        assert translate([], stop_reason="refusal").error["code"] == "cyber_policy"

    def test_refusal_is_an_error_even_with_partial_output(self):
        """Unlike an exhausted context window, a refusal is a policy block, so it
        fails rather than handing back whatever preceded it."""
        response = translate(
            [{"type": "text", "text": "partial"}], stop_reason="refusal"
        )
        assert response.status == "failed"

    def test_a_normal_answer_carries_no_error(self):
        assert translate([], stop_reason="end_turn").error is None

    def test_completed_response_has_no_incomplete_details(self):
        assert translate([], stop_reason="end_turn").incomplete_details is None

    def test_unknown_stop_reason_defaults_to_completed(self):
        assert translate([], stop_reason="something_new").status == "completed"

    def test_usage_totals_and_cache_details(self):
        """Anthropic bills ``input_tokens`` for what missed the cache and reports
        the rest alongside; the Responses schema counts the cache inside
        ``input_tokens``, so the totals here are the sum."""
        usage = translate(
            [],
            usage={
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 80,
                "cache_creation_input_tokens": 5,
            },
        ).usage
        assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (
            185,
            20,
            205,
        )
        assert usage.input_tokens_details.cached_tokens == 80
        assert usage.input_tokens_details.cache_creation_tokens == 5

    def test_a_cached_turn_reports_the_whole_prompt(self):
        """A turn that reused a long prompt reported a few hundred tokens of
        input, which a client tracking context usage read as the conversation
        shrinking mid-session."""
        usage = translate(
            [],
            usage={
                "input_tokens": 625,
                "output_tokens": 155,
                "cache_read_input_tokens": 35648,
            },
        ).usage
        assert usage.input_tokens == 36273
        assert usage.input_tokens_details.cached_tokens == 35648

    def test_usage_without_a_cache_is_unchanged(self):
        usage = translate([], usage={"input_tokens": 100, "output_tokens": 20}).usage
        assert (usage.input_tokens, usage.total_tokens) == (100, 120)
        assert usage.input_tokens_details.cached_tokens == 0

    def test_cache_tokens_never_land_in_output_details(self):
        usage = translate(
            [],
            usage={"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": 9},
        ).usage
        assert usage.output_tokens_details.reasoning_tokens == 0

    def test_missing_usage_is_none(self):
        assert translate([], usage=None).usage is None


class TestRequestEcho:
    def test_original_responses_tools_are_advertised(self):
        """The client must see the tools it sent, not the lowered Anthropic
        schemas (which erase grammars and flatten namespaces)."""
        grammar_tool = {
            "type": "custom",
            "name": "exec",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: X"},
        }
        response = translate(
            [],
            tools=[grammar_tool],
            request={"tools": [grammar_tool], "tool_choice": "auto"},
        )
        advertised = response.tools[0].model_dump(exclude_none=True)
        assert advertised["type"] == "custom"
        assert advertised["name"] == "exec"
        assert advertised["format"] == grammar_tool["format"]
        assert response.tool_choice == "auto"

    def test_request_params_are_echoed(self):
        response = translate(
            [],
            request={
                "instructions": "be brief",
                "temperature": 0.4,
                "top_p": 0.9,
                "max_output_tokens": 512,
                "reasoning": {"effort": "high"},
                "metadata": {"k": "v"},
                "user": "u1",
                "store": False,
            },
        )
        assert response.instructions == "be brief"
        assert (response.temperature, response.top_p) == (0.4, 0.9)
        assert response.max_output_tokens == 512
        assert response.reasoning == {"effort": "high"}
        assert response.metadata == {"k": "v"}
        assert response.user == "u1"
        assert response.store is False

    def test_identity_fields_come_from_the_anthropic_response(self):
        response = translate([{"type": "text", "text": "hi"}])
        assert response.id == "msg_1"
        assert response.model == "claude-opus-5"
        assert response.object == "response"
        assert response.created_at == 1700000000
