"""
Anthropic Messages transformation for Hosted VLLM provider.

vLLM natively serves the Anthropic Messages API at /v1/messages, so this config
forwards the inbound Anthropic payload untranslated instead of falling back to
the Anthropic -> chat/completions bridge.
"""

from typing import Any, Final

from litellm.llms.openai_like.messages.transformation import (
    OpenAILikeAnthropicMessagesConfig,
)
from litellm.secret_managers.main import get_secret_str


class HostedVLLMAnthropicMessagesConfig(OpenAILikeAnthropicMessagesConfig):
    """
    Configuration for Hosted VLLM Anthropic Messages support.

    Resolves the api base from HOSTED_VLLM_API_BASE and defaults to
    "fake-api-key" when no api key is provided, like the other Hosted VLLM
    configs. The inbound Anthropic payload is forwarded untranslated by
    ``OpenAILikeAnthropicMessagesConfig``.
    """

    @property
    def custom_llm_provider(self) -> str | None:
        return "hosted_vllm"

    def should_strip_billing_metadata(self) -> bool:
        return True

    def handles_web_search_natively(self) -> bool:
        return False

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str:
        return api_key or get_secret_str("HOSTED_VLLM_API_KEY") or "fake-api-key"

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str | None:
        return api_base or get_secret_str("HOSTED_VLLM_API_BASE")

    def validate_anthropic_messages_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[Any],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, str], str | None]:
        return super().validate_anthropic_messages_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=self.get_api_key(api_key),
            api_base=api_base,
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: bool | None = None,
    ) -> str:
        resolved_api_base: Final = self.get_api_base(api_base)

        if resolved_api_base is None:
            raise ValueError(
                "api_base not set for Hosted VLLM messages API. "
                "Set via api_base parameter or HOSTED_VLLM_API_BASE environment variable"
            )

        return super().get_complete_url(
            api_base=resolved_api_base,
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            stream=stream,
        )
