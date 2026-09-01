from typing import Final

import litellm
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders


class DeepSeekResponsesAPIConfig(OpenAIResponsesAPIConfig):
    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.DEEPSEEK

    def get_complete_url(self, api_base: str | None, litellm_params: dict) -> str:
        base_url: Final = (
            api_base or get_secret_str("DEEPSEEK_API_BASE") or "https://api.deepseek.com"
        ).rstrip("/")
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

    def supports_native_websocket(self) -> bool:
        return False

    def should_fake_stream(
        self,
        model: str | None,
        stream: bool | None,
        custom_llm_provider: str | None = None,
    ) -> bool:
        return False
