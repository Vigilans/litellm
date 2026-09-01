import pytest

import litellm
from litellm.llms.deepseek.responses.transformation import (
    DeepSeekResponsesAPIConfig,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager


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
