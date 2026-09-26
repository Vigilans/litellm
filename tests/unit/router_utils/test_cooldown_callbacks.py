from unittest.mock import MagicMock, patch

import pytest

import litellm
from litellm.router_utils.cooldown_callbacks import router_cooldown_event_callback


@pytest.mark.asyncio
async def test_copilot_cooldown_labels_profile_endpoint_without_default_login(tmp_path, monkeypatch, respx_mock):
    """The Prometheus labels must come from the deployment's own profile: the
    api_base is that profile's endpoint and the provider resolves without the
    default account, whose absent credentials would otherwise start a
    device-code login inside the callback."""
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    profile = tmp_path / "primary"
    profile.mkdir()
    (profile / "access-token").write_text("github-primary")
    respx_mock.get("https://api.github.com/copilot_internal/user").respond(
        200,
        json={"endpoints": {"api": "https://api.primary.githubcopilot.com"}},
    )
    device_code = respx_mock.post("https://github.com/login/device/code").respond(500)
    router = litellm.Router(
        model_list=[
            {
                "model_name": "copilot",
                "litellm_params": {"model": "github_copilot/gpt-6-luna", "github_copilot_profile_name": "primary"},
            }
        ]
    )
    logger = MagicMock()
    deployment_id = router.get_model_ids()[0]
    try:
        with patch(
            "litellm.router_utils.cooldown_callbacks.get_prometheus_logger_from_callbacks", return_value=logger
        ):
            await router_cooldown_event_callback(router, deployment_id, 429, 60)
    finally:
        router.reset()
    logger.set_deployment_complete_outage.assert_called_once_with(
        litellm_model_name="copilot",
        model_id=deployment_id,
        api_base="https://api.primary.githubcopilot.com",
        api_provider="github_copilot",
    )
    assert device_code.call_count == 0
