import httpx
import pytest


@pytest.fixture
def copilot_token_dir(tmp_path, monkeypatch, respx_mock):
    import litellm
    from litellm.llms.github_copilot import authenticator as auth_module

    auth_module._COPILOT_API_BASE_CACHE.flush_cache()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    root = tmp_path / "github_copilot"
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(root))
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token")
    monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    for profile in (None, "alpha", "beta"):
        directory = root / profile if profile else root
        directory.mkdir(parents=True, exist_ok=True)
        name = profile or "default"
        (directory / "access-token").write_text(f"github-{name}")

    def copilot_user(request: httpx.Request) -> httpx.Response:
        name = request.headers["authorization"].removeprefix("token github-")
        return httpx.Response(200, json={"endpoints": {"api": f"https://api.{name}.githubcopilot.com"}})

    respx_mock.get("https://api.github.com/copilot_internal/user").mock(side_effect=copilot_user)
    yield root


@pytest.fixture
def copilot_profile_credentials(copilot_token_dir, profile):
    if profile:
        (copilot_token_dir / "access-token").unlink()
    return copilot_token_dir
