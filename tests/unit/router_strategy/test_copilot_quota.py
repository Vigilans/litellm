import asyncio
import copy
import json
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.github_copilot import authenticator as auth_module
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router_strategy import copilot_quota as quota_module
from litellm.router_strategy.copilot_quota import CopilotQuotaRouting


def deployment(profile, identifier=None, **params):
    return {
        "model_name": "premium",
        "litellm_params": {"model": "github_copilot/gpt-test", "github_copilot_profile_name": profile, **params},
        "model_info": {"id": identifier or profile or "default"},
    }


def snapshot(percent=50, **fields):
    return {
        "quota_snapshots": {
            "chat": {"unlimited": True},
            "completions": {"unlimited": True},
            "premium_interactions": {
                "entitlement": 1000,
                "remaining": percent * 10,
                "percent_remaining": percent,
                "unlimited": False,
                "overage_permitted": False,
                **fields,
            },
        }
    }


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    authenticators = {}
    responses = {}
    calls = []

    def add(profile, payload=None, credential="fake-github-token", token_dir=None):
        directory = token_dir or tmp_path / (profile or "default")
        directory.mkdir(exist_ok=True)
        token_file = directory / "access-token"
        if credential is not None:
            token_file.write_text(credential)
        auth = SimpleNamespace(
            token_dir=str(directory),
            access_token_file=str(token_file),
            get_access_token=Mock(return_value=credential),
            get_github_api_base=lambda: "https://api.github.com",
            _get_github_headers=lambda token: {"authorization": f"token {token}", "accept": "application/json"},
        )
        authenticators[profile] = auth
        responses[credential] = snapshot() if payload is None else payload
        return auth

    def fetch(url, headers, timeout, **kwargs):
        assert url == "https://api.github.com/copilot_internal/user"
        assert 0 < timeout <= 5
        token = headers["authorization"].removeprefix("token ")
        calls.append(token)
        payload = responses[token]
        if isinstance(payload, Exception):
            raise payload
        if callable(payload):
            payload = payload()
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    factory = Mock(side_effect=lambda profile_name=None: authenticators[profile_name])
    client = Mock(get=Mock(side_effect=fetch))
    monkeypatch.setattr(auth_module, "get_authenticator", factory, raising=False)
    monkeypatch.setattr(quota_module, "_get_httpx_client", lambda: client, raising=False)
    return SimpleNamespace(
        add=add, auth=authenticators, responses=responses, calls=calls, client=client, factory=factory
    )


@pytest.fixture
def selector():
    return CopilotQuotaRouting(DualCache())


def test_quota_routes_each_profile_to_its_github_host(tmp_path, monkeypatch, respx_mock):
    auth_module._COPILOT_API_BASE_CACHE.flush_cache()
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.delenv("GITHUB_COPILOT_ACCESS_TOKEN_URL", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_API_KEY_URL", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    for profile in ("alpha", "beta"):
        directory = tmp_path / profile
        directory.mkdir()
        (directory / "access-token").write_text(f"github-{profile}")
    (tmp_path / "alpha" / "api-key.json").write_text(
        json.dumps({"endpoints": {"api": "https://api.enterprise.githubcopilot.com"}})
    )
    (tmp_path / "beta" / "api-key.json").write_text(
        json.dumps({"endpoints": {"api": "https://copilot-api.example.ghe.com"}})
    )
    public = respx_mock.get(
        "https://api.github.com/copilot_internal/user", headers={"authorization": "token github-alpha"}
    ).respond(200, json={**snapshot(30), "endpoints": {"api": "https://api.enterprise.githubcopilot.com"}})
    enterprise = respx_mock.get(
        "https://api.example.ghe.com/copilot_internal/user", headers={"authorization": "token github-beta"}
    ).respond(200, json={**snapshot(90), "endpoints": {"api": "https://copilot-api.example.ghe.com"}})
    candidates = [deployment("alpha"), deployment("beta")]
    selected = CopilotQuotaRouting(DualCache()).get_available_deployments("premium", candidates)
    assert enterprise.call_count >= 1
    assert public.call_count >= 1
    assert selected is candidates[1]


def test_selects_highest_percent_and_unlimited_beats_finite(accounts, selector):
    accounts.add(
        "primary",
        snapshot(
            72.8,
            entitlement=1000000,
            remaining=728503,
            quota_remaining=728503.0,
            token_based_billing=True,
            has_quota=True,
            overage_permitted=True,
            overage_entitlement=0,
        ),
        "primary-token",
    )
    accounts.add(
        "secondary",
        snapshot(
            51.3,
            entitlement=1000000,
            remaining=513706,
            quota_remaining=513706.3,
            token_based_billing=True,
            has_quota=True,
            overage_permitted=True,
            overage_entitlement=0,
        ),
        "secondary-token",
    )
    high, low = deployment("primary"), deployment("secondary")
    assert isinstance(selector, CustomLogger)
    assert all(selector.get_available_deployments("premium", [low, high]) is high for _ in range(8))
    assert len(accounts.calls) == 2
    accounts.add("unlimited", snapshot(0, unlimited=True, entitlement=0, remaining=0), "unlimited-token")
    unlimited = deployment("unlimited")
    assert all(selector.get_available_deployments("premium", [low, high, unlimited]) is unlimited for _ in range(8))
    assert len(accounts.calls) == 3


def test_equal_percent_ties_are_uniform_by_account_not_alias_count(accounts, selector, monkeypatch):
    accounts.add("small", snapshot(75), "small-token")
    accounts.add("large", snapshot(75), "large-token")
    deployments = [deployment("small", f"alias-{i}") for i in range(6)] + [deployment("large")]
    choices = []

    def choose(values):
        choices.append(tuple(values))
        return values[-1]

    monkeypatch.setattr(quota_module.random, "choice", choose)
    assert selector.get_available_deployments("premium", deployments) is deployments[-1]
    assert len(choices[0]) == 2
    assert len(accounts.calls) == 2


def test_unknown_quota_ranks_last_and_all_unknown_ties_randomly(accounts, selector, monkeypatch):
    missing = snapshot()
    missing["quota_snapshots"]["premium_interactions"] = None
    accounts.add("timeout", httpx.ReadTimeout("sensitive raw response"), "timeout-token")
    accounts.add("missing", missing, "missing-token")
    accounts.add("invalid", snapshot(percent_remaining="invalid"), "invalid-token")
    accounts.add("known", snapshot(1), "known-token")
    unknown = [deployment("timeout"), deployment("missing"), deployment("invalid")]
    known = deployment("known")
    assert all(selector.get_available_deployments("premium", [*unknown, known]) is known for _ in range(8))
    sizes = []

    def choose(values):
        sizes.append(len(values))
        return values[0]

    monkeypatch.setattr(quota_module.random, "choice", choose)
    assert selector.get_available_deployments("premium", unknown) is unknown[0]
    assert sizes == [3, 1]
    assert len(accounts.calls) == 4


def test_missing_credentials_never_trigger_login(accounts, selector):
    auth = accounts.add("missing", credential=None)
    candidate = deployment("missing")
    assert selector.get_available_deployments("premium", [candidate]) is candidate
    auth.get_access_token.assert_not_called()
    assert not accounts.calls


def test_cache_shared_across_selectors_aliases_groups_and_same_token_directory(accounts):
    first = accounts.add("one", snapshot(30))
    accounts.add("alias", snapshot(30), token_dir=Path(first.token_dir))
    cache = DualCache(default_in_memory_ttl=1)
    a, b = CopilotQuotaRouting(cache), CopilotQuotaRouting(cache)
    a.get_available_deployments("first-group", [deployment("one")])
    b.get_available_deployments("second-group", [deployment("alias", model="github_copilot/other-model")])
    assert len(accounts.calls) == 1
    assert len(cache.in_memory_cache.cache_dict) == 1
    encoded = json.dumps(cache.in_memory_cache.cache_dict)
    assert "fake-github-token" not in encoded
    assert first.token_dir not in " ".join(cache.in_memory_cache.cache_dict)


def test_refresh_failure_retains_last_snapshot_throttles_and_logs_no_secrets(accounts, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=quota_module.verbose_router_logger.name)
    now = [1000.0]
    monkeypatch.setattr(quota_module, "time", SimpleNamespace(time=lambda: now[0]))
    accounts.add("flaky", snapshot(90), "flaky-token")
    accounts.add("steady", snapshot(50), "steady-token")
    flaky, steady = deployment("flaky"), deployment("steady")
    cache = DualCache(default_in_memory_ttl=1)
    selector = CopilotQuotaRouting(cache)
    assert selector.get_available_deployments("premium", [flaky, steady]) is flaky
    now[0] += 59
    assert selector.get_available_deployments("alias", [flaky, steady]) is flaky
    assert len(accounts.calls) == 2
    accounts.responses["flaky-token"] = httpx.ReadTimeout("flaky-token raw-response-secret")
    now[0] += 1
    assert selector.get_available_deployments("premium", [flaky, steady]) is flaky
    assert len(accounts.calls) == 4
    now[0] += 59
    assert selector.get_available_deployments("premium", [flaky, steady]) is flaky
    assert len(accounts.calls) == 4
    accounts.responses["flaky-token"] = {}
    now[0] += 1
    assert selector.get_available_deployments("premium", [flaky, steady]) is flaky
    assert len(accounts.calls) == 6
    accounts.responses["flaky-token"] = snapshot(10)
    now[0] += 60
    another_selector = CopilotQuotaRouting(cache)
    assert another_selector.get_available_deployments("other", [flaky, steady]) is steady
    assert len(accounts.calls) == 8
    assert "refresh failed" in caplog.text
    assert "flaky-token" not in caplog.text
    assert "raw-response-secret" not in caplog.text


@pytest.mark.asyncio
async def test_async_refresh_keeps_loop_responsive_and_coalesces_concurrent_requests(accounts, selector):
    started, release = threading.Event(), threading.Event()

    def blocked_fetch():
        started.set()
        assert release.wait(3), "quota fetch blocked the event loop"
        return snapshot(90)

    accounts.add("one", blocked_fetch)
    candidate = deployment("one")
    sibling = CopilotQuotaRouting(selector.router_cache)
    tasks = [
        asyncio.create_task(
            current.async_get_available_deployments(
                "premium", [candidate], messages=[], input="text", request_kwargs={}
            )
        )
        for current in (selector, sibling) * 4
    ]
    try:
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        assert not any(task.done() for task in tasks)
    finally:
        release.set()
    assert all(result is candidate for result in await asyncio.gather(*tasks))
    assert len(accounts.calls) == 1


def test_copilot_quota_strategy_configured_for_a_routing_group():
    router = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/gpt-test", "api_key": "sk-test"}}
            for name in ("premium", "other")
        ],
        routing_groups=[{"group_name": "copilot", "models": ["premium"], "routing_strategy": "copilot-quota-routing"}],
    )
    try:
        group = router.get_routing_group("copilot")
        assert group is not None
        assert group.routing_strategy == "copilot-quota-routing"
        assert isinstance(router._core._selectors._groups["copilot"], CopilotQuotaRouting)
        assert router.get_routing_group("other") is None
    finally:
        router.reset()


@pytest.mark.asyncio
async def test_quota_assigns_new_history_and_marker_preserves_account_across_effort(tmp_path, monkeypatch, respx_mock):
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    for profile in ("primary", "secondary"):
        directory = tmp_path / profile
        directory.mkdir(exist_ok=True)
        (directory / "access-token").write_text(f"github-{profile}")

    percentages = {"primary": 80, "secondary": 30}

    def quota(request):
        profile = request.headers["authorization"].removeprefix("token github-")
        return httpx.Response(
            200,
            json={**snapshot(percentages[profile]), "endpoints": {"api": "https://api.githubcopilot.com"}},
        )

    respx_mock.get("https://api.github.com/copilot_internal/user").mock(side_effect=quota)
    ciphertext = "original+/ciphertext==;unchanged"
    calls = []

    def generate(request):
        calls.append((request.headers["authorization"], json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "id": f"resp_{len(calls)}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-6-astra",
                "output": [{"type": "reasoning", "id": "rs_original", "summary": [], "encrypted_content": ciphertext}],
                "usage": {"input_tokens": 2, "output_tokens": 2, "total_tokens": 4},
            },
        )

    respx_mock.post("https://api.githubcopilot.com/responses").mock(side_effect=generate)
    deployments = [
        {
            "model_name": alias,
            "litellm_params": {
                "model": "github_copilot/gpt-6-astra",
                "github_copilot_profile_name": profile,
                "force_reasoning_effort": effort,
            },
            "model_info": {"mode": "responses"},
        }
        for alias, effort in (("gpt", "low"), ("gpt-high", "high"))
        for profile in ("primary", "secondary")
    ]
    router = litellm.Router(
        model_list=copy.deepcopy(deployments),
        routing_strategy="copilot-quota-routing",
        routing_strategy_args={"refresh_interval": 0},
        optional_pre_call_checks=["encrypted_content_affinity"],
        enable_pre_call_checks=True,
        num_retries=0,
    )
    try:
        first = await router.aresponses(model="gpt", input="hello", store=False)
        assert calls[0][0] == "Bearer github-primary"
        history = [item.model_dump() if hasattr(item, "model_dump") else dict(item) for item in first.output]
        history[0].pop("id", None)
        wrapped = history[0]["encrypted_content"]
        assert wrapped.startswith("litellm_enc:")
        origin, raw = ResponsesAPIRequestUtils._unwrap_encrypted_content_with_model_id(wrapped)
        assert raw == ciphertext
        assert origin == first._hidden_params["model_id"]

        percentages.update(primary=0, secondary=95)
        second = await router.aresponses(model="gpt-high", input=copy.deepcopy(history), store=False)
        assert calls[1][0] == "Bearer github-primary"
        assert calls[1][1]["input"][0]["encrypted_content"] == ciphertext
        assert history[0]["encrypted_content"] == wrapped
        assert second._hidden_params["model_id"] != first._hidden_params["model_id"]

        await router.aresponses(model="gpt", input="new conversation", store=False)
        assert calls[2][0] == "Bearer github-secondary"
        await asyncio.to_thread(router.responses, model="gpt", input="new synchronous conversation", store=False)
        assert calls[3][0] == "Bearer github-secondary"
        fresh = litellm.Router(model_list=copy.deepcopy(deployments))
        try:
            assert fresh.get_model_ids() == router.get_model_ids()
            assert len(set(router.get_model_ids())) == 4
            assert all("login/device/code" not in str(call.request.url) for call in respx_mock.calls)
        finally:
            fresh.discard()
    finally:
        router.discard()
