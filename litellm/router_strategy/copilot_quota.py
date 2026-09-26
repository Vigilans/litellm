import asyncio
import hashlib
import math
import os
import random
import time
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import ClassVar, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field

from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import _get_httpx_client
from litellm.llms.github_copilot import authenticator as copilot_auth
from litellm.llms.github_copilot.common_utils import GetAccessTokenError
from litellm.types.router import DeploymentTypedDict


class _Quota(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    percent_remaining: float
    unlimited: bool = Field(strict=True)

    @property
    def score(self) -> float:
        return math.inf if self.unlimited else self.percent_remaining


class _QuotaCache(BaseModel):
    model_config = ConfigDict(frozen=True)

    quota: _Quota | None = None
    next_refresh_at: float = 0


class _QuotaSnapshots(BaseModel):
    premium_interactions: _Quota | None = None


class _QuotaResponse(BaseModel):
    quota_snapshots: _QuotaSnapshots = Field(default_factory=_QuotaSnapshots)


class CopilotQuotaRouting(CustomLogger):
    """Pick the candidate whose account has the most premium quota left.

    Ties break at random between accounts, then between that account's
    candidates. Accounts whose quota is unknown, because credentials or a
    snapshot are unavailable, rank last.
    ``refresh_interval`` defaults to 60 seconds; zero refreshes every selection.
    ``quota_timeout`` defaults to 3 seconds. Cache entries retain the last usable
    snapshot for a day so a failed refresh can reuse it. Router owns affinity.
    """

    _locks_guard: ClassVar[Lock] = Lock()

    def __init__(
        self,
        router_cache: DualCache,
        routing_args: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.router_cache = router_cache
        args: Final = routing_args if routing_args is not None else MappingProxyType({})
        self.refresh_interval = float(args.get("refresh_interval", 60))
        self.quota_timeout = float(args.get("quota_timeout", 3))
        if not math.isfinite(self.refresh_interval) or self.refresh_interval < 0:
            raise ValueError("refresh_interval must be finite and nonnegative")
        if not math.isfinite(self.quota_timeout) or self.quota_timeout <= 0:
            raise ValueError("quota_timeout must be finite and positive")

    @staticmethod
    def _get_authenticator(deployment: DeploymentTypedDict) -> copilot_auth.Authenticator | None:
        params: Final[Mapping[str, object]] = deployment["litellm_params"]
        model: Final = params.get("model", "")
        if params.get("custom_llm_provider") != "github_copilot" and not (
            isinstance(model, str) and model.startswith("github_copilot/")
        ):
            return None
        try:
            return copilot_auth.get_authenticator(copilot_auth.get_profile_name(params))
        except (OSError, ValueError):
            verbose_router_logger.debug("Copilot quota: account credentials unavailable")
            return None

    @staticmethod
    def _cache_key(authenticator: copilot_auth.Authenticator) -> str:
        identity: Final = os.path.realpath(authenticator.token_dir)
        digest: Final = hashlib.sha256(identity.encode()).hexdigest()
        return f"copilot_quota:premium_interactions:{digest}"

    def _fetch_quota(self, authenticator: copilot_auth.Authenticator) -> _Quota:
        if not Path(authenticator.access_token_file).read_text().strip():
            raise ValueError("Copilot quota requires an existing access token")
        token: Final = authenticator.get_access_token()
        response: Final = _get_httpx_client().get(
            f"{authenticator.get_github_api_base()}/copilot_internal/user",
            headers=authenticator._get_github_headers(token),
            timeout=self.quota_timeout,
            follow_redirects=False,
        )
        response.raise_for_status()
        quota: Final = _QuotaResponse.model_validate_json(response.content).quota_snapshots.premium_interactions
        if quota is None:
            raise ValueError("Copilot premium quota snapshot unavailable")
        return quota

    @staticmethod
    @lru_cache(maxsize=None)
    def _profile_lock(key: str) -> Lock:
        return Lock()

    def _get_quota(self, key: str, authenticator: copilot_auth.Authenticator) -> _Quota | None:
        with self._locks_guard:
            lock: Final = self._profile_lock(key)
        with lock:
            raw: Final = self.router_cache.get_cache(key=key)
            cached: Final = _QuotaCache.model_validate(raw) if raw is not None else _QuotaCache()
            if time.time() < cached.next_refresh_at:
                return cached.quota
            try:
                quota: Final = self._fetch_quota(authenticator)
            except (OSError, ValueError, httpx.HTTPError, GetAccessTokenError):
                verbose_router_logger.debug("Copilot quota: refresh failed; retaining cached quota")
                updated: Final = _QuotaCache(
                    quota=cached.quota, next_refresh_at=time.time() + max(self.refresh_interval, 1)
                )
                self.router_cache.set_cache(
                    key=key, value=updated.model_dump(), ttl=max(86400, self.refresh_interval * 2)
                )
                return cached.quota
            updated_success: Final = _QuotaCache(quota=quota, next_refresh_at=time.time() + self.refresh_interval)
            self.router_cache.set_cache(
                key=key, value=updated_success.model_dump(), ttl=max(86400, self.refresh_interval * 2)
            )
            return quota

    def get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[DeploymentTypedDict],
        messages: Sequence[Mapping[str, object]] | None = None,
        input: str | Sequence[object] | None = None,
        request_kwargs: Mapping[str, object] | None = None,
    ) -> DeploymentTypedDict | None:
        if not healthy_deployments:
            return None
        resolved: Final = tuple((deployment, self._get_authenticator(deployment)) for deployment in healthy_deployments)
        accounts: Final = MappingProxyType({self._cache_key(auth): auth for _, auth in resolved if auth is not None})
        quotas: Final = MappingProxyType({key: self._get_quota(key, auth) for key, auth in accounts.items()})
        candidates: Final = tuple(
            (deployment, self._cache_key(auth) if auth is not None else None) for deployment, auth in resolved
        )
        scores: Final = MappingProxyType(
            {
                key: quota.score if key is not None and (quota := quotas[key]) is not None else -math.inf
                for _, key in candidates
            }
        )
        best_score: Final = max(scores.values())
        account: Final = random.choice(tuple(key for key, score in scores.items() if score == best_score))
        return random.choice(tuple(deployment for deployment, key in candidates if key == account))

    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[DeploymentTypedDict],
        messages: Sequence[Mapping[str, object]] | None = None,
        input: str | Sequence[object] | None = None,
        request_kwargs: Mapping[str, object] | None = None,
    ) -> DeploymentTypedDict | None:
        return await asyncio.to_thread(
            self.get_available_deployments, model_group, healthy_deployments, messages, input, request_kwargs
        )
