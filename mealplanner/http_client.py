"""One guarded HTTP GET used by every tool: host allowlist, timeout, cache, size cap."""
from __future__ import annotations

import json
from urllib.parse import urlencode, urlparse

import requests

from mealplanner import config
from mealplanner.cache import cache_get, cache_set

USER_AGENT = "meal-planner-agent/0.1 (portfolio project)"
TIMEOUT_SECONDS = 12
MAX_RESPONSE_BYTES = 2_000_000


class BlockedHostError(ValueError):
    pass


def guarded_get_json(url: str, params: dict | None = None, cache_key_params: dict | None = None):
    """GET `url` and return parsed JSON. Only allowlisted hosts are reachable.

    `cache_key_params` lets callers exclude secrets (API keys) from the cache key.
    """
    host = urlparse(url).hostname
    if host not in config.ALLOWED_API_HOSTS:
        raise BlockedHostError(f"Host '{host}' is not on the allowlist.")

    key_params = cache_key_params if cache_key_params is not None else (params or {})
    cache_key = f"{url}?{urlencode(sorted(key_params.items()))}"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached

    response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    if len(response.content) > MAX_RESPONSE_BYTES:
        raise ValueError("Response too large.")
    try:
        data = response.json()
    except json.JSONDecodeError as exc:
        raise ValueError("API did not return JSON.") from exc
    cache_set(cache_key, data)
    return data
