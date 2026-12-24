"""Tiny on-disk JSON cache for TheMealDB responses. Failures never break the app."""
from __future__ import annotations

import hashlib
import json
import time

from mealplanner import config


def _path(key: str):
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return config.CACHE_DIR / f"{digest}.json"


def cache_get(key: str):
    try:
        path = _path(key)
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - payload["ts"] > config.CACHE_TTL_SECONDS:
            return None
        return payload["data"]
    except Exception:
        return None


def cache_set(key: str, data) -> None:
    try:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _path(key).write_text(json.dumps({"ts": time.time(), "data": data}), encoding="utf-8")
    except Exception:
        pass
