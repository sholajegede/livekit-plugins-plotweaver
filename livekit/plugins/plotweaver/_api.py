from __future__ import annotations

import asyncio
import json
import os

import aiohttp

from livekit.agents import APIStatusError

DEFAULT_BASE_URL = "https://api.plotweaver.app/v1"
API_KEY_ENV = "PLOTWEAVER_API_KEY"
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_S = 30.0


def resolve_api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get(API_KEY_ENV)
    if not key:
        raise ValueError(f"Plotweaver API key is required: pass api_key= or set {API_KEY_ENV}")
    return key


def ws_url(base_url: str, path: str) -> str:
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://") :] + path
    if base_url.startswith("http://"):
        return "ws://" + base_url[len("http://") :] + path
    return base_url + path


def _detail(body: str) -> tuple[str, str | None]:
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return body or "request failed", None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("code") or detail), detail.get("code")
    return str(detail or body), None


def retry_after_seconds(value: str | None) -> float:
    try:
        return min(max(float(value or 0), 0.0), MAX_RETRY_AFTER_S)
    except ValueError:
        return 0.0


async def raise_for_status(resp: aiohttp.ClientResponse) -> None:
    """Raise APIStatusError for an error reply; on 429, first wait for Retry-After."""
    if resp.status < 400:
        return
    body = await resp.text()
    if resp.status == 429:
        await asyncio.sleep(retry_after_seconds(resp.headers.get("Retry-After")))
    message, code = _detail(body)
    if code:
        message = f"{code}: {message}"
    raise APIStatusError(
        f"Plotweaver error {resp.status}: {message}",
        status_code=resp.status,
        request_id=resp.headers.get("X-Request-ID"),
        body=body,
        retryable=resp.status in RETRYABLE_STATUS,
    )
