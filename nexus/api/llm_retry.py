"""Retry wrapper for LLM calls.

The demo runs on the Gemini free tier, which rate-limits bursts with HTTP 429.
His agent code calls httpx directly in several places, so instead of editing
every call site this module wraps AsyncClient.post once with a bounded retry.
Imported by api/demo_app.py; the rest of his code is untouched.
"""

from __future__ import annotations

import asyncio

import httpx

DELAYS = (2, 5, 10, 20)
_installed = False


async def _post_with_retry(self, url, *args, **kwargs):  # noqa: ANN001
    response = None
    for attempt in range(len(DELAYS) + 1):
        response = await _post_original(self, url, *args, **kwargs)
        retryable = response.status_code == 429 or response.status_code >= 500
        if not retryable or attempt == len(DELAYS):
            return response
        wait = DELAYS[attempt]
        header = response.headers.get("retry-after")
        if header and header.isdigit():
            wait = min(max(wait, int(header)), 30)
        await asyncio.sleep(wait)
    return response


_post_original = httpx.AsyncClient.post


def install() -> None:
    global _installed
    if _installed:
        return
    httpx.AsyncClient.post = _post_with_retry
    _installed = True
