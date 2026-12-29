"""Shared provider protocol and error types."""

from __future__ import annotations

from typing import Protocol

from sciencestr.models import Paper


class ProviderRateLimitError(RuntimeError):
    """Raised when an upstream scholarly API returns HTTP 429."""


class PaperProvider(Protocol):
    name: str

    async def search(self, query: str, limit: int = 10, oa_only: bool = True) -> list[Paper]:
        ...

    async def lookup(self, identifier: str) -> Paper | None:
        ...
