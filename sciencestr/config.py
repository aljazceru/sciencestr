"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


DEFAULT_RELAYS = [
    "wss://relay.damus.io",
    "wss://nos.lol",
    "wss://relay.nostr.band",
    "wss://nostr.mom",
    "wss://relay.primal.net",
]


@dataclass
class Settings:
    """Application settings for the ScienceStr API, paper pipeline, and Nostr bot."""

    contact_email: str = field(
        default_factory=lambda: os.getenv("SCIENCESTR_CONTACT_EMAIL", "sciencestr@example.org")
    )
    user_agent: str = field(
        default_factory=lambda: os.getenv(
            "SCIENCESTR_USER_AGENT",
            "ScienceStr/0.2 (+https://github.com/aljazceru/sciencestr)",
        )
    )
    cache_db_path: str = field(
        default_factory=lambda: os.getenv("SCIENCESTR_CACHE_DB", "sciencestr_cache.db")
    )
    index_db_path: str = field(
        default_factory=lambda: os.getenv("SCIENCESTR_INDEX_DB", "sciencestr_index.db")
    )
    auto_index: bool = field(
        default_factory=lambda: _env_bool("SCIENCESTR_AUTO_INDEX", True)
    )
    cache_ttl_seconds: int = field(
        default_factory=lambda: _env_int("SCIENCESTR_CACHE_TTL", 86400)
    )
    http_timeout_seconds: float = field(
        default_factory=lambda: _env_float("SCIENCESTR_HTTP_TIMEOUT", 20.0)
    )
    pdf_max_bytes: int = field(
        default_factory=lambda: _env_int("SCIENCESTR_PDF_MAX_BYTES", 20 * 1024 * 1024)
    )
    enable_unpaywall: bool = field(
        default_factory=lambda: _env_bool("SCIENCESTR_ENABLE_UNPAYWALL", True)
    )

    # Optional provider API keys (all providers work gracefully without them)
    openalex_api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENALEX_API_KEY") or None
    )
    semantic_scholar_api_key: str | None = field(
        default_factory=lambda: os.getenv("SEMANTIC_SCHOLAR_API_KEY") or None
    )

    # OpenAI-compatible LLM settings (optional; falls back to extractive answers when unset)
    openai_api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY") or None
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )

    # HTTP server
    api_host: str = field(default_factory=lambda: os.getenv("SCIENCESTR_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("SCIENCESTR_PORT", 6000))

    # Nostr bot
    api_url: str = field(
        default_factory=lambda: os.getenv("SCIENCESTR_API_URL", "http://127.0.0.1:6000").rstrip("/")
    )
    bot_db_path: str = field(
        default_factory=lambda: os.getenv("SCIENCESTR_BOT_DB", "events.db")
    )
    nostr_relays: list[str] = field(
        default_factory=lambda: [
            r.strip()
            for r in os.getenv("NOSTR_RELAYS", ",".join(DEFAULT_RELAYS)).split(",")
            if r.strip()
        ]
    )

    @property
    def llm_configured(self) -> bool:
        return bool(self.openai_api_key)
