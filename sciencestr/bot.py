"""Modernized Nostr bot client for ScienceStr with event deduplication and command routing."""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from typing import Any

import httpx

from sciencestr.config import Settings

logger = logging.getLogger(__name__)


class EventStore:
    """SQLite store for deduplicating Nostr events received across multiple relays."""

    def __init__(self, db_path: str = "events.db") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def seen(self, event_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM events WHERE id = ?", (str(event_id),)
        ).fetchone()
        return row is not None

    def mark_seen(self, event_id: str) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO events (id, created_at) VALUES (?, ?)",
            (str(event_id), time.time()),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def parse_command(message: str) -> tuple[str, str]:
    """Parse an incoming DM into (command, argument).

    Supported commands:
      - /research <question>
      - /paper <doi|arxiv|pmcid|pmid>
      - /find <query>
      - /help
      - <question> (defaults to /ask)
    """
    cleaned = message.strip()
    if not cleaned:
        return "help", ""
    lower = cleaned.lower()
    if lower in {"/help", "help"}:
        return "help", ""
    for prefix, cmd in (
        ("/research ", "research"),
        ("/paper ", "paper"),
        ("/find ", "find"),
        ("/ask ", "ask"),
    ):
        if lower.startswith(prefix):
            return cmd, cleaned[len(prefix) :].strip()
    return "ask", cleaned


def _format_paper_card(paper: dict[str, Any]) -> str:
    title = paper.get("title") or "Untitled"
    authors = paper.get("authors") or []
    author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    year = paper.get("year") or "n.d."
    venue = paper.get("venue")
    header = f"{title} ({author_str + '; ' if author_str else ''}{year}{'; ' + venue if venue else ''})"
    lines = [header]
    if paper.get("doi"):
        lines.append(f"DOI: https://doi.org/{paper['doi']}")
    if paper.get("pdf_urls"):
        lines.append(f"OA PDF: {paper['pdf_urls'][0]}")
    elif paper.get("best_access_url"):
        lines.append(f"Link: {paper['best_access_url']}")
    if paper.get("abstract"):
        abstract = str(paper["abstract"])
        if len(abstract) > 500:
            abstract = abstract[:499].rsplit(" ", 1)[0] + "…"
        lines.append(f"\nAbstract: {abstract}")
    return "\n".join(lines)


def handle_user_message(
    message: str,
    api_url: str,
    client: httpx.Client | None = None,
) -> str:
    """Route a user question or command to the ScienceStr HTTP API."""
    cmd, arg = parse_command(message)
    if cmd == "help" or not arg:
        return (
            "ScienceStr commands:\n"
            "• <question> — concise open-access paper answer with citations\n"
            "• /research <question> — deeper multi-paper synthesis\n"
            "• /find <topic> — list top open-access papers with PDF links\n"
            "• /paper <DOI | arXiv ID | PMCID | PMID> — resolve paper metadata & OA PDF"
        )

    owns_client = client is None
    http = client or httpx.Client(timeout=60.0)
    base = api_url.rstrip("/")
    try:
        if cmd == "ask":
            resp = http.get(f"{base}/ask", params={"query": arg})
            if resp.status_code == 200:
                return resp.text
            return f"ScienceStr API error ({resp.status_code}): {resp.text[:200]}"

        if cmd == "research":
            resp = http.get(f"{base}/research", params={"query": arg})
            if resp.status_code == 200:
                return resp.text
            return f"ScienceStr API error ({resp.status_code}): {resp.text[:200]}"

        if cmd == "paper":
            resp = http.get(f"{base}/papers/resolve", params={"id": arg})
            if resp.status_code == 200:
                return _format_paper_card(resp.json().get("paper") or {})
            if resp.status_code == 404:
                return f"No paper found for identifier: {arg}"
            return f"ScienceStr API error ({resp.status_code}): {resp.text[:200]}"

        if cmd == "find":
            resp = http.get(f"{base}/papers/search", params={"query": arg, "limit": 5})
            if resp.status_code != 200:
                return f"ScienceStr API error ({resp.status_code}): {resp.text[:200]}"
            papers = resp.json().get("papers") or []
            if not papers:
                return f"No open-access papers found for: {arg}"
            lines = [f"Top open-access papers for: {arg}"]
            for idx, p in enumerate(papers, start=1):
                year = p.get("year") or "n.d."
                link = (p.get("pdf_urls") or [None])[0] or p.get("best_access_url") or p.get("url") or ""
                lines.append(f"{idx}. {p.get('title')} ({year}) — {link}")
            return "\n".join(lines)

        return "Unsupported command. Send /help for usage."
    except Exception as exc:
        logger.exception("Error querying ScienceStr API")
        return f"Could not reach ScienceStr API: {exc}"
    finally:
        if owns_client:
            http.close()


def _load_nostr_private_key() -> str:
    env_key = os.getenv("NOSTR_PRIVATE_KEY") or os.getenv("NOSTR_KEY")
    if env_key:
        return env_key.strip()
    try:
        import settings as legacy_settings  # type: ignore[import-not-found]

        key = getattr(legacy_settings, "NOSTR_KEY", "")
        if key:
            return str(key).strip()
    except ImportError:
        pass
    raise RuntimeError(
        "Missing Nostr private key: set NOSTR_PRIVATE_KEY env var (or define NOSTR_KEY in settings.py)"
    )


def run_bot(settings: Settings | None = None) -> None:
    """Connect to Nostr relays and answer NIP-04 direct messages via ScienceStr API."""
    from nostr_sdk import (  # type: ignore[import-not-found]
        Client,
        EventBuilder,
        Filter,
        HandleNotification,
        Keys,
        Kind,
        LogLevel,
        SecretKey,
        Timestamp,
        init_logger,
        nip04_decrypt,
    )

    cfg = settings or Settings()
    init_logger(LogLevel.INFO)

    raw_key = _load_nostr_private_key()
    sk = SecretKey.parse(raw_key) if hasattr(SecretKey, "parse") else SecretKey.from_hex(raw_key)
    keys = Keys(sk)
    pk = keys.public_key()
    print(f"ScienceStr bot public key: {pk.to_bech32()}")

    store = EventStore(cfg.bot_db_path)
    http = httpx.Client(timeout=60.0)

    client = Client(keys)
    for relay in cfg.nostr_relays:
        client.add_relay(relay)
    client.connect()

    dm_kind = Kind(4) if callable(Kind) else 4
    dm_filter = Filter().pubkey(pk).kind(dm_kind).since(Timestamp.now())
    client.subscribe([dm_filter])

    class NotificationHandler(HandleNotification):
        def handle(self, relay_url, subscription_id, event=None):  # type: ignore[no-untyped-def]
            # Support both nostr-sdk 0.x (relay_url, event) and newer (relay_url, sub_id, event)
            ev = event if event is not None else subscription_id
            ev_id = ev.id().to_hex() if hasattr(ev.id(), "to_hex") else str(ev.id())
            if store.seen(ev_id):
                return
            store.mark_seen(ev_id)
            try:
                msg = nip04_decrypt(sk, ev.pubkey(), ev.content())
                logger.info("Received DM from %s via %s: %s", ev.pubkey(), relay_url, msg)
                reply = handle_user_message(msg, cfg.api_url, client=http)
                reply_ev = EventBuilder.encrypted_direct_msg(
                    keys, ev.pubkey(), reply, ev.id()
                ).to_event(keys)
                client.send_event(reply_ev)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to handle DM %s: %s", ev_id, exc)

        def handle_msg(self, relay_url, msg):  # type: ignore[no-untyped-def]
            return None

    client.handle_notifications(NotificationHandler())
    try:
        while True:
            time.sleep(5.0)
    finally:
        http.close()
        store.close()
