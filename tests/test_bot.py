"""Unit tests for Nostr bot command routing and SQLite event deduplication."""

from __future__ import annotations

import httpx

from sciencestr.bot import EventStore, handle_user_message, parse_command


def test_event_store_deduplication(tmp_path) -> None:
    store = EventStore(str(tmp_path / "events.db"))
    try:
        assert store.seen("ev1") is False
        store.mark_seen("ev1")
        assert store.seen("ev1") is True
        # Duplicate insert must not raise
        store.mark_seen("ev1")
        assert store.seen("ev1") is True
    finally:
        store.close()


def test_parse_command() -> None:
    assert parse_command("What is dark matter?") == ("ask", "What is dark matter?")
    assert parse_command("/research mRNA vaccines") == ("research", "mRNA vaccines")
    assert parse_command("/paper 10.1038/nature12373") == ("paper", "10.1038/nature12373")
    assert parse_command("/find CRISPR") == ("find", "CRISPR")
    assert parse_command("/help") == ("help", "")


def test_handle_user_message_routing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ask":
            return httpx.Response(200, text="Short grounded answer [1].")
        if request.url.path == "/research":
            return httpx.Response(200, text="Detailed multi-paper synthesis [1][2].")
        if request.url.path == "/papers/resolve":
            return httpx.Response(
                200,
                json={
                    "paper": {
                        "title": "Attention Is All You Need",
                        "authors": ["Ashish Vaswani"],
                        "year": 2017,
                        "pdf_urls": ["https://arxiv.org/pdf/1706.03762.pdf"],
                        "abstract": "Transformer architecture.",
                    }
                },
            )
        if request.url.path == "/papers/search":
            return httpx.Response(
                200,
                json={
                    "papers": [
                        {
                            "title": "CRISPR Review",
                            "year": 2024,
                            "pdf_urls": ["https://example.org/crispr.pdf"],
                        }
                    ]
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert "Short grounded answer" in handle_user_message("How do transformers work?", "http://api:6000", client=client)
        assert "Detailed multi-paper" in handle_user_message("/research transformers", "http://api:6000", client=client)
        paper_reply = handle_user_message("/paper 1706.03762", "http://api:6000", client=client)
        assert "Attention Is All You Need" in paper_reply
        assert "https://arxiv.org/pdf/1706.03762.pdf" in paper_reply
        find_reply = handle_user_message("/find CRISPR", "http://api:6000", client=client)
        assert "1. CRISPR Review (2024)" in find_reply
        assert "ScienceStr commands:" in handle_user_message("/help", "http://api:6000", client=client)
