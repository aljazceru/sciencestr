"""Unpaywall API resolver: turns DOIs into legal open-access PDF and landing URLs."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

from sciencestr.models import Paper, dedupe_urls, normalize_doi

_UNPAYWALL_URL = "https://api.unpaywall.org/v2"


def apply_unpaywall_payload(paper: Paper, payload: dict[str, Any]) -> Paper:
    """Enrich an existing Paper with Unpaywall OA locations."""
    pdf_urls: list[str] = []
    html_urls: list[str] = []

    best = payload.get("best_oa_location") or {}
    if best.get("url_for_pdf"):
        pdf_urls.append(best["url_for_pdf"])
    if best.get("url_for_landing_page"):
        html_urls.append(best["url_for_landing_page"])

    for loc in payload.get("oa_locations") or []:
        if loc.get("url_for_pdf"):
            pdf_urls.append(loc["url_for_pdf"])
        if loc.get("url_for_landing_page"):
            html_urls.append(loc["url_for_landing_page"])

    paper.pdf_urls = dedupe_urls(pdf_urls + paper.pdf_urls)
    paper.html_urls = dedupe_urls(html_urls + paper.html_urls)
    if payload.get("is_oa") or paper.pdf_urls:
        paper.is_open_access = True
    if payload.get("oa_status"):
        paper.oa_status = str(payload["oa_status"])
    if not paper.title and payload.get("title"):
        paper.title = " ".join(str(payload["title"]).split())
    if not paper.year and isinstance(payload.get("year"), int):
        paper.year = payload["year"]
    if not paper.venue and payload.get("journal_name"):
        paper.venue = str(payload["journal_name"])
    if "unpaywall" not in paper.sources:
        paper.sources.append("unpaywall")
    return paper


class UnpaywallResolver:
    name = "unpaywall"

    def __init__(self, client: httpx.AsyncClient, contact_email: str) -> None:
        self._client = client
        self._email = contact_email

    async def resolve_doi(self, doi: str) -> dict[str, Any] | None:
        norm = normalize_doi(doi)
        if not norm:
            return None
        url = f"{_UNPAYWALL_URL}/{quote(norm, safe='')}"
        resp = await self._client.get(url, params={"email": self._email})
        if resp.status_code in {404, 422}:
            return None
        resp.raise_for_status()
        return resp.json()

    async def enrich_paper(self, paper: Paper) -> Paper:
        if not paper.doi:
            return paper
        try:
            payload = await self.resolve_doi(paper.doi)
        except Exception:  # noqa: BLE001
            return paper
        if payload:
            return apply_unpaywall_payload(paper, payload)
        return paper
