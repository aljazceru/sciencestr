"""Crossref Works API provider (broad cross-disciplinary DOI discovery + metadata)."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

import httpx

from sciencestr.models import Paper, normalize_doi
from sciencestr.providers.base import ProviderRateLimitError

_WORKS_URL = "https://api.crossref.org/works"
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_abstract(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = " ".join(_TAG_RE.sub(" ", raw).split())
    return cleaned or None


def parse_crossref_item(item: dict[str, Any], rank: int = 0) -> Paper | None:
    titles = item.get("title") or []
    title = " ".join(str(titles[0]).split()) if titles else ""
    if not title:
        return None

    authors: list[str] = []
    for a in item.get("author") or []:
        parts = [a.get("given"), a.get("family")]
        full = " ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())
        if not full and a.get("name"):
            full = str(a["name"]).strip()
        if full:
            authors.append(full)

    year: int | None = None
    for date_field in ("published-print", "published-online", "issued", "created"):
        parts = ((item.get(date_field) or {}).get("date-parts") or [[]])[0]
        if parts and isinstance(parts[0], int):
            year = parts[0]
            break

    containers = item.get("container-title") or []
    venue = str(containers[0]).strip() if containers else None
    doi = normalize_doi(item.get("DOI"))
    url = item.get("URL") or (f"https://doi.org/{doi}" if doi else None)

    pdf_urls: list[str] = []
    for link in item.get("link") or []:
        ctype = (link.get("content-type") or "").lower()
        href = (link.get("URL") or "").strip()
        if href and "pdf" in ctype:
            pdf_urls.append(href)

    cited_by = item.get("is-referenced-by-count")
    citation_count = int(cited_by) if isinstance(cited_by, int) else None

    return Paper(
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        abstract=_clean_abstract(item.get("abstract")),
        doi=doi,
        url=url,
        pdf_urls=pdf_urls,
        is_open_access=bool(pdf_urls),
        citation_count=citation_count,
        sources=["crossref"],
        relevance_score=max(0.1, 0.9 - rank * 0.05),
    )


class CrossrefProvider:
    name = "crossref"

    def __init__(self, client: httpx.AsyncClient, contact_email: str | None = None) -> None:
        self._client = client
        self._contact_email = contact_email

    def _base_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self._contact_email:
            params["mailto"] = self._contact_email
        return params

    async def search(self, query: str, limit: int = 10, oa_only: bool = True) -> list[Paper]:
        params = self._base_params()
        params["query"] = query
        params["rows"] = max(1, min(limit, 20))
        resp = await self._client.get(_WORKS_URL, params=params)
        if resp.status_code == 429:
            raise ProviderRateLimitError("Crossref rate limit exceeded")
        resp.raise_for_status()
        items = ((resp.json().get("message") or {}).get("items")) or []
        papers: list[Paper] = []
        for idx, item in enumerate(items):
            paper = parse_crossref_item(item, rank=idx)
            if paper:
                papers.append(paper)
        return papers

    async def lookup(self, identifier: str) -> Paper | None:
        doi = normalize_doi(identifier)
        if not doi:
            return None
        resp = await self._client.get(f"{_WORKS_URL}/{quote(doi, safe='')}", params=self._base_params())
        if resp.status_code == 404:
            return None
        if resp.status_code == 429:
            raise ProviderRateLimitError("Crossref rate limit exceeded")
        resp.raise_for_status()
        msg = resp.json().get("message") or {}
        return parse_crossref_item(msg, rank=0)
