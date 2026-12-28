"""Semantic Scholar Graph API provider (optional API key, graceful 429 fallback)."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

from sciencestr.models import Paper, normalize_arxiv_id, normalize_doi, normalize_pmcid
from sciencestr.providers.base import ProviderRateLimitError

_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
_PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper"
_FIELDS = "title,authors,year,venue,abstract,externalIds,openAccessPdf,isOpenAccess,citationCount,url"


def parse_s2_paper(item: dict[str, Any], rank: int = 0) -> Paper | None:
    title = (item.get("title") or "").strip()
    if not title:
        return None
    authors = [
        (a.get("name") or "").strip()
        for a in (item.get("authors") or [])
        if (a.get("name") or "").strip()
    ]
    year = item.get("year") if isinstance(item.get("year"), int) else None
    ext = item.get("externalIds") or {}
    doi = normalize_doi(ext.get("DOI"))
    arxiv_id = normalize_arxiv_id(ext.get("ArXiv"))
    pmid = str(ext["PubMed"]).strip() if ext.get("PubMed") else None
    pmcid = normalize_pmcid(ext.get("PubMedCentral"))

    oa_pdf = (item.get("openAccessPdf") or {}).get("url")
    pdf_urls = [oa_pdf] if oa_pdf else []
    is_oa = bool(item.get("isOpenAccess")) or bool(pdf_urls)
    cited = item.get("citationCount")
    citation_count = int(cited) if isinstance(cited, int) else None

    return Paper(
        title=title,
        authors=authors,
        year=year,
        venue=(item.get("venue") or "").strip() or None,
        abstract=(item.get("abstract") or "").strip() or None,
        doi=doi,
        arxiv_id=arxiv_id,
        pmid=pmid,
        pmcid=pmcid,
        url=item.get("url"),
        pdf_urls=pdf_urls,
        is_open_access=is_oa,
        oa_status="open_access" if is_oa else "closed",
        citation_count=citation_count,
        sources=["semanticscholar"],
        relevance_score=max(0.1, 1.0 - rank * 0.05),
    )


class SemanticScholarProvider:
    name = "semanticscholar"

    def __init__(self, client: httpx.AsyncClient, api_key: str | None = None) -> None:
        self._client = client
        self._api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._api_key} if self._api_key else {}

    async def search(self, query: str, limit: int = 10, oa_only: bool = True) -> list[Paper]:
        params: dict[str, Any] = {
            "query": query,
            "limit": max(1, min(limit, 20)),
            "fields": _FIELDS,
        }
        if oa_only:
            params["openAccessPdf"] = ""
        resp = await self._client.get(_SEARCH_URL, params=params, headers=self._headers())
        if resp.status_code == 429:
            raise ProviderRateLimitError(
                "Semantic Scholar rate limit exceeded (set SEMANTIC_SCHOLAR_API_KEY for higher quota)"
            )
        resp.raise_for_status()
        data = resp.json().get("data") or []
        papers: list[Paper] = []
        for idx, item in enumerate(data):
            paper = parse_s2_paper(item, rank=idx)
            if paper:
                papers.append(paper)
        return papers

    async def lookup(self, identifier: str) -> Paper | None:
        resp = await self._client.get(
            f"{_PAPER_URL}/{quote(identifier.strip(), safe=':')}",
            params={"fields": _FIELDS},
            headers=self._headers(),
        )
        if resp.status_code == 404:
            return None
        if resp.status_code == 429:
            raise ProviderRateLimitError("Semantic Scholar rate limit exceeded")
        resp.raise_for_status()
        return parse_s2_paper(resp.json(), rank=0)
