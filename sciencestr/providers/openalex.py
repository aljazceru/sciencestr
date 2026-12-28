"""OpenAlex provider (250M+ works, citations, and OA locations)."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

from sciencestr.models import Paper, normalize_arxiv_id, normalize_doi, normalize_pmcid
from sciencestr.providers.base import ProviderRateLimitError

_WORKS_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Reconstruct plain-text abstract from OpenAlex abstract_inverted_index."""
    if not inverted_index:
        return None
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        if not isinstance(idxs, list):
            continue
        for pos in idxs:
            if isinstance(pos, int):
                positions.append((pos, word))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positions)


def parse_openalex_work(work: dict[str, Any], rank: int = 0) -> Paper | None:
    title = (work.get("display_name") or work.get("title") or "").strip()
    if not title:
        return None

    authors: list[str] = []
    for authorship in work.get("authorships") or []:
        name = ((authorship.get("author") or {}).get("display_name") or "").strip()
        if name:
            authors.append(name)

    year = work.get("publication_year")
    if not isinstance(year, int):
        year = None

    primary = work.get("primary_location") or {}
    venue = ((primary.get("source") or {}).get("display_name") or "").strip() or None

    ids = work.get("ids") or {}
    doi = normalize_doi(work.get("doi") or ids.get("doi"))
    pmid_raw = ids.get("pmid")
    pmid = pmid_raw.rstrip("/").rsplit("/", 1)[-1] if isinstance(pmid_raw, str) and pmid_raw else None
    pmcid_raw = ids.get("pmcid")
    pmcid = normalize_pmcid(pmcid_raw.rstrip("/").rsplit("/", 1)[-1]) if isinstance(pmcid_raw, str) and pmcid_raw else None

    arxiv_id: str | None = None
    pdf_urls: list[str] = []
    html_urls: list[str] = []

    oa_info = work.get("open_access") or {}
    is_oa = bool(oa_info.get("is_oa"))
    oa_status = oa_info.get("oa_status")

    best_oa = work.get("best_oa_location") or {}
    if best_oa.get("pdf_url"):
        pdf_urls.append(best_oa["pdf_url"])
    if best_oa.get("landing_page_url"):
        html_urls.append(best_oa["landing_page_url"])

    for loc in work.get("locations") or []:
        pdf_u = loc.get("pdf_url")
        land_u = loc.get("landing_page_url")
        if pdf_u:
            pdf_urls.append(pdf_u)
        if land_u:
            if "arxiv.org/" in land_u and not arxiv_id:
                arxiv_id = normalize_arxiv_id(land_u)
            if loc.get("is_oa"):
                html_urls.append(land_u)

    if oa_info.get("oa_url"):
        oa_url = oa_info["oa_url"]
        if oa_url.lower().endswith(".pdf"):
            pdf_urls.append(oa_url)
        else:
            html_urls.append(oa_url)

    landing_url = primary.get("landing_page_url") or work.get("id")
    cited_by = work.get("cited_by_count")
    citation_count = int(cited_by) if isinstance(cited_by, int) else None

    return Paper(
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
        doi=doi,
        arxiv_id=arxiv_id,
        pmid=pmid,
        pmcid=pmcid,
        url=landing_url,
        pdf_urls=pdf_urls,
        html_urls=html_urls,
        is_open_access=is_oa or bool(pdf_urls),
        oa_status=oa_status,
        citation_count=citation_count,
        sources=["openalex"],
        relevance_score=max(0.1, 1.0 - rank * 0.05),
    )


class OpenAlexProvider:
    name = "openalex"

    def __init__(
        self,
        client: httpx.AsyncClient,
        contact_email: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._client = client
        self._contact_email = contact_email
        self._api_key = api_key

    def _base_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self._contact_email:
            params["mailto"] = self._contact_email
        if self._api_key:
            params["api_key"] = self._api_key
        return params

    async def search(self, query: str, limit: int = 10, oa_only: bool = True) -> list[Paper]:
        params = self._base_params()
        params["search"] = query
        params["per-page"] = max(1, min(limit, 25))
        if oa_only:
            params["filter"] = "is_oa:true"
        resp = await self._client.get(_WORKS_URL, params=params)
        if resp.status_code == 429:
            raise ProviderRateLimitError("OpenAlex rate limit exceeded (set OPENALEX_API_KEY for higher quota)")
        resp.raise_for_status()
        results = resp.json().get("results") or []
        papers: list[Paper] = []
        for idx, work in enumerate(results):
            paper = parse_openalex_work(work, rank=idx)
            if paper:
                papers.append(paper)
        return papers

    async def lookup(self, identifier: str) -> Paper | None:
        doi = normalize_doi(identifier)
        if not doi:
            return None
        url = f"{_WORKS_URL}/{quote('https://doi.org/' + doi, safe='')}"
        resp = await self._client.get(url, params=self._base_params())
        if resp.status_code == 404:
            return None
        if resp.status_code == 429:
            raise ProviderRateLimitError("OpenAlex rate limit exceeded")
        resp.raise_for_status()
        return parse_openalex_work(resp.json(), rank=0)
