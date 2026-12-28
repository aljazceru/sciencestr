"""Europe PMC provider (PubMed, PMC, bioRxiv/medRxiv preprints, and JATS full-text XML)."""

from __future__ import annotations

import re
from typing import Any

import httpx

from sciencestr.models import Paper, normalize_doi, normalize_pmcid
from sciencestr.providers.base import ProviderRateLimitError

_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_XML_URL_TEMPLATE = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
_TAG_RE = re.compile(r"<[^>]+>")


def _strip_tags(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = " ".join(_TAG_RE.sub(" ", text).split())
    return cleaned or None


def parse_europepmc_item(item: dict[str, Any], rank: int = 0) -> Paper | None:
    title = _strip_tags(item.get("title"))
    if not title:
        return None

    authors: list[str] = []
    author_list = (item.get("authorList") or {}).get("author") or []
    for a in author_list:
        full = a.get("fullName") or " ".join(
            p for p in [a.get("firstName"), a.get("lastName")] if p
        ).strip()
        if full:
            authors.append(full)
    if not authors and item.get("authorString"):
        authors = [a.strip().rstrip(".") for a in str(item["authorString"]).split(",") if a.strip()]

    pub_year_raw = item.get("pubYear")
    year = int(pub_year_raw) if pub_year_raw and str(pub_year_raw).isdigit() else None

    journal_info = item.get("journalInfo") or {}
    journal = (journal_info.get("journal") or {}).get("title") or item.get("journalTitle") or item.get("bookOrReportDetails", {}).get("publisher")

    doi = normalize_doi(item.get("doi"))
    pmid = str(item.get("pmid")).strip() if item.get("pmid") else None
    pmcid = normalize_pmcid(item.get("pmcid"))
    is_oa = str(item.get("isOpenAccess", "")).upper() == "Y" or bool(pmcid)

    pdf_urls: list[str] = []
    html_urls: list[str] = []
    landing_url: str | None = None
    url_entries = (item.get("fullTextUrlList") or {}).get("fullTextUrl") or []
    for entry in url_entries:
        url = (entry.get("url") or "").strip()
        if not url:
            continue
        style = (entry.get("documentStyle") or "").lower()
        availability = (entry.get("availabilityCode") or "").upper()
        if style == "pdf":
            if availability in {"OA", "F"}:
                pdf_urls.insert(0, url)
            else:
                pdf_urls.append(url)
        elif style in {"html", "doi"}:
            if availability in {"OA", "F"}:
                html_urls.append(url)
            if not landing_url:
                landing_url = url

    if pmcid and not landing_url:
        landing_url = f"https://europepmc.org/article/PMC/{pmcid}"
    elif pmid and not landing_url:
        landing_url = f"https://europepmc.org/article/MED/{pmid}"

    cited_by = item.get("citedByCount")
    citation_count = int(cited_by) if isinstance(cited_by, int) or (isinstance(cited_by, str) and cited_by.isdigit()) else None

    return Paper(
        title=title,
        authors=authors,
        year=year,
        venue=journal,
        abstract=_strip_tags(item.get("abstractText")),
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        url=landing_url,
        pdf_urls=pdf_urls,
        html_urls=html_urls,
        is_open_access=is_oa,
        oa_status="open_access" if is_oa else "closed",
        citation_count=citation_count,
        sources=["europepmc"],
        relevance_score=max(0.1, 1.0 - rank * 0.05),
    )


class EuropePMCProvider:
    name = "europepmc"

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def search(self, query: str, limit: int = 10, oa_only: bool = True) -> list[Paper]:
        q = f"({query}) AND OPEN_ACCESS:y" if oa_only else query
        params = {
            "query": q,
            "format": "json",
            "pageSize": max(1, min(limit, 25)),
            "resultType": "core",
        }
        resp = await self._client.get(_SEARCH_URL, params=params)
        if resp.status_code == 429:
            raise ProviderRateLimitError("Europe PMC rate limit exceeded")
        resp.raise_for_status()
        data = resp.json()
        results = (data.get("resultList") or {}).get("result") or []
        papers: list[Paper] = []
        for idx, item in enumerate(results):
            paper = parse_europepmc_item(item, rank=idx)
            if paper:
                papers.append(paper)
        return papers

    async def lookup(self, identifier: str) -> Paper | None:
        cleaned = identifier.strip()
        pmcid = normalize_pmcid(cleaned)
        if pmcid:
            q = f"PMCID:{pmcid}"
        elif cleaned.lower().startswith("pmid:") or cleaned.isdigit():
            pmid = cleaned.split(":", 1)[-1].strip()
            q = f"EXT_ID:{pmid} AND SRC:MED"
        else:
            doi = normalize_doi(cleaned)
            if not doi:
                return None
            q = f'DOI:"{doi}"'

        papers = await self.search(q, limit=1, oa_only=False)
        return papers[0] if papers else None

    async def fetch_fulltext_xml(self, pmcid: str) -> str | None:
        norm = normalize_pmcid(pmcid)
        if not norm:
            return None
        resp = await self._client.get(_XML_URL_TEMPLATE.format(pmcid=norm))
        if resp.status_code == 200 and resp.text.strip():
            return resp.text
        return None
