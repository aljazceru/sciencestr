"""arXiv Atom API provider (preprints + direct PDF and HTML5 full text)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx

from sciencestr.models import Paper, normalize_arxiv_id
from sciencestr.providers.base import ProviderRateLimitError

_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def parse_arxiv_feed(xml_text: str) -> list[Paper]:
    """Parse an arXiv Atom XML response into normalized Paper objects."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    papers: list[Paper] = []
    for idx, entry in enumerate(root.findall("atom:entry", _NS)):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_NS) or "").strip()
        title = " ".join((entry.findtext("atom:title", default="", namespaces=_NS) or "").split())
        if not title or title.lower() == "error":
            continue

        arxiv_id = normalize_arxiv_id(raw_id)
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=_NS) or "").split()) or None
        published = (entry.findtext("atom:published", default="", namespaces=_NS) or "").strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None

        authors = [
            " ".join((a.findtext("atom:name", default="", namespaces=_NS) or "").split())
            for a in entry.findall("atom:author", _NS)
        ]
        authors = [a for a in authors if a]

        doi = (entry.findtext("arxiv:doi", default="", namespaces=_NS) or "").strip() or None
        journal_ref = (entry.findtext("arxiv:journal_ref", default="", namespaces=_NS) or "").strip() or None
        primary_cat_el = entry.find("arxiv:primary_category", _NS)
        primary_cat = primary_cat_el.attrib.get("term") if primary_cat_el is not None else None
        venue = journal_ref or (f"arXiv:{primary_cat}" if primary_cat else "arXiv")

        pdf_urls: list[str] = []
        landing_url: str | None = None
        for link in entry.findall("atom:link", _NS):
            href = (link.attrib.get("href") or "").strip()
            if not href:
                continue
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_urls.append(href)
            elif link.attrib.get("rel") == "alternate":
                landing_url = href

        papers.append(
            Paper(
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                abstract=summary,
                doi=doi,
                arxiv_id=arxiv_id,
                url=landing_url,
                pdf_urls=pdf_urls,
                is_open_access=True,
                oa_status="green",
                sources=["arxiv"],
                relevance_score=max(0.1, 1.0 - idx * 0.05),
            )
        )
    return papers


class ArxivProvider:
    name = "arxiv"

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def search(self, query: str, limit: int = 10, oa_only: bool = True) -> list[Paper]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max(1, min(limit, 25)),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        resp = await self._client.get(_ARXIV_API_URL, params=params)
        if resp.status_code == 429:
            raise ProviderRateLimitError("arXiv rate limit exceeded")
        resp.raise_for_status()
        return parse_arxiv_feed(resp.text)

    async def lookup(self, identifier: str) -> Paper | None:
        arxiv_id = normalize_arxiv_id(identifier)
        if not arxiv_id:
            return None
        resp = await self._client.get(_ARXIV_API_URL, params={"id_list": arxiv_id, "max_results": 1})
        if resp.status_code == 429:
            raise ProviderRateLimitError("arXiv rate limit exceeded")
        resp.raise_for_status()
        papers = parse_arxiv_feed(resp.text)
        return papers[0] if papers else None
