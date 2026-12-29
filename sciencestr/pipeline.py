"""Multi-source open-access paper search, deduplication, enrichment, and retrieval pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
from typing import Any

import httpx

from sciencestr.cache import TTLCache
from sciencestr.config import Settings
from sciencestr.fulltext import FullTextFetcher
from sciencestr.index import LocalPaperIndex, LocalSearchResponse
from sciencestr.models import (
    FullTextResult,
    Paper,
    SearchResponse,
    normalize_arxiv_id,
    normalize_doi,
    normalize_pmcid,
    normalize_title,
)
from sciencestr.providers import (
    ArxivProvider,
    CrossrefProvider,
    EuropePMCProvider,
    OpenAlexProvider,
    SemanticScholarProvider,
    UnpaywallResolver,
)
from sciencestr.providers.base import ProviderRateLimitError

logger = logging.getLogger(__name__)

_ARXIV_ID_RE = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+/\d{7}(?:v\d+)?)$", re.IGNORECASE)
_DOI_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)?(10\.\d{4,9}/\S+)$", re.IGNORECASE)


def _paper_from_dict(data: dict[str, Any]) -> Paper:
    allowed = {
        "title", "authors", "year", "venue", "abstract", "doi", "arxiv_id",
        "pmid", "pmcid", "url", "pdf_urls", "html_urls", "is_open_access",
        "oa_status", "citation_count", "sources", "relevance_score",
    }
    return Paper(**{k: v for k, v in data.items() if k in allowed})


def deduplicate_papers(papers: list[Paper]) -> list[Paper]:
    """Merge duplicate records across providers by DOI, arXiv ID, PMCID, PMID, or title."""
    merged: list[Paper] = []
    by_key: dict[str, Paper] = {}

    for paper in papers:
        keys: list[str] = []
        if paper.doi:
            keys.append(f"doi:{paper.doi}")
        if paper.arxiv_id:
            keys.append(f"arxiv:{paper.arxiv_id.split('v')[0]}")
        if paper.pmcid:
            keys.append(f"pmcid:{paper.pmcid}")
        if paper.pmid:
            keys.append(f"pmid:{paper.pmid}")
        norm_t = normalize_title(paper.title)
        if len(norm_t) >= 15:
            keys.append(f"title:{norm_t}")

        existing: Paper | None = None
        for k in keys:
            if k in by_key:
                existing = by_key[k]
                break

        if existing is not None:
            existing.merge_from(paper)
            for k in keys:
                by_key[k] = existing
        else:
            merged.append(paper)
            for k in keys:
                by_key[k] = paper
    return merged


def rank_papers(papers: list[Paper], query: str) -> list[Paper]:
    """Score papers by relevance, query-term overlap, OA full-text availability, and citations."""
    q_terms = set(re.findall(r"[a-z0-9]{3,}", query.lower()))

    def _score(p: Paper) -> float:
        score = p.relevance_score
        title_terms = set(re.findall(r"[a-z0-9]{3,}", p.title.lower()))
        if q_terms:
            overlap = len(q_terms & title_terms) / len(q_terms)
            score += overlap * 1.2
        if p.pdf_urls or p.pmcid or p.arxiv_id:
            score += 0.35
        elif p.is_open_access:
            score += 0.15
        if p.abstract:
            score += 0.15
        if p.citation_count and p.citation_count > 0:
            score += min(0.4, math.log10(p.citation_count + 1) * 0.1)
        if len(p.sources) > 1:
            score += 0.15
        return score

    return sorted(papers, key=_score, reverse=True)


class PaperPipeline:
    """Orchestrates open-access paper search, identifier resolution, and full-text retrieval."""

    DEFAULT_SOURCES = ("arxiv", "europepmc", "openalex", "crossref", "semanticscholar")

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
        cache: TTLCache | None = None,
        index: LocalPaperIndex | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.http_timeout_seconds),
            headers={"User-Agent": self.settings.user_agent},
            follow_redirects=True,
        )
        self._owns_cache = cache is None
        self.cache = cache or TTLCache(
            db_path=self.settings.cache_db_path,
            default_ttl=self.settings.cache_ttl_seconds,
        )
        self._owns_index = index is None
        self.index = index or LocalPaperIndex(db_path=self.settings.index_db_path)

        self.arxiv = ArxivProvider(self.client)
        self.europepmc = EuropePMCProvider(self.client)
        self.openalex = OpenAlexProvider(
            self.client,
            contact_email=self.settings.contact_email,
            api_key=self.settings.openalex_api_key,
        )
        self.crossref = CrossrefProvider(
            self.client,
            contact_email=self.settings.contact_email,
        )
        self.semanticscholar = SemanticScholarProvider(
            self.client,
            api_key=self.settings.semantic_scholar_api_key,
        )
        self.unpaywall = UnpaywallResolver(
            self.client,
            contact_email=self.settings.contact_email,
        )
        self.providers = {
            "arxiv": self.arxiv,
            "europepmc": self.europepmc,
            "openalex": self.openalex,
            "crossref": self.crossref,
            "semanticscholar": self.semanticscholar,
        }
        self.fulltext = FullTextFetcher(
            client=self.client,
            europepmc=self.europepmc,
            max_pdf_bytes=self.settings.pdf_max_bytes,
            unpaywall=self.unpaywall if self.settings.enable_unpaywall else None,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()
        if self._owns_cache:
            self.cache.close()
        if self._owns_index:
            self.index.close()

    async def search(
        self,
        query: str,
        limit: int = 10,
        oa_only: bool = True,
        sources: list[str] | None = None,
        enrich_oa: bool = True,
    ) -> SearchResponse:
        cleaned_query = " ".join(query.split())
        if not cleaned_query:
            return SearchResponse(query="", papers=[], provider_status={})

        chosen = [s for s in (sources or list(self.DEFAULT_SOURCES)) if s in self.providers]
        if not chosen:
            chosen = list(self.DEFAULT_SOURCES)

        cache_key = "search:" + hashlib.sha256(
            f"{cleaned_query.lower()}|{limit}|{oa_only}|{','.join(sorted(chosen))}|{enrich_oa}".encode()
        ).hexdigest()
        cached = self.cache.get(cache_key)
        if cached is not None:
            return SearchResponse(
                query=cleaned_query,
                papers=[_paper_from_dict(p) for p in cached.get("papers", [])],
                provider_status=cached.get("provider_status", {}),
            )

        per_source = max(3, min(limit, 12))
        provider_status: dict[str, str] = {}

        async def _run_provider(name: str) -> list[Paper]:
            provider = self.providers[name]
            try:
                res = await provider.search(cleaned_query, limit=per_source, oa_only=oa_only)
                provider_status[name] = f"ok ({len(res)})"
                return res
            except ProviderRateLimitError:
                provider_status[name] = "rate_limited"
                logger.info("Provider %s rate-limited for query %r", name, cleaned_query)
                return []
            except Exception as exc:  # noqa: BLE001
                provider_status[name] = f"error: {type(exc).__name__}"
                logger.warning("Provider %s failed for query %r: %s", name, cleaned_query, exc)
                return []

        results = await asyncio.gather(*(_run_provider(name) for name in chosen))
        all_papers = [p for batch in results for p in batch]
        merged = deduplicate_papers(all_papers)

        # Enrich top papers that have a DOI but no direct PDF URL yet via Unpaywall
        if enrich_oa and self.settings.enable_unpaywall:
            to_enrich = [p for p in merged if p.doi and not p.pdf_urls and not p.pmcid][:6]
            if to_enrich:
                await asyncio.gather(*(self.unpaywall.enrich_paper(p) for p in to_enrich))

        if oa_only:
            oa_papers = [p for p in merged if p.is_open_access or p.pdf_urls or p.pmcid or p.arxiv_id]
            # Keep fallback papers only if zero OA papers were found
            if oa_papers:
                merged = oa_papers

        ranked = rank_papers(merged, cleaned_query)[:limit]

        self.cache.set(
            cache_key,
            {
                "papers": [p.to_dict() for p in ranked],
                "provider_status": provider_status,
            },
            ttl=min(self.settings.cache_ttl_seconds, 3600),
        )
        if self.settings.auto_index:
            for paper in ranked:
                self.index.upsert(paper)
        return SearchResponse(query=cleaned_query, papers=ranked, provider_status=provider_status)

    async def resolve(self, identifier: str) -> Paper | None:
        """Resolve a DOI, arXiv ID, PMCID, or PMID across providers + Unpaywall."""
        raw = identifier.strip()
        if not raw:
            return None

        cache_key = f"resolve:{raw.lower()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return _paper_from_dict(cached)

        candidates: list[Paper] = []

        async def _safe_lookup(provider_name: str, ident: str) -> Paper | None:
            try:
                return await self.providers[provider_name].lookup(ident)
            except Exception as exc:  # noqa: BLE001
                logger.info("Lookup %s failed on %s: %s", ident, provider_name, exc)
                return None

        if _ARXIV_ID_RE.match(raw) or "arxiv.org/" in raw.lower():
            aid = normalize_arxiv_id(raw) or raw
            found = await asyncio.gather(
                _safe_lookup("arxiv", aid),
                _safe_lookup("semanticscholar", f"ARXIV:{aid}"),
            )
            candidates.extend(p for p in found if p is not None)
        elif normalize_pmcid(raw) or raw.lower().startswith("pmid:") or raw.isdigit():
            found = await asyncio.gather(
                _safe_lookup("europepmc", raw),
            )
            candidates.extend(p for p in found if p is not None)
        elif _DOI_RE.match(raw):
            doi = normalize_doi(raw) or raw
            found = await asyncio.gather(
                _safe_lookup("openalex", doi),
                _safe_lookup("europepmc", doi),
                _safe_lookup("crossref", doi),
                _safe_lookup("semanticscholar", f"DOI:{doi}"),
            )
            candidates.extend(p for p in found if p is not None)
        else:
            # Generic fallback: try DOI lookup, then search top-1
            found = await asyncio.gather(
                _safe_lookup("europepmc", raw),
                _safe_lookup("crossref", raw),
            )
            candidates.extend(p for p in found if p is not None)

        if not candidates:
            return None

        merged = deduplicate_papers(candidates)[0]
        if merged.doi and self.settings.enable_unpaywall:
            await self.unpaywall.enrich_paper(merged)

        self.cache.set(cache_key, merged.to_dict())
        if self.settings.auto_index:
            self.index.upsert(merged)
        return merged

    async def get_full_text(self, paper: Paper) -> FullTextResult:
        """Fetch and cache extracted full text for a Paper."""
        cache_key = f"fulltext:{paper.canonical_id}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return FullTextResult(
                paper_id=cached["paper_id"],
                text=cached["text"],
                source=cached["source"],
                source_url=cached.get("source_url"),
                sections=[(s["heading"], s["text"]) for s in cached.get("sections", [])],
            )

        result = await self.fulltext.fetch(paper)
        if result.text:
            self.cache.set(cache_key, result.to_dict())
        if self.settings.auto_index:
            self.index.upsert(paper, full_text=result if result.text else None)
        return result

    def local_search(
        self,
        query: str = "",
        *,
        limit: int = 20,
        offset: int = 0,
        author: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        source: str | None = None,
        oa_only: bool = False,
        has_full_text: bool = False,
    ) -> LocalSearchResponse:
        """Query the local SQLite FTS5 scholarly library."""
        return self.index.search(
            query,
            limit=limit,
            offset=offset,
            author=author,
            year_min=year_min,
            year_max=year_max,
            source=source,
            oa_only=oa_only,
            has_full_text=has_full_text,
        )

    async def ingest(
        self,
        *,
        query: str | None = None,
        identifiers: list[str] | None = None,
        limit: int = 10,
        oa_only: bool = True,
        sources: list[str] | None = None,
        fetch_fulltext: bool = True,
        max_concurrency: int = 4,
    ) -> dict[str, Any]:
        """Fetch papers by query and/or identifiers, extract OA full text, and index locally."""
        papers: list[Paper] = []
        provider_status: dict[str, str] = {}

        if query and query.strip():
            search_res = await self.search(
                query=query.strip(),
                limit=limit,
                oa_only=oa_only,
                sources=sources,
            )
            papers.extend(search_res.papers)
            provider_status.update(search_res.provider_status)

        if identifiers:
            resolved = await asyncio.gather(*(self.resolve(ident) for ident in identifiers))
            papers.extend(p for p in resolved if p is not None)

        unique_papers = deduplicate_papers(papers)
        sem = asyncio.Semaphore(max(1, max_concurrency))
        fulltext_fetched = 0
        indexed_ids: list[str] = []

        async def _index_one(paper: Paper) -> tuple[str, bool]:
            ft: FullTextResult | None = None
            got_ft = False
            if fetch_fulltext:
                async with sem:
                    ft = await self.get_full_text(paper)
                    got_ft = ft.source in {"europepmc_xml", "jats_xml", "arxiv_html", "pdf"}
            cid = self.index.upsert(paper, full_text=ft if (ft and ft.text) else None)
            return cid, got_ft

        outcomes = await asyncio.gather(*(_index_one(p) for p in unique_papers))
        for cid, got_ft in outcomes:
            indexed_ids.append(cid)
            if got_ft:
                fulltext_fetched += 1

        return {
            "ingested": len(indexed_ids),
            "full_text_extracted": fulltext_fetched,
            "paper_ids": indexed_ids,
            "provider_status": provider_status,
            "library_stats": self.index.stats(),
        }
