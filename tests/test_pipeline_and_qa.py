"""Mocked end-to-end tests for PaperPipeline and ScienceQAEngine."""

from __future__ import annotations

import httpx

from sciencestr.cache import TTLCache
from sciencestr.config import Settings
from sciencestr.pipeline import PaperPipeline
from sciencestr.qa import ScienceQAEngine

_ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <published>2017-06-12T17:57:34Z</published>
    <title>Attention Is All You Need</title>
    <summary>The Transformer relies entirely on self-attention mechanisms to compute representations.</summary>
    <author><name>Ashish Vaswani</name></author>
    <arxiv:doi>10.48550/arXiv.1706.03762</arxiv:doi>
    <arxiv:primary_category term="cs.CL"/>
    <link title="pdf" href="https://arxiv.org/pdf/1706.03762v7.pdf" rel="related" type="application/pdf"/>
  </entry>
</feed>
"""


def _mock_transport(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "export.arxiv.org" in url:
        return httpx.Response(200, text=_ARXIV_FEED, headers={"content-type": "application/atom+xml"})
    if "api.openalex.org" in url:
        return httpx.Response(429, json={"error": "rate_limit"})
    if "api.semanticscholar.org" in url:
        return httpx.Response(429, json={"message": "Too Many Requests"})
    if "ebi.ac.uk/europepmc/webservices/rest/search" in url:
        return httpx.Response(
            200,
            json={
                "resultList": {
                    "result": [
                        {
                            "title": "Self-Attention in Biomedical Sequence Modeling",
                            "pubYear": "2023",
                            "doi": "10.1093/bioinf/btad001",
                            "pmcid": "PMC10000001",
                            "isOpenAccess": "Y",
                            "abstractText": "Self-attention captures long-range dependencies in protein sequences.",
                        }
                    ]
                }
            },
        )
    if "PMC10000001/fullTextXML" in url:
        body = "Self-attention captures long-range dependencies across amino acid residues. " * 12
        xml = f"<article><body><sec><title>Results</title><p>{body}</p></sec></body></article>"
        return httpx.Response(200, text=xml, headers={"content-type": "application/xml"})
    if "api.crossref.org" in url:
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "title": ["Attention Is All You Need"],
                            "DOI": "10.48550/arXiv.1706.03762",
                            "is-referenced-by-count": 95000,
                        }
                    ]
                }
            },
        )
    if "api.unpaywall.org" in url:
        return httpx.Response(
            200,
            json={
                "is_oa": True,
                "oa_status": "green",
                "best_oa_location": {"url_for_pdf": "https://arxiv.org/pdf/1706.03762.pdf"},
            },
        )
    if "api.openai.com/v1/chat/completions" in url:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Transformers replace recurrence with self-attention [1], which also models long-range protein dependencies [2]."
                        }
                    }
                ]
            },
        )
    return httpx.Response(404)


async def test_pipeline_search_deduplicates_and_degrades_gracefully(tmp_path) -> None:
    cfg = Settings(cache_db_path=str(tmp_path / "c.db"), openai_api_key=None)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport)) as client:
        cache = TTLCache(str(tmp_path / "c.db"))
        pipe = PaperPipeline(settings=cfg, client=client, cache=cache)
        try:
            res = await pipe.search("self attention transformers", limit=5)
            assert res.provider_status["openalex"] == "rate_limited"
            assert res.provider_status["semanticscholar"] == "rate_limited"
            assert res.provider_status["arxiv"].startswith("ok")
            assert len(res.papers) == 2

            # Deduplicated arXiv + Crossref record should carry citation_count from Crossref AND arxiv_id from arXiv
            transformer = next(p for p in res.papers if "Attention Is All You Need" in p.title)
            assert transformer.citation_count == 95000
            assert transformer.arxiv_id == "1706.03762v7"
            assert "arxiv" in transformer.sources and "crossref" in transformer.sources

            # Second identical call hits SQLite cache
            res2 = await pipe.search("self attention transformers", limit=5)
            assert len(res2.papers) == 2
        finally:
            cache.close()


async def test_qa_engine_extractive_and_llm_modes(tmp_path) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport)) as client:
        # 1. Extractive mode (no OPENAI_API_KEY)
        cfg_ext = Settings(cache_db_path=str(tmp_path / "ext.db"), openai_api_key=None)
        cache_ext = TTLCache(str(tmp_path / "ext.db"))
        pipe_ext = PaperPipeline(settings=cfg_ext, client=client, cache=cache_ext)
        qa_ext = ScienceQAEngine(pipe_ext, settings=cfg_ext)
        ans_ext = await qa_ext.answer("How does self-attention work?")
        assert ans_ext.mode == "extractive"
        assert len(ans_ext.papers) >= 1
        assert "Sources:" in ans_ext.to_text()
        cache_ext.close()

        # 2. LLM mode (with OPENAI_API_KEY)
        cfg_llm = Settings(cache_db_path=str(tmp_path / "llm.db"), openai_api_key="test-key")
        cache_llm = TTLCache(str(tmp_path / "llm.db"))
        pipe_llm = PaperPipeline(settings=cfg_llm, client=client, cache=cache_llm)
        qa_llm = ScienceQAEngine(pipe_llm, settings=cfg_llm)
        ans_llm = await qa_llm.answer("How does self-attention work?")
        assert ans_llm.mode == "llm"
        assert "[1]" in ans_llm.answer
        assert "Sources:" in ans_llm.to_text()
        cache_llm.close()
