"""Unit tests for models, normalization, TTL cache, chunking, and BM25 ranking."""

from __future__ import annotations

import time

from sciencestr.cache import TTLCache
from sciencestr.chunking import build_chunks_for_paper, rank_chunks_bm25, split_text_into_chunks
from sciencestr.models import (
    FullTextResult,
    Paper,
    normalize_arxiv_id,
    normalize_doi,
    normalize_pmcid,
)


def test_identifier_normalization() -> None:
    assert normalize_doi("https://doi.org/10.1038/Nature12373.") == "10.1038/nature12373"
    assert normalize_doi("doi:10.1145/3292500.3330919") == "10.1145/3292500.3330919"
    assert normalize_arxiv_id("https://arxiv.org/pdf/1706.03762v7.pdf") == "1706.03762v7"
    assert normalize_arxiv_id("arXiv:2401.00001") == "2401.00001"
    assert normalize_pmcid("123456") == "PMC123456"
    assert normalize_pmcid("pmc98765") == "PMC98765"
    assert normalize_pmcid("not-a-pmc") is None


def test_paper_merge_and_citation() -> None:
    p1 = Paper(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=2017,
        arxiv_id="1706.03762",
        sources=["arxiv"],
    )
    p2 = Paper(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit"],
        venue="NeurIPS",
        doi="10.48550/arXiv.1706.03762",
        abstract="The dominant sequence transduction models are based on complex recurrent or convolutional neural networks.",
        citation_count=120000,
        sources=["openalex"],
    )
    p1.merge_from(p2)
    assert p1.doi == "10.48550/arxiv.1706.03762"
    assert p1.citation_count == 120000
    assert len(p1.authors) == 4
    assert p1.sources == ["arxiv", "openalex"]
    assert "https://arxiv.org/pdf/1706.03762.pdf" in p1.pdf_urls
    citation = p1.citation_line(1)
    assert "[1] Attention Is All You Need" in citation
    assert "et al." in citation
    assert "https://arxiv.org/pdf/1706.03762.pdf" in citation


def test_ttl_cache_roundtrip_and_expiry(tmp_path) -> None:
    cache = TTLCache(db_path=str(tmp_path / "cache.db"), default_ttl=60)
    try:
        assert cache.get("missing") is None
        cache.set("k1", {"hello": "world"}, ttl=60)
        assert cache.get("k1") == {"hello": "world"}
        assert cache.stats()["active_entries"] == 1

        cache.set("k_short", [1, 2, 3], ttl=1)
        time.sleep(1.05)
        assert cache.get("k_short") is None
    finally:
        cache.close()


def test_chunking_and_bm25_ranking() -> None:
    long_text = "\n\n".join(
        [f"Paragraph {i}: CRISPR Cas9 enables targeted genome editing in mammalian cells." for i in range(15)]
    )
    pieces = split_text_into_chunks(long_text, max_chars=250, overlap_chars=40)
    assert len(pieces) >= 3
    assert all(len(p) <= 260 for p in pieces)

    p_crispr = Paper(title="CRISPR-Cas9 Genome Editing", arxiv_id="2401.00001")
    p_astro = Paper(title="Exoplanet Atmospheres", arxiv_id="2401.00002")

    ft_crispr = FullTextResult(
        paper_id=p_crispr.canonical_id,
        text="CRISPR-Cas9 uses guide RNA to direct Cas9 nuclease to cut DNA at specific loci.",
        source="europepmc_xml",
        sections=[
            ("Introduction", "CRISPR-Cas9 uses guide RNA to direct Cas9 nuclease to cut DNA at specific loci."),
            ("References", "Should be skipped in chunking."),
        ],
    )
    ft_astro = FullTextResult(
        paper_id=p_astro.canonical_id,
        text="Transmission spectroscopy measures absorption lines in hot Jupiter atmospheres.",
        source="abstract_only",
        sections=[("Abstract", "Transmission spectroscopy measures absorption lines in hot Jupiter atmospheres.")],
    )

    chunks = build_chunks_for_paper(p_crispr, ft_crispr) + build_chunks_for_paper(p_astro, ft_astro)
    assert all(c.section != "References" for c in chunks)

    ranked = rank_chunks_bm25("How does CRISPR Cas9 guide RNA cut DNA?", chunks, top_k=2)
    assert ranked[0].paper.title == "CRISPR-Cas9 Genome Editing"
    assert ranked[0].score > ranked[1].score
