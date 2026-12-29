"""Unit tests for LocalPaperIndex (SQLite FTS5, BM25 ranking, filters, deduplication)."""

from __future__ import annotations

from sciencestr.index import LocalPaperIndex, build_fts5_query
from sciencestr.models import FullTextResult, Paper


def _make_paper(**kwargs) -> Paper:
    defaults = {
        "title": "Default Scientific Paper",
        "authors": ["Alice Smith"],
        "year": 2024,
        "venue": "Nature",
        "abstract": "General scientific abstract.",
        "is_open_access": True,
        "sources": ["openalex"],
    }
    defaults.update(kwargs)
    return Paper(**defaults)


def test_build_fts5_query_sanitizes_punctuation():
    assert build_fts5_query("COVID-19 mRNA (LNP)") == '"COVID" AND "19" AND "mRNA" AND "LNP"'
    assert build_fts5_query('"attention mechanism" OR transformer') == '"attention mechanism" OR "transformer"'
    assert build_fts5_query("10.1038/s41586-020-2649-2") == '"10" AND "1038" AND "s41586" AND "020" AND "2649" AND "2"'
    assert build_fts5_query("quant* AND crypt*") == "quant* AND crypt*"
    assert build_fts5_query("   ") == ""


def test_bm25_title_ranks_above_abstract_and_body(tmp_path):
    idx = LocalPaperIndex(str(tmp_path / "idx.db"))
    try:
        p_body = _make_paper(
            title="General Systems Overview",
            doi="10.1000/body",
            abstract="Nothing special here.",
        )
        idx.upsert(
            p_body,
            FullTextResult(
                paper_id=p_body.canonical_id,
                text="In section three we briefly mention superconductivity in passing.",
                source="pdf",
                sections=[("Results", "In section three we briefly mention superconductivity in passing.")],
            ),
        )

        p_abs = _make_paper(
            title="Advances in Cryogenic Materials",
            doi="10.1000/abs",
            abstract="We investigate high-temperature superconductivity in cuprates.",
        )
        idx.upsert(p_abs)

        p_title = _make_paper(
            title="Room-Temperature Superconductivity in Hydrides",
            doi="10.1000/title",
            abstract="Experimental measurements of hydride phases.",
        )
        idx.upsert(p_title)

        res = idx.search("superconductivity", limit=10)
        assert res.total == 3
        ordered_dois = [h.paper.doi for h in res.hits]
        assert ordered_dois[0] == "10.1000/title"
        assert ordered_dois[1] == "10.1000/abs"
        assert ordered_dois[2] == "10.1000/body"
        assert all(h.score > 0 for h in res.hits)
        assert "<mark>" in res.hits[2].snippet.lower()
    finally:
        idx.close()


def test_deduplication_merges_metadata_and_preserves_richer_fulltext(tmp_path):
    db_file = str(tmp_path / "dedup.db")
    idx = LocalPaperIndex(db_file)
    try:
        p1 = _make_paper(
            title="Attention Is All You Need",
            authors=["Ashish Vaswani"],
            year=2017,
            arxiv_id="1706.03762v1",
            abstract="Short abstract.",
            sources=["arxiv"],
        )
        ft1 = FullTextResult(
            paper_id=p1.canonical_id,
            text="Full paper text about scaled dot-product attention and multi-head attention.",
            source="arxiv_html",
            source_url="https://arxiv.org/html/1706.03762v1",
            sections=[("Abstract", "Short abstract."), ("Model Architecture", "Multi-head attention.")],
        )
        cid1 = idx.upsert(p1, full_text=ft1)
        assert cid1 == "arxiv:1706.03762"

        # Second record arrives from Crossref/OpenAlex with DOI, more authors, and NO full text
        p2 = _make_paper(
            title="Attention Is All You Need",
            authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
            year=2017,
            doi="10.48550/arXiv.1706.03762",
            arxiv_id="1706.03762v7",
            abstract="The dominant sequence transduction models are based on complex recurrent or convolutional neural networks.",
            citation_count=120000,
            sources=["openalex"],
        )
        cid2 = idx.upsert(p2)
        assert cid2 == "doi:10.48550/arxiv.1706.03762"

        st = idx.stats()
        assert st["papers"] == 1
        assert st["full_text_papers"] == 1
        assert st["sections"] == 2

        # Lookup works by DOI, canonical_id, or arXiv ID
        rec = idx.get_paper("1706.03762")
        assert rec is not None
        assert len(rec.paper.authors) == 3
        assert rec.paper.citation_count == 120000
        assert set(rec.paper.sources) == {"arxiv", "openalex"}
        assert rec.full_text_source == "arxiv_html"
        assert "scaled dot-product attention" in rec.full_text
    finally:
        idx.close()

    # Verify persistence across reopen
    idx2 = LocalPaperIndex(db_file)
    try:
        res = idx2.search("dot-product attention")
        assert res.total == 1
        assert res.hits[0].has_full_text is True
    finally:
        idx2.close()


def test_filters_and_delete(tmp_path):
    idx = LocalPaperIndex(str(tmp_path / "filters.db"))
    try:
        p1 = _make_paper(
            title="Quantum Error Correction Codes",
            authors=["Peter Shor", "Jane Doe"],
            year=2019,
            doi="10.1000/qec1",
            sources=["arxiv"],
            is_open_access=True,
        )
        idx.upsert(
            p1,
            FullTextResult(
                paper_id=p1.canonical_id,
                text="Surface codes and stabilizer formalism for fault-tolerant quantum computing.",
                source="jats_xml",
                sections=[("Methods", "Stabilizer formalism.")],
            ),
        )

        p2 = _make_paper(
            title="Quantum Networking Protocols",
            authors=["Bob Quantum"],
            year=2023,
            doi="10.1000/qnet2",
            sources=["europepmc"],
            is_open_access=False,
        )
        idx.upsert(p2)

        assert idx.search("quantum", author="shor").total == 1
        assert idx.search("quantum", year_min=2021).total == 1
        assert idx.search("quantum", year_max=2020).total == 1
        assert idx.search("quantum", source="europepmc").total == 1
        assert idx.search("quantum", has_full_text=True).total == 1
        assert idx.search("quantum", oa_only=True).total == 1

        # Empty query browse
        browse = idx.search("", limit=10)
        assert browse.total == 2

        assert idx.delete_paper("10.1000/qec1") is True
        assert idx.delete_paper("10.1000/nonexistent") is False
        assert idx.stats()["papers"] == 1
    finally:
        idx.close()
