"""Live end-to-end tests against real open-access scholarly APIs (run with: pytest -m live)."""

from __future__ import annotations

import pytest

from sciencestr.config import Settings
from sciencestr.pipeline import PaperPipeline
from sciencestr.qa import ScienceQAEngine


@pytest.mark.live
async def test_live_search_resolve_fulltext_and_fts5_index(tmp_path) -> None:
    cfg = Settings(
        cache_db_path=str(tmp_path / "live_cache.db"),
        index_db_path=str(tmp_path / "live_index.db"),
        openai_api_key=None,
    )
    pipe = PaperPipeline(settings=cfg)
    try:
        # 1. Live multi-provider open-access search (auto-indexes into local FTS5)
        res = await pipe.search("CRISPR Cas9 base editing", limit=5, oa_only=True)
        assert len(res.papers) >= 2
        assert any(p.is_open_access for p in res.papers)

        # 2. Live resolve of arXiv paper + BibTeX + full text
        paper = await pipe.resolve("1706.03762")
        assert paper is not None
        assert "Attention" in paper.title
        assert any("arxiv.org/pdf/1706.03762" in u for u in paper.pdf_urls)
        assert "@article{" in paper.to_bibtex() or "@misc{" in paper.to_bibtex()

        # 3. Live Europe PMC OA paper -> JATS XML full text + local FTS5 indexing
        epmc_papers = await pipe.europepmc.search("CRISPR base editing", limit=3, oa_only=True)
        pmc_paper = next((p for p in epmc_papers if p.pmcid), None)
        assert pmc_paper is not None
        ft = await pipe.get_full_text(pmc_paper)
        assert ft.source in {"europepmc_xml", "pdf", "abstract_only"}
        assert len(ft.text) > 200

        # 4. Verify local SQLite FTS5 index has indexed papers and returns BM25 hits
        local = pipe.local_search("Attention", limit=5)
        assert local.total >= 1
        assert any("Attention" in h.paper.title for h in local.hits)
        assert pipe.index.stats()["papers"] >= 3

        # 5. Live end-to-end Q&A (extractive mode)
        qa = ScienceQAEngine(pipe, settings=cfg)
        ans = await qa.answer("How does CRISPR Cas9 base editing work?", n_papers=4, n_fulltext=2)
        assert len(ans.papers) >= 1
        assert "Sources:" in ans.to_text()
    finally:
        await pipe.close()
