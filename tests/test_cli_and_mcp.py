"""Unit tests for BibTeX/APA formatting, PDF/JATS sectioning, Web UI, library API, CLI, and MCP."""

from __future__ import annotations

import json

import pytest

from sciencestr.api import create_app
from sciencestr.cli import main as cli_main
from sciencestr.config import Settings
from sciencestr.fulltext import parse_jats_xml, split_text_into_sections
from sciencestr.index import LocalPaperIndex
from sciencestr.mcp_server import ScienceStrMCPServer
from sciencestr.models import FullTextResult, Paper
from sciencestr.pipeline import PaperPipeline


def test_bibtex_and_apa_formatting():
    paper = Paper(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
        year=2017,
        venue="NeurIPS",
        doi="10.48550/arXiv.1706.03762",
        arxiv_id="1706.03762",
    )
    bib = paper.to_bibtex()
    assert bib.startswith("@article{vaswani2017attention,")
    assert "author = {Ashish Vaswani and Noam Shazeer and Niki Parmar}" in bib
    assert "doi = {10.48550/arxiv.1706.03762}" in bib
    assert "eprint = {1706.03762}" in bib
    assert "archivePrefix = {arXiv}" in bib

    apa = paper.to_apa()
    assert "Ashish Vaswani, Noam Shazeer, & Niki Parmar (2017)." in apa
    assert "https://doi.org/10.48550/arxiv.1706.03762" in apa


def test_pdf_section_splitting_and_nested_jats():
    raw_pdf_text = (
        "Abstract\nThis paper studies neural scaling laws.\n\n"
        "1. Introduction\nScaling behavior follows predictable power laws.\n\n"
        "2. Methods\nWe trained transformers from 10M to 1B parameters.\n\n"
        "3. Results\nLoss decreases smoothly with compute.\n\n"
        "Conclusion\nCompute-optimal training reduces cost."
    )
    sections = split_text_into_sections(raw_pdf_text)
    headings = [h for h, _ in sections]
    assert "Abstract" in headings
    assert "1. Introduction" in headings
    assert "2. Methods" in headings
    assert "3. Results" in headings
    assert "Conclusion" in headings

    nested_xml = """<article>
      <front><article-meta><abstract><p>Summary of findings.</p></abstract></article-meta></front>
      <body>
        <sec>
          <title>Methods</title>
          <p>Overview of protocol.</p>
          <sec><title>Cohort</title><p>120 participants enrolled.</p></sec>
        </sec>
      </body>
    </article>"""
    full, jats_secs = parse_jats_xml(nested_xml)
    assert "Methods / Cohort" in [h for h, _ in jats_secs]
    assert "120 participants enrolled." in full


@pytest.mark.asyncio
async def test_web_ui_and_library_api_endpoints(tmp_path):
    cfg = Settings(
        cache_db_path=str(tmp_path / "cache.db"),
        index_db_path=str(tmp_path / "index.db"),
        enable_unpaywall=False,
    )
    pipe = PaperPipeline(settings=cfg)
    paper = Paper(
        title="CRISPR-Cas9 Genome Editing in Primary Cells",
        authors=["Jennifer Doudna", "Emmanuelle Charpentier"],
        year=2020,
        venue="Science",
        abstract="Programmable RNA-guided genome editing.",
        doi="10.1126/science.test123",
        is_open_access=True,
        sources=["europepmc"],
    )
    pipe.index.upsert(
        paper,
        FullTextResult(
            paper_id=paper.canonical_id,
            text="CRISPR-Cas9 enables precise double-strand cleavage guided by sgRNA.",
            source="jats_xml",
            sections=[("Abstract", "Programmable editing."), ("Results", "Double-strand cleavage.")],
        ),
    )

    app = create_app(settings=cfg, pipeline=pipe)
    try:
        client = app.test_client()

        # Web UI served at /
        r_home = await client.get("/")
        assert r_home.status_code == 200
        html = await r_home.get_data(as_text=True)
        assert "ScienceStr" in html
        assert "Local Library (FTS5)" in html

        # Health includes library stats
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        hdata = await r_health.get_json()
        assert hdata["library"]["papers"] == 1
        assert hdata["library"]["full_text_papers"] == 1

        # Library search
        r_search = await client.get("/library/search?q=cleavage&has_full_text=true")
        assert r_search.status_code == 200
        sdata = await r_search.get_json()
        assert sdata["total"] == 1
        assert sdata["hits"][0]["paper"]["doi"] == "10.1126/science.test123"

        # Library paper detail
        r_detail = await client.get("/library/papers/doi:10.1126/science.test123")
        assert r_detail.status_code == 200
        ddata = await r_detail.get_json()
        assert ddata["has_full_text"] is True
        assert len(ddata["sections"]) == 2
        assert "@article{" in ddata["bibtex"]

        # BibTeX endpoint
        r_bib = await client.get("/papers/bibtex?id=10.1126/science.test123")
        assert r_bib.status_code == 200
        bib_txt = await r_bib.get_data(as_text=True)
        assert "10.1126/science.test123" in bib_txt

        # Delete from library
        r_del = await client.delete("/library/papers/doi:10.1126/science.test123")
        assert r_del.status_code == 200
        r_stats = await client.get("/library/stats")
        assert (await r_stats.get_json())["papers"] == 0
    finally:
        await pipe.close()


def test_cli_library_commands(tmp_path, capsys):
    db_path = str(tmp_path / "cli_idx.db")
    idx = LocalPaperIndex(db_path)
    idx.upsert(
        Paper(
            title="Zero-Knowledge Proofs for Verifiable ML",
            authors=["Satoshi Researcher"],
            year=2025,
            doi="10.9999/zkml",
            abstract="Succinct proofs of neural network inference.",
            sources=["arxiv"],
        )
    )
    idx.close()

    assert cli_main(["--db", db_path, "library", "stats", "--json"]) == 0
    out_stats = json.loads(capsys.readouterr().out)
    assert out_stats["papers"] == 1

    assert cli_main(["--db", db_path, "library", "search", "verifiable", "--json"]) == 0
    out_search = json.loads(capsys.readouterr().out)
    assert out_search["total"] == 1

    assert cli_main(["--db", db_path, "library", "show", "10.9999/zkml", "--bibtex"]) == 0
    bib = capsys.readouterr().out
    assert "10.9999/zkml" in bib


@pytest.mark.asyncio
async def test_mcp_server_jsonrpc(tmp_path):
    cfg = Settings(
        cache_db_path=str(tmp_path / "mcp_cache.db"),
        index_db_path=str(tmp_path / "mcp_index.db"),
        enable_unpaywall=False,
    )
    pipe = PaperPipeline(settings=cfg)
    pipe.index.upsert(
        Paper(
            title="Confidential Computing on Modern GPUs",
            authors=["Aljaz Researcher"],
            year=2026,
            doi="10.5555/ccgpu",
            abstract="Hardware-enforced TEEs for private LLM inference.",
            sources=["arxiv"],
        )
    )
    server = ScienceStrMCPServer(pipe)
    try:
        init_resp = await server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp["result"]["serverInfo"]["name"] == "sciencestr"

        list_resp = await server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        assert {"search_papers", "resolve_paper", "get_full_text", "search_local_library", "ingest_papers", "paper_bibtex"} <= tool_names

        call_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "search_local_library", "arguments": {"query": "TEE inference"}},
            }
        )
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        assert payload["total"] == 1

        bib_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "paper_bibtex", "arguments": {"identifier": "10.5555/ccgpu"}},
            }
        )
        bib_payload = json.loads(bib_resp["result"]["content"][0]["text"])
        assert "10.5555/ccgpu" in bib_payload["bibtex"]

        # Notification returns None
        assert await server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        # Unknown method returns JSON-RPC -32601
        err_resp = await server.handle_message({"jsonrpc": "2.0", "id": 5, "method": "unknown/method"})
        assert err_resp["error"]["code"] == -32601
    finally:
        await pipe.close()
