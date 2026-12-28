"""Unit tests for JATS XML, arXiv HTML5, PDF extraction, URL safety, and full-text waterfall."""

from __future__ import annotations

import httpx

from sciencestr.fulltext import (
    FullTextFetcher,
    is_safe_public_http_url,
    parse_arxiv_html,
    parse_jats_xml,
)
from sciencestr.models import Paper
from sciencestr.providers.europepmc import EuropePMCProvider

_SAMPLE_JATS = """<?xml version="1.0" encoding="UTF-8"?>
<article>
  <front>
    <article-meta>
      <abstract><p>Base editing converts C to T without double-strand breaks.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec>
      <title>Introduction</title>
      <p>CRISPR-Cas9 revolutionized genome engineering across organisms. """ + ("Detail text. " * 25) + """</p>
    </sec>
    <sec>
      <title>Results</title>
      <p>We achieved 85 percent editing efficiency with minimal indels.</p>
    </sec>
  </body>
</article>
"""

_SAMPLE_ARXIV_HTML = """<!DOCTYPE html>
<html><body><article>
  <div class="ltx_abstract"><h6>Abstract</h6><p>Transformers rely purely on self-attention.</p></div>
  <section class="ltx_section">
    <h2>1 Introduction</h2>
    <p class="ltx_p">Recurrent models factor computation along symbol positions. """ + ("More context. " * 25) + """</p>
  </section>
</article></body></html>
"""


def test_safe_public_url_guard() -> None:
    assert is_safe_public_http_url("https://arxiv.org/pdf/1706.03762.pdf") is True
    assert is_safe_public_http_url("http://127.0.0.1:6000/secret") is False
    assert is_safe_public_http_url("http://169.254.169.254/latest/meta-data") is False
    assert is_safe_public_http_url("http://10.0.0.1/internal.pdf") is False
    assert is_safe_public_http_url("file:///etc/passwd") is False


def test_parse_jats_xml_and_arxiv_html() -> None:
    text, sections = parse_jats_xml(_SAMPLE_JATS)
    assert "Base editing converts C to T" in text
    assert [h for h, _ in sections] == ["Abstract", "Introduction", "Results"]

    htext, hsections = parse_arxiv_html(_SAMPLE_ARXIV_HTML)
    assert "Transformers rely purely on self-attention" in htext
    assert [h for h, _ in hsections] == ["Abstract", "1 Introduction"]


async def test_fulltext_waterfall_prefers_jats_then_arxiv_html_then_abstract() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "PMC999/fullTextXML" in str(request.url):
            return httpx.Response(200, text=_SAMPLE_JATS, headers={"content-type": "application/xml"})
        if "arxiv.org/html/2401.00001" in str(request.url):
            return httpx.Response(200, text=_SAMPLE_ARXIV_HTML, headers={"content-type": "text/html"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        epmc = EuropePMCProvider(client)
        fetcher = FullTextFetcher(client=client, europepmc=epmc)

        p_pmc = Paper(title="PMC Paper", pmcid="PMC999", abstract="Short abstract")
        ft_pmc = await fetcher.fetch(p_pmc)
        assert ft_pmc.source == "europepmc_xml"
        assert "85 percent editing efficiency" in ft_pmc.text

        p_ax = Paper(title="arXiv Paper", arxiv_id="2401.00001", abstract="Short abstract")
        ft_ax = await fetcher.fetch(p_ax)
        assert ft_ax.source == "arxiv_html"
        assert "self-attention" in ft_ax.text

        p_fallback = Paper(title="Closed Paper", doi="10.9999/closed", abstract="Fallback abstract text.")
        ft_fb = await fetcher.fetch(p_fallback)
        assert ft_fb.source == "abstract_only"
        assert ft_fb.text == "Fallback abstract text."
