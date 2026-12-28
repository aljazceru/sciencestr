"""Unit tests for scholarly API response parsers and rate-limit handling."""

from __future__ import annotations

import httpx
import pytest

from sciencestr.providers.arxiv import ArxivProvider, parse_arxiv_feed
from sciencestr.providers.base import ProviderRateLimitError
from sciencestr.providers.crossref import parse_crossref_item
from sciencestr.providers.europepmc import parse_europepmc_item
from sciencestr.providers.openalex import OpenAlexProvider, parse_openalex_work, reconstruct_abstract
from sciencestr.providers.semanticscholar import parse_s2_paper
from sciencestr.providers.unpaywall import apply_unpaywall_payload

_SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <published>2017-06-12T17:57:34Z</published>
    <title>Attention Is All You Need</title>
    <summary>We propose a new simple network architecture, the Transformer.</summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <arxiv:primary_category term="cs.CL"/>
    <link href="http://arxiv.org/abs/1706.03762v7" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/1706.03762v7" rel="related" type="application/pdf"/>
  </entry>
</feed>
"""


def test_parse_arxiv_feed() -> None:
    papers = parse_arxiv_feed(_SAMPLE_ARXIV_XML)
    assert len(papers) == 1
    p = papers[0]
    assert p.title == "Attention Is All You Need"
    assert p.arxiv_id == "1706.03762v7"
    assert p.year == 2017
    assert p.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert p.is_open_access is True
    assert any("1706.03762v7" in u for u in p.pdf_urls)


def test_parse_europepmc_item() -> None:
    item = {
        "title": "<b>CRISPR</b> base editing in primary human cells",
        "authorList": {"author": [{"fullName": "Jane Doe"}, {"firstName": "John", "lastName": "Smith"}]},
        "pubYear": "2024",
        "journalInfo": {"journal": {"title": "Nature Biotechnology"}},
        "doi": "10.1038/s41587-024-00001-x",
        "pmid": "38000001",
        "pmcid": "PMC10999999",
        "isOpenAccess": "Y",
        "citedByCount": 42,
        "abstractText": "<p>Base editors enable single-nucleotide conversions.</p>",
        "fullTextUrlList": {
            "fullTextUrl": [
                {"url": "https://europepmc.org/articles/PMC10999999?pdf=render", "documentStyle": "pdf", "availabilityCode": "OA"}
            ]
        },
    }
    p = parse_europepmc_item(item)
    assert p is not None
    assert p.title == "CRISPR base editing in primary human cells"
    assert p.pmcid == "PMC10999999"
    assert p.pmid == "38000001"
    assert p.is_open_access is True
    assert p.citation_count == 42
    assert p.pdf_urls[0].endswith("pdf=render")


def test_parse_openalex_work_and_abstract() -> None:
    assert reconstruct_abstract({"hello": [0], "world": [1], "again": [2]}) == "hello world again"
    work = {
        "display_name": "Open-Access Science",
        "publication_year": 2023,
        "doi": "https://doi.org/10.1234/oa.2023",
        "cited_by_count": 15,
        "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
        "primary_location": {"source": {"display_name": "PLOS ONE"}, "landing_page_url": "https://plos.org/1"},
        "open_access": {"is_oa": True, "oa_status": "gold"},
        "best_oa_location": {"pdf_url": "https://plos.org/1.pdf"},
        "abstract_inverted_index": {"Open": [0], "science": [1], "works.": [2]},
    }
    p = parse_openalex_work(work)
    assert p is not None
    assert p.abstract == "Open science works."
    assert p.pdf_urls == ["https://plos.org/1.pdf"]
    assert p.is_open_access is True


def test_parse_crossref_s2_and_unpaywall() -> None:
    cr = parse_crossref_item(
        {
            "title": ["Programmable RNA-Guided DNA Endonuclease"],
            "author": [{"given": "Jennifer", "family": "Doudna"}],
            "published-print": {"date-parts": [[2012, 8, 17]]},
            "container-title": ["Science"],
            "DOI": "10.1126/science.1225829",
            "is-referenced-by-count": 15000,
        }
    )
    assert cr is not None
    assert cr.doi == "10.1126/science.1225829"
    assert cr.is_open_access is False

    enriched = apply_unpaywall_payload(
        cr,
        {
            "is_oa": True,
            "oa_status": "green",
            "best_oa_location": {
                "url_for_pdf": "https://escholarship.org/content/qt123/qt123.pdf",
                "url_for_landing_page": "https://escholarship.org/uc/item/123",
            },
        },
    )
    assert enriched.is_open_access is True
    assert enriched.oa_status == "green"
    assert enriched.pdf_urls[0] == "https://escholarship.org/content/qt123/qt123.pdf"

    s2 = parse_s2_paper(
        {
            "title": "Deep Residual Learning",
            "authors": [{"name": "Kaiming He"}],
            "year": 2016,
            "externalIds": {"ArXiv": "1512.03385", "DOI": "10.1109/CVPR.2016.90"},
            "openAccessPdf": {"url": "https://arxiv.org/pdf/1512.03385.pdf"},
            "isOpenAccess": True,
            "citationCount": 200000,
        }
    )
    assert s2 is not None
    assert s2.arxiv_id == "1512.03385"
    assert s2.citation_count == 200000


async def test_rate_limit_raises_typed_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limit"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        oa = OpenAlexProvider(client)
        with pytest.raises(ProviderRateLimitError):
            await oa.search("crispr")

        ax = ArxivProvider(client)
        with pytest.raises(ProviderRateLimitError):
            await ax.search("crispr")
