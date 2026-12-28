"""Open-access scholarly paper providers."""

from sciencestr.providers.arxiv import ArxivProvider
from sciencestr.providers.crossref import CrossrefProvider
from sciencestr.providers.europepmc import EuropePMCProvider
from sciencestr.providers.openalex import OpenAlexProvider
from sciencestr.providers.semanticscholar import SemanticScholarProvider
from sciencestr.providers.unpaywall import UnpaywallResolver

__all__ = [
    "ArxivProvider",
    "CrossrefProvider",
    "EuropePMCProvider",
    "OpenAlexProvider",
    "SemanticScholarProvider",
    "UnpaywallResolver",
]
