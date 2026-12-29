"""Core data models for papers, chunks, full-text extraction, and grounded Q&A."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

_DOI_PREFIX_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/", re.IGNORECASE)
_ARXIV_PREFIX_RE = re.compile(r"^(?:https?://arxiv\.org/(?:abs|pdf|html)/|arxiv:)", re.IGNORECASE)
_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    cleaned = _DOI_PREFIX_RE.sub("", doi.strip()).strip()
    if cleaned.lower().startswith("doi:"):
        cleaned = cleaned[4:].strip()
    cleaned = cleaned.rstrip(".")
    return cleaned.lower() if cleaned else None


def normalize_arxiv_id(arxiv_id: str | None) -> str | None:
    if not arxiv_id:
        return None
    cleaned = _ARXIV_PREFIX_RE.sub("", arxiv_id.strip()).strip()
    if cleaned.lower().endswith(".pdf"):
        cleaned = cleaned[:-4]
    cleaned = cleaned.strip("/")
    return cleaned if cleaned else None


def strip_arxiv_version(arxiv_id: str | None) -> str | None:
    norm = normalize_arxiv_id(arxiv_id)
    if not norm:
        return None
    return _ARXIV_VERSION_RE.sub("", norm)


def normalize_pmcid(pmcid: str | None) -> str | None:
    if not pmcid:
        return None
    cleaned = pmcid.strip().upper()
    if cleaned.isdigit():
        return f"PMC{cleaned}"
    if cleaned.startswith("PMC") and cleaned[3:].isdigit():
        return cleaned
    return None


def normalize_title(title: str | None) -> str:
    if not title:
        return ""
    return _NON_ALNUM_RE.sub(" ", title.lower()).strip()


def dedupe_urls(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        if not u:
            continue
        cleaned = u.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


@dataclass
class Paper:
    """Normalized scholarly paper metadata across open-access providers."""

    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    abstract: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    url: str | None = None
    pdf_urls: list[str] = field(default_factory=list)
    html_urls: list[str] = field(default_factory=list)
    is_open_access: bool = False
    oa_status: str | None = None
    citation_count: int | None = None
    sources: list[str] = field(default_factory=list)
    relevance_score: float = 0.0

    def __post_init__(self) -> None:
        self.title = " ".join((self.title or "").split())
        self.doi = normalize_doi(self.doi)
        self.arxiv_id = normalize_arxiv_id(self.arxiv_id)
        self.pmcid = normalize_pmcid(self.pmcid)
        if self.pmid is not None:
            self.pmid = str(self.pmid).strip() or None
        self.pdf_urls = dedupe_urls(self.pdf_urls)
        self.html_urls = dedupe_urls(self.html_urls)
        self.sources = list(dict.fromkeys(s for s in self.sources if s))
        if self.arxiv_id:
            arxiv_pdf = f"https://arxiv.org/pdf/{self.arxiv_id}.pdf"
            arxiv_html = f"https://arxiv.org/html/{self.arxiv_id}"
            if arxiv_pdf not in self.pdf_urls:
                self.pdf_urls.append(arxiv_pdf)
            if arxiv_html not in self.html_urls:
                self.html_urls.append(arxiv_html)
            self.is_open_access = True
            if not self.url:
                self.url = f"https://arxiv.org/abs/{self.arxiv_id}"
        if not self.url and self.doi:
            self.url = f"https://doi.org/{self.doi}"
        if not self.url and self.pmcid:
            self.url = f"https://europepmc.org/article/PMC/{self.pmcid}"

    @property
    def canonical_id(self) -> str:
        if self.doi:
            return f"doi:{self.doi}"
        if self.arxiv_id:
            return f"arxiv:{strip_arxiv_version(self.arxiv_id)}"
        if self.pmcid:
            return f"pmcid:{self.pmcid}"
        if self.pmid:
            return f"pmid:{self.pmid}"
        return f"title:{normalize_title(self.title)[:80]}"

    @property
    def best_access_url(self) -> str | None:
        if self.pdf_urls:
            return self.pdf_urls[0]
        if self.html_urls:
            return self.html_urls[0]
        return self.url

    def merge_from(self, other: Paper) -> None:
        """Merge richer metadata from another provider record of the same paper."""
        if not self.title and other.title:
            self.title = other.title
        if len(other.authors) > len(self.authors):
            self.authors = list(other.authors)
        if self.year is None and other.year is not None:
            self.year = other.year
        if not self.venue and other.venue:
            self.venue = other.venue
        if other.abstract and (not self.abstract or len(other.abstract) > len(self.abstract)):
            self.abstract = other.abstract
        if not self.doi and other.doi:
            self.doi = other.doi
        if not self.arxiv_id and other.arxiv_id:
            self.arxiv_id = other.arxiv_id
        if not self.pmid and other.pmid:
            self.pmid = other.pmid
        if not self.pmcid and other.pmcid:
            self.pmcid = other.pmcid
        if not self.url and other.url:
            self.url = other.url
        self.pdf_urls = dedupe_urls(self.pdf_urls + other.pdf_urls)
        self.html_urls = dedupe_urls(self.html_urls + other.html_urls)
        self.is_open_access = self.is_open_access or other.is_open_access or bool(self.pdf_urls)
        if not self.oa_status and other.oa_status:
            self.oa_status = other.oa_status
        if other.citation_count is not None and (
            self.citation_count is None or other.citation_count > self.citation_count
        ):
            self.citation_count = other.citation_count
        self.sources = list(dict.fromkeys(self.sources + other.sources))
        self.relevance_score = max(self.relevance_score, other.relevance_score)

    def citation_line(self, index: int) -> str:
        author_str = ", ".join(self.authors[:3])
        if len(self.authors) > 3:
            author_str += " et al."
        parts = [f"[{index}] {self.title}"]
        meta = []
        if author_str:
            meta.append(author_str)
        if self.year:
            meta.append(str(self.year))
        if self.venue:
            meta.append(self.venue)
        if meta:
            parts.append(f"({'; '.join(meta)})")
        link = self.best_access_url or self.url
        if link:
            parts.append(f"— {link}")
        return " ".join(parts)


    def bibtex_key(self) -> str:
        first_author = "paper"
        if self.authors:
            tokens = re.findall(r"[a-zA-Z]+", self.authors[0])
            if tokens:
                first_author = tokens[-1].lower()
        year_part = str(self.year) if self.year else "nd"
        title_words = [
            w for w in re.findall(r"[a-z0-9]+", self.title.lower())
            if w not in {"the", "a", "an", "of", "for", "on", "in", "to", "and", "with", "from", "by"}
        ]
        word_part = title_words[0] if title_words else "work"
        return f"{first_author}{year_part}{word_part}"

    def to_bibtex(self) -> str:
        """Render a clean BibTeX entry for this paper."""
        def _esc(val: str) -> str:
            return val.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").strip()

        entry_type = "article" if (self.venue and not self.venue.lower().startswith("arxiv")) else "misc"
        key = self.bibtex_key()
        fields: list[tuple[str, str]] = [("title", f"{{{_esc(self.title)}}}")]
        if self.authors:
            fields.append(("author", " and ".join(_esc(a) for a in self.authors)))
        if self.year:
            fields.append(("year", str(self.year)))
        if self.venue:
            field_name = "journal" if entry_type == "article" else "howpublished"
            fields.append((field_name, _esc(self.venue)))
        if self.doi:
            fields.append(("doi", self.doi))
        if self.arxiv_id:
            fields.append(("eprint", self.arxiv_id))
            fields.append(("archivePrefix", "arXiv"))
        if self.pmcid:
            fields.append(("pmcid", self.pmcid))
        access = self.best_access_url or self.url
        if access:
            fields.append(("url", access))

        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields)
        return f"@{entry_type}{{{key},\n{body}\n}}"

    def to_apa(self) -> str:
        """Render a concise APA-style citation string."""
        if not self.authors:
            author_part = "Unknown"
        elif len(self.authors) == 1:
            author_part = self.authors[0]
        elif len(self.authors) <= 3:
            author_part = ", ".join(self.authors[:-1]) + f", & {self.authors[-1]}"
        else:
            author_part = f"{self.authors[0]} et al."
        year_part = f"({self.year})" if self.year else "(n.d.)"
        parts = [f"{author_part} {year_part}. {self.title}."]
        if self.venue:
            parts.append(f"{self.venue}.")
        if self.doi:
            parts.append(f"https://doi.org/{self.doi}")
        elif self.url:
            parts.append(self.url)
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["canonical_id"] = self.canonical_id
        data["best_access_url"] = self.best_access_url
        return data


@dataclass
class FullTextResult:
    """Extracted full text (or abstract fallback) for a paper."""

    paper_id: str
    text: str
    source: str  # "europepmc_xml" | "arxiv_html" | "pdf" | "abstract_only" | "unavailable"
    source_url: str | None = None
    sections: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "source": self.source,
            "source_url": self.source_url,
            "char_count": len(self.text),
            "sections": [{"heading": h, "text": t} for h, t in self.sections],
            "text": self.text,
        }


@dataclass
class PaperChunk:
    """A scored passage from a paper used for grounded answering."""

    paper: Paper
    section: str
    text: str
    source: str
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper.canonical_id,
            "title": self.paper.title,
            "section": self.section,
            "source": self.source,
            "score": round(self.score, 4),
            "url": self.paper.best_access_url,
            "text": self.text,
        }


@dataclass
class SearchResponse:
    query: str
    papers: list[Paper]
    provider_status: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "count": len(self.papers),
            "provider_status": self.provider_status,
            "papers": [p.to_dict() for p in self.papers],
        }


@dataclass
class AnswerResponse:
    query: str
    answer: str
    mode: str  # "llm" | "extractive"
    papers: list[Paper]
    chunks: list[PaperChunk]
    provider_status: dict[str, str] = field(default_factory=dict)

    def to_text(self) -> str:
        lines = [self.answer.strip()]
        if self.papers:
            lines.append("")
            lines.append("Sources:")
            for idx, paper in enumerate(self.papers, start=1):
                lines.append(paper.citation_line(idx))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "answer": self.answer,
            "provider_status": self.provider_status,
            "papers": [p.to_dict() for p in self.papers],
            "excerpts": [c.to_dict() for c in self.chunks],
        }
