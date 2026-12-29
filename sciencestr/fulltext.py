"""Full-text retrieval waterfall: Europe PMC JATS XML -> arXiv HTML5 -> OA PDF -> abstract."""

from __future__ import annotations

import io
import ipaddress
import logging
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from sciencestr.models import FullTextResult, Paper
from sciencestr.providers.europepmc import EuropePMCProvider

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"[ \t]+")
_BLANK_RE = re.compile(r"\n{3,}")

# Common scholarly section headings for structured PDF text splitting
_PDF_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:\d+(?:\.\d+)*\.?\s+|[IVX]+\.\s+)?"
    r"(?:Abstract|Introduction|Background|Related\s+Work|Preliminaries|"
    r"Methods?|Methodology|Materials?\s+and\s+Methods?|Experimental\s+Setup|Experiments?|"
    r"Results?|Results?\s+and\s+Discussion|Evaluation|Analysis|Discussion|"
    r"Limitations?|Future\s+Work|Conclusions?|Concluding\s+Remarks|"
    r"Acknowledgm?ents?|References|Bibliography|Appendix(?:\s+[A-Z0-9]+)?)"
    r"|(?:\d+(?:\.\d+)?\.?\s+[A-Z][A-Za-z0-9\-:,\s]{2,60})"
    r")$",
    re.IGNORECASE,
)


def _clean_text(text: str) -> str:
    lines = [_WS_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    joined = "\n".join(lines)
    return _BLANK_RE.sub("\n\n", joined).strip()


def is_safe_public_http_url(url: str) -> bool:
    """Reject non-HTTP(S) schemes and obvious local/private addresses."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    except ValueError:
        pass
    return True


def parse_jats_xml(xml_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Extract clean section headings (including nested subsections) from Europe PMC JATS XML."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return "", []

    sections: list[tuple[str, str]] = []

    def _local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1] if "}" in tag else tag

    def _elem_text(el: ET.Element) -> str:
        return _clean_text(" ".join(t.strip() for t in el.itertext() if t and t.strip()))

    def _walk_sec(sec_el: ET.Element, prefix: str = "") -> None:
        heading = "Section"
        para_texts: list[str] = []
        sub_secs: list[ET.Element] = []
        for sub in list(sec_el):
            stag = _local(sub.tag)
            if stag == "title":
                h = _elem_text(sub)
                if h:
                    heading = h
            elif stag == "sec":
                sub_secs.append(sub)
            elif stag not in {"label", "fig", "table-wrap"}:
                t = _elem_text(sub)
                if t:
                    para_texts.append(t)
        full_heading = f"{prefix} / {heading}" if prefix else heading
        sec_body = "\n\n".join(para_texts).strip()
        if sec_body:
            sections.append((full_heading, sec_body))
        for child_sec in sub_secs:
            _walk_sec(child_sec, prefix=full_heading)

    # Abstract
    for el in root.iter():
        if _local(el.tag) == "abstract":
            abs_text = _elem_text(el)
            if abs_text:
                sections.append(("Abstract", abs_text))
            break

    # Body sections
    body = None
    for el in root.iter():
        if _local(el.tag) == "body":
            body = el
            break

    if body is not None:
        for child in list(body):
            tag = _local(child.tag)
            if tag == "sec":
                _walk_sec(child)
            elif tag == "p":
                t = _elem_text(child)
                if t:
                    sections.append(("Body", t))

    full = "\n\n".join(f"{h}\n{b}" for h, b in sections).strip()
    return full, sections


def parse_arxiv_html(html_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Extract clean article sections from arXiv HTML5 (LaTeXML) pages."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "math"]):
        tag.decompose()

    article = soup.find("article") or soup.find("main") or soup.body
    if article is None:
        return "", []

    sections: list[tuple[str, str]] = []
    seen_nodes: set[int] = set()

    # Abstract block
    abs_el = article.find(class_=re.compile(r"ltx_abstract", re.IGNORECASE))
    if abs_el is not None:
        abs_text = _clean_text(abs_el.get_text("\n"))
        abs_text = re.sub(r"^Abstract\s*", "", abs_text, flags=re.IGNORECASE).strip()
        if abs_text:
            sections.append(("Abstract", abs_text))
            seen_nodes.add(id(abs_el))

    # Structured LaTeXML sections
    for sec in article.find_all(["section"], class_=re.compile(r"ltx_section", re.IGNORECASE)):
        if id(sec) in seen_nodes:
            continue
        heading_el = sec.find(["h1", "h2", "h3", "h4"])
        heading = _clean_text(heading_el.get_text(" ")) if heading_el else "Section"
        if heading_el:
            heading_el.extract()
        body = _clean_text(sec.get_text("\n"))
        if body and len(body) >= 40:
            sections.append((heading, body))
            seen_nodes.add(id(sec))

    if not sections:
        paragraphs = [_clean_text(p.get_text(" ")) for p in article.find_all("p")]
        body = "\n\n".join(p for p in paragraphs if len(p) >= 30)
        if body:
            sections.append(("Full Text", body))

    full = "\n\n".join(f"{h}\n{b}" for h, b in sections).strip()
    return full, sections


def split_text_into_sections(text: str) -> list[tuple[str, str]]:
    """Split extracted PDF plain text into structured sections using scholarly heading heuristics."""
    cleaned = _clean_text(text)
    if not cleaned:
        return []

    sections: list[tuple[str, str]] = []
    current_heading = "Introduction"
    current_lines: list[str] = []

    for line in cleaned.splitlines():
        stripped = line.strip()
        if not stripped:
            current_lines.append("")
            continue
        if (
            len(stripped) <= 75
            and not stripped.endswith((".", ",", ";"))
            and _PDF_HEADING_RE.match(stripped)
        ):
            body = _BLANK_RE.sub("\n\n", "\n".join(current_lines)).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = stripped
            current_lines = []
        else:
            current_lines.append(stripped)

    tail = _BLANK_RE.sub("\n\n", "\n".join(current_lines)).strip()
    if tail:
        sections.append((current_heading, tail))

    if len(sections) <= 1:
        return [("Full Text", cleaned)]
    return sections


def _extract_pdf_with_pdftotext(pdf_bytes: bytes) -> str:
    """Optional poppler pdftotext fallback for PDFs where pypdf returns sparse text."""
    exe = shutil.which("pdftotext")
    if not exe:
        return ""
    try:
        proc = subprocess.run(
            [exe, "-enc", "UTF-8", "-", "-"],
            input=pdf_bytes,
            capture_output=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return _clean_text(proc.stdout.decode("utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001
        logger.debug("pdftotext fallback failed: %s", exc)
    return ""


def extract_pdf_text(pdf_bytes: bytes, max_pages: int = 40) -> str:
    """Extract clean text from a PDF byte stream using pypdf with optional pdftotext fallback."""
    text = ""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_text: list[str] = []
        for page in reader.pages[:max_pages]:
            try:
                txt = page.extract_text() or ""
            except Exception:  # noqa: BLE001
                txt = ""
            cleaned = _clean_text(txt)
            if cleaned:
                pages_text.append(cleaned)
        text = "\n\n".join(pages_text)
    except Exception as exc:  # noqa: BLE001
        logger.debug("pypdf extraction error: %s", exc)

    if len(text) < 200:
        fallback = _extract_pdf_with_pdftotext(pdf_bytes)
        if len(fallback) > len(text):
            text = fallback
    return text


def extract_pdf_sections(pdf_bytes: bytes, max_pages: int = 40) -> tuple[str, list[tuple[str, str]]]:
    """Extract both plain text and structured scholarly sections from a PDF byte stream."""
    text = extract_pdf_text(pdf_bytes, max_pages=max_pages)
    if not text:
        return "", []
    return text, split_text_into_sections(text)


class FullTextFetcher:
    """Fetches legal open-access full text for a Paper with safe fallbacks."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        europepmc: EuropePMCProvider,
        max_pdf_bytes: int = 20 * 1024 * 1024,
        unpaywall: Any | None = None,
    ) -> None:
        self._client = client
        self._europepmc = europepmc
        self._max_pdf_bytes = max_pdf_bytes
        self._unpaywall = unpaywall

    async def _download_bounded(self, url: str) -> tuple[bytes, str] | None:
        if not is_safe_public_http_url(url):
            return None
        try:
            async with self._client.stream("GET", url, follow_redirects=True) as resp:
                if resp.status_code != 200:
                    return None
                content_type = (resp.headers.get("content-type") or "").lower()
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    buf.extend(chunk)
                    if len(buf) > self._max_pdf_bytes:
                        return None
                return bytes(buf), content_type
        except Exception:  # noqa: BLE001
            return None

    async def fetch(self, paper: Paper) -> FullTextResult:
        # 1. Europe PMC Full-Text JATS XML (cleanest structured full text)
        if paper.pmcid:
            try:
                xml_text = await self._europepmc.fetch_fulltext_xml(paper.pmcid)
            except Exception:  # noqa: BLE001
                xml_text = None
            if xml_text:
                text, sections = parse_jats_xml(xml_text)
                if len(text) >= 300:
                    return FullTextResult(
                        paper_id=paper.canonical_id,
                        text=text,
                        source="europepmc_xml",
                        source_url=f"https://www.ebi.ac.uk/europepmc/webservices/rest/{paper.pmcid}/fullTextXML",
                        sections=sections,
                    )

        # 2. arXiv HTML5 full text (fast, clean, structured)
        if paper.arxiv_id:
            arxiv_html_url = f"https://arxiv.org/html/{paper.arxiv_id}"
            downloaded = await self._download_bounded(arxiv_html_url)
            if downloaded:
                raw_bytes, ctype = downloaded
                if "html" in ctype or b"<article" in raw_bytes[:4096]:
                    html_text = raw_bytes.decode("utf-8", errors="replace")
                    text, sections = parse_arxiv_html(html_text)
                    if len(text) >= 300:
                        return FullTextResult(
                            paper_id=paper.canonical_id,
                            text=text,
                            source="arxiv_html",
                            source_url=arxiv_html_url,
                            sections=sections,
                        )

        # 3. Enrich with Unpaywall if DOI is present and no PDF URLs are known yet
        if paper.doi and not paper.pdf_urls and self._unpaywall is not None:
            try:
                await self._unpaywall.enrich_paper(paper)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Unpaywall enrichment during fulltext failed for %s: %s", paper.doi, exc)

        # 4. Direct Open-Access PDF URLs (with structured section extraction)
        for pdf_url in paper.pdf_urls[:4]:
            downloaded = await self._download_bounded(pdf_url)
            if not downloaded:
                continue
            raw_bytes, ctype = downloaded
            if not ("pdf" in ctype or raw_bytes.startswith(b"%PDF")):
                continue
            try:
                text, sections = extract_pdf_sections(raw_bytes)
            except Exception as exc:  # noqa: BLE001
                logger.debug("PDF extraction failed for %s: %s", pdf_url, exc)
                continue
            if len(text) >= 200:
                return FullTextResult(
                    paper_id=paper.canonical_id,
                    text=text,
                    source="pdf",
                    source_url=pdf_url,
                    sections=sections,
                )

        # 5. Graceful fallback to Abstract
        if paper.abstract:
            return FullTextResult(
                paper_id=paper.canonical_id,
                text=paper.abstract,
                source="abstract_only",
                source_url=paper.url,
                sections=[("Abstract", paper.abstract)],
            )

        return FullTextResult(
            paper_id=paper.canonical_id,
            text="",
            source="unavailable",
            source_url=paper.url,
            sections=[],
        )
