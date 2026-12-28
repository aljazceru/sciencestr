"""Full-text retrieval waterfall: Europe PMC JATS XML -> arXiv HTML5 -> OA PDF -> abstract."""

from __future__ import annotations

import io
import ipaddress
import logging
import re
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from sciencestr.models import FullTextResult, Paper
from sciencestr.providers.europepmc import EuropePMCProvider

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"[ \t]+")
_BLANK_RE = re.compile(r"\n{3,}")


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
    """Extract clean section headings and body paragraphs from Europe PMC JATS XML."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return "", []

    sections: list[tuple[str, str]] = []

    def _local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1] if "}" in tag else tag

    def _elem_text(el: ET.Element) -> str:
        return _clean_text(" ".join(t.strip() for t in el.itertext() if t and t.strip()))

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
                heading = "Section"
                para_texts: list[str] = []
                for sub in list(child):
                    stag = _local(sub.tag)
                    if stag == "title":
                        h = _elem_text(sub)
                        if h:
                            heading = h
                    else:
                        t = _elem_text(sub)
                        if t:
                            para_texts.append(t)
                sec_body = "\n\n".join(para_texts).strip()
                if sec_body:
                    sections.append((heading, sec_body))
            elif tag == "p":
                t = _elem_text(child)
                if t:
                    sections.append(("Body", t))

    full_text = "\n\n".join(f"## {h}\n{b}" for h, b in sections if b)
    return full_text, sections


def parse_arxiv_html(html_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Extract readable sections from an arXiv HTML5 article page."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    article = soup.find("article") or soup.body or soup
    sections: list[tuple[str, str]] = []

    abstract_el = article.find(class_=re.compile(r"ltx_abstract"))
    if abstract_el:
        abs_text = _clean_text(abstract_el.get_text("\n"))
        abs_text = re.sub(r"^Abstract\s*", "", abs_text, flags=re.IGNORECASE).strip()
        if abs_text:
            sections.append(("Abstract", abs_text))

    for sec in article.find_all("section", class_=re.compile(r"ltx_section")):
        heading_el = sec.find(["h2", "h3", "h4"])
        heading = _clean_text(heading_el.get_text(" ")) if heading_el else "Section"
        if heading.lower() in {"references", "bibliography"}:
            continue
        paras = [
            _clean_text(p.get_text(" "))
            for p in sec.find_all("p", class_=re.compile(r"ltx_p"))
        ]
        paras = [p for p in paras if p]
        if not paras:
            raw = _clean_text(sec.get_text("\n"))
            if heading_el:
                raw = raw.replace(heading, "", 1).strip()
            if raw:
                paras = [raw]
        if paras:
            sections.append((heading, "\n\n".join(paras)))

    if not sections:
        text = _clean_text(article.get_text("\n"))
        if text:
            sections.append(("Full Text", text))

    full_text = "\n\n".join(f"## {h}\n{b}" for h, b in sections if b)
    return full_text, sections


def extract_pdf_text(pdf_bytes: bytes, max_pages: int = 35) -> str:
    """Extract plain text from PDF bytes using pypdf."""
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
    return "\n\n".join(pages_text)


class FullTextFetcher:
    """Fetches legal open-access full text for a Paper with safe fallbacks."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        europepmc: EuropePMCProvider,
        max_pdf_bytes: int = 20 * 1024 * 1024,
    ) -> None:
        self._client = client
        self._europepmc = europepmc
        self._max_pdf_bytes = max_pdf_bytes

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

        # 2. arXiv HTML5 (fast, clean structured sections for recent arXiv papers)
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

        # 3. Direct Open-Access PDF URLs
        for pdf_url in paper.pdf_urls[:4]:
            downloaded = await self._download_bounded(pdf_url)
            if not downloaded:
                continue
            raw_bytes, ctype = downloaded
            if not ("pdf" in ctype or raw_bytes.startswith(b"%PDF")):
                continue
            try:
                text = extract_pdf_text(raw_bytes)
            except Exception as exc:  # noqa: BLE001
                logger.debug("PDF extraction failed for %s: %s", pdf_url, exc)
                continue
            if len(text) >= 200:
                return FullTextResult(
                    paper_id=paper.canonical_id,
                    text=text,
                    source="pdf",
                    source_url=pdf_url,
                    sections=[("Full Text", text)],
                )

        # 4. Graceful fallback to Abstract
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
