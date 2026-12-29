"""Section-aware chunking and pure-Python BM25 passage ranking."""

from __future__ import annotations

import math
import re
from collections import Counter

from sciencestr.models import FullTextResult, Paper, PaperChunk

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "can", "into", "their", "they", "them",
        "these", "those", "which", "what", "when", "where", "how", "why", "who",
        "does", "did", "about", "between", "through", "during", "after", "before",
        "such", "more", "most", "other", "than", "then", "also", "been", "being",
        "using", "used", "use", "our", "its", "may", "will", "would", "could",
    }
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def split_text_into_chunks(
    text: str,
    max_chars: int = 1100,
    overlap_chars: int = 150,
) -> list[str]:
    """Split text along paragraph/sentence boundaries into bounded chunks."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            # Split oversized paragraph on sentence boundaries
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for sent in sentences:
                if len(sent) > max_chars:
                    if buf:
                        chunks.append(buf.strip())
                        buf = ""
                    step = max(1, max_chars - overlap_chars)
                    for i in range(0, len(sent), step):
                        part = sent[i : i + max_chars].strip()
                        if part:
                            chunks.append(part)
                elif len(buf) + len(sent) + 1 <= max_chars:
                    buf = f"{buf} {sent}".strip()
                else:
                    if buf:
                        chunks.append(buf.strip())
                    buf = sent
            if buf:
                chunks.append(buf.strip())
            continue

        if not current:
            current = para
        elif len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current.strip())
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= max_chars else para

    if current:
        chunks.append(current.strip())
    return chunks


def build_chunks_for_paper(
    paper: Paper,
    fulltext: FullTextResult,
    max_chars: int = 1100,
    max_chunks_per_paper: int = 40,
) -> list[PaperChunk]:
    """Create section-aware PaperChunks from a paper's extracted full text."""
    chunks: list[PaperChunk] = []
    if fulltext.sections:
        for heading, body in fulltext.sections:
            if heading.lower() in {"references", "bibliography", "acknowledgements", "acknowledgments"}:
                continue
            for piece in split_text_into_chunks(body, max_chars=max_chars):
                chunks.append(
                    PaperChunk(
                        paper=paper,
                        section=heading or "Body",
                        text=piece,
                        source=fulltext.source,
                    )
                )
                if len(chunks) >= max_chunks_per_paper:
                    return chunks
    elif fulltext.text:
        for piece in split_text_into_chunks(fulltext.text, max_chars=max_chars):
            chunks.append(
                PaperChunk(
                    paper=paper,
                    section="Abstract" if fulltext.source == "abstract_only" else "Full Text",
                    text=piece,
                    source=fulltext.source,
                )
            )
            if len(chunks) >= max_chunks_per_paper:
                return chunks
    return chunks


def rank_chunks_bm25(
    query: str,
    chunks: list[PaperChunk],
    top_k: int = 8,
    max_per_paper: int = 3,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[PaperChunk]:
    """Rank chunks with BM25 and enforce diversity across papers."""
    if not chunks:
        return []
    q_tokens = tokenize(query)
    if not q_tokens:
        return chunks[:top_k]

    doc_tokens = [tokenize(f"{c.paper.title} {c.section} {c.text}") for c in chunks]
    n_docs = len(doc_tokens)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for term in set(dt):
            df[term] += 1

    scored: list[PaperChunk] = []
    for chunk, dt in zip(chunks, doc_tokens):
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for term in q_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * (freq * (k1 + 1.0)) / max(1e-9, denom)
        # Slight bonus for full-text passages over abstract-only when scores tie
        if chunk.source != "abstract_only" and score > 0:
            score *= 1.08
        chunk.score = score
        scored.append(chunk)

    scored.sort(key=lambda c: c.score, reverse=True)

    selected: list[PaperChunk] = []
    per_paper: Counter[str] = Counter()
    for chunk in scored:
        pid = chunk.paper.canonical_id
        if per_paper[pid] >= max_per_paper:
            continue
        selected.append(chunk)
        per_paper[pid] += 1
        if len(selected) >= top_k:
            break
    return selected
