"""Zero-infrastructure local SQLite FTS5 paper & full-text search index."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any

from sciencestr.models import (
    FullTextResult,
    Paper,
    normalize_arxiv_id,
    normalize_doi,
    normalize_pmcid,
    normalize_title,
    strip_arxiv_version,
)

# Priority order for full-text quality so lower-fidelity fallbacks never overwrite richer full text
_FT_QUALITY = {
    "unavailable": 0,
    "abstract_only": 1,
    "pdf": 2,
    "arxiv_html": 3,
    "jats_xml": 4,
    "europepmc_xml": 4,
}

# BM25 weights matching FTS5 columns: paper_id (unindexed), title, authors, venue, abstract, full_text
_BM25_WEIGHTS = "0.0, 10.0, 4.0, 2.0, 5.0, 1.5"

_PHRASE_OR_TOKEN_RE = re.compile(r'"([^"]+)"|(\bAND\b|\bOR\b)|([A-Za-z0-9_]+(?:\*)?)')


def build_fts5_query(raw_query: str) -> str:
    """Convert arbitrary user text into a safe SQLite FTS5 MATCH expression.

    Preserves quoted phrases and explicit AND/OR operators while quoting/sanitizing
    tokens so punctuation like DOIs, hyphens, colons, or parentheses never raise
    FTS5 syntax errors.
    """
    cleaned = " ".join((raw_query or "").split())
    if not cleaned:
        return ""

    parts: list[str] = []
    for match in _PHRASE_OR_TOKEN_RE.finditer(cleaned):
        phrase, op, token = match.groups()
        if phrase is not None:
            inner = " ".join(re.findall(r"[A-Za-z0-9_]+", phrase))
            if inner:
                parts.append(f'"{inner}"')
        elif op is not None:
            if parts and parts[-1] not in {"AND", "OR"}:
                parts.append(op)
        elif token is not None:
            if token.endswith("*") and len(token) > 1:
                stem = token[:-1]
                if stem.isalnum() or "_" in stem:
                    parts.append(f"{stem}*")
            else:
                parts.append(f'"{token}"')

    while parts and parts[-1] in {"AND", "OR"}:
        parts.pop()

    if not parts:
        fallback = re.findall(r"[A-Za-z0-9]+", cleaned)
        return " ".join(f'"{t}"' for t in fallback)

    result: list[str] = []
    for item in parts:
        if result and item not in {"AND", "OR"} and result[-1] not in {"AND", "OR"}:
            result.append("AND")
        result.append(item)
    return " ".join(result)


@dataclass
class LocalSearchHit:
    paper: Paper
    score: float
    snippet: str = ""
    has_full_text: bool = False
    full_text_source: str = "unavailable"
    section_count: int = 0
    indexed_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper": self.paper.to_dict(),
            "canonical_id": self.paper.canonical_id,
            "bibtex": self.paper.to_bibtex(),
            "apa": self.paper.to_apa(),
            "score": round(self.score, 4),
            "snippet": self.snippet,
            "has_full_text": self.has_full_text,
            "full_text_source": self.full_text_source,
            "section_count": self.section_count,
            "indexed_at": self.indexed_at,
        }


@dataclass
class LocalSearchResponse:
    query: str
    total: int
    hits: list[LocalSearchHit] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "total": self.total,
            "count": len(self.hits),
            "filters": self.filters,
            "hits": [h.to_dict() for h in self.hits],
        }


@dataclass
class IndexedPaperRecord:
    paper: Paper
    full_text: str = ""
    full_text_source: str = "unavailable"
    full_text_url: str | None = None
    sections: list[tuple[str, str]] = field(default_factory=list)
    indexed_at: float = 0.0
    updated_at: float = 0.0

    @property
    def has_full_text(self) -> bool:
        return bool(self.full_text) and self.full_text_source not in {"unavailable", "abstract_only"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_id": self.paper.canonical_id,
            "paper": self.paper.to_dict(),
            "bibtex": self.paper.to_bibtex(),
            "apa": self.paper.to_apa(),
            "has_full_text": self.has_full_text,
            "full_text": self.full_text,
            "full_text_source": self.full_text_source,
            "full_text_url": self.full_text_url,
            "char_count": len(self.full_text),
            "sections": [{"heading": h, "text": t} for h, t in self.sections],
            "indexed_at": self.indexed_at,
            "updated_at": self.updated_at,
        }


class LocalPaperIndex:
    """Thread-safe SQLite + FTS5 local scholarly library with BM25 ranking & deduplication."""

    def __init__(self, db_path: str = "sciencestr_index.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    canonical_id TEXT PRIMARY KEY,
                    doi TEXT,
                    arxiv_base TEXT,
                    arxiv_id TEXT,
                    pmcid TEXT,
                    pmid TEXT,
                    norm_title TEXT,
                    title TEXT NOT NULL,
                    authors_json TEXT NOT NULL DEFAULT '[]',
                    year INTEGER,
                    venue TEXT,
                    abstract TEXT,
                    url TEXT,
                    pdf_urls_json TEXT NOT NULL DEFAULT '[]',
                    html_urls_json TEXT NOT NULL DEFAULT '[]',
                    is_open_access INTEGER NOT NULL DEFAULT 0,
                    oa_status TEXT,
                    citation_count INTEGER,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    full_text TEXT NOT NULL DEFAULT '',
                    full_text_source TEXT NOT NULL DEFAULT 'unavailable',
                    full_text_url TEXT,
                    indexed_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi);
                CREATE INDEX IF NOT EXISTS idx_papers_arxiv_base ON papers(arxiv_base);
                CREATE INDEX IF NOT EXISTS idx_papers_pmcid ON papers(pmcid);
                CREATE INDEX IF NOT EXISTS idx_papers_pmid ON papers(pmid);
                CREATE INDEX IF NOT EXISTS idx_papers_norm_title ON papers(norm_title);
                CREATE INDEX IF NOT EXISTS idx_papers_year ON papers(year);

                CREATE TABLE IF NOT EXISTS paper_sections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL REFERENCES papers(canonical_id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    heading TEXT NOT NULL,
                    body TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sections_paper ON paper_sections(paper_id, position);

                CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
                    paper_id UNINDEXED,
                    title,
                    authors,
                    venue,
                    abstract,
                    full_text,
                    tokenize='porter unicode61'
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_paper(row: sqlite3.Row) -> Paper:
        return Paper(
            title=row["title"],
            authors=json.loads(row["authors_json"] or "[]"),
            year=row["year"],
            venue=row["venue"],
            abstract=row["abstract"],
            doi=row["doi"],
            arxiv_id=row["arxiv_id"],
            pmid=row["pmid"],
            pmcid=row["pmcid"],
            url=row["url"],
            pdf_urls=json.loads(row["pdf_urls_json"] or "[]"),
            html_urls=json.loads(row["html_urls_json"] or "[]"),
            is_open_access=bool(row["is_open_access"]),
            oa_status=row["oa_status"],
            citation_count=row["citation_count"],
            sources=json.loads(row["sources_json"] or "[]"),
        )

    def _find_existing_row(self, paper: Paper) -> sqlite3.Row | None:
        cur = self._conn.cursor()
        if paper.doi:
            row = cur.execute("SELECT * FROM papers WHERE doi = ? LIMIT 1", (paper.doi,)).fetchone()
            if row:
                return row
        arxiv_base = strip_arxiv_version(paper.arxiv_id)
        if arxiv_base:
            row = cur.execute(
                "SELECT * FROM papers WHERE arxiv_base = ? LIMIT 1", (arxiv_base,)
            ).fetchone()
            if row:
                return row
        if paper.pmcid:
            row = cur.execute("SELECT * FROM papers WHERE pmcid = ? LIMIT 1", (paper.pmcid,)).fetchone()
            if row:
                return row
        if paper.pmid:
            row = cur.execute("SELECT * FROM papers WHERE pmid = ? LIMIT 1", (paper.pmid,)).fetchone()
            if row:
                return row
        norm_t = normalize_title(paper.title)
        if len(norm_t) >= 15:
            row = cur.execute("SELECT * FROM papers WHERE norm_title = ? LIMIT 1", (norm_t,)).fetchone()
            if row:
                return row
        return cur.execute(
            "SELECT * FROM papers WHERE canonical_id = ? LIMIT 1", (paper.canonical_id,)
        ).fetchone()

    def upsert(
        self,
        paper: Paper,
        full_text: FullTextResult | None = None,
    ) -> str:
        """Insert or merge a paper (and optional full text/sections) into the FTS5 index."""
        now = time.time()
        with self._lock:
            existing_row = self._find_existing_row(paper)
            if existing_row is not None:
                merged = self._row_to_paper(existing_row)
                merged.merge_from(paper)
                old_canonical = existing_row["canonical_id"]
                indexed_at = float(existing_row["indexed_at"])
                existing_ft = existing_row["full_text"] or ""
                existing_ft_src = existing_row["full_text_source"] or "unavailable"
                existing_ft_url = existing_row["full_text_url"]
                existing_sections = [
                    (r["heading"], r["body"])
                    for r in self._conn.execute(
                        "SELECT heading, body FROM paper_sections WHERE paper_id = ? ORDER BY position",
                        (old_canonical,),
                    ).fetchall()
                ]
            else:
                merged = replace(paper, authors=list(paper.authors), pdf_urls=list(paper.pdf_urls), html_urls=list(paper.html_urls), sources=list(paper.sources))
                old_canonical = None
                indexed_at = now
                existing_ft = ""
                existing_ft_src = "unavailable"
                existing_ft_url = None
                existing_sections = []

            canonical_id = merged.canonical_id

            ft_text = existing_ft
            ft_src = existing_ft_src
            ft_url = existing_ft_url
            ft_sections = existing_sections

            if full_text is not None and full_text.text:
                new_q = _FT_QUALITY.get(full_text.source, 1)
                old_q = _FT_QUALITY.get(existing_ft_src, 0)
                if new_q > old_q or (new_q == old_q and len(full_text.text) >= len(existing_ft)):
                    ft_text = full_text.text
                    ft_src = full_text.source
                    ft_url = full_text.source_url
                    ft_sections = (
                        list(full_text.sections)
                        if full_text.sections
                        else [("Full Text", full_text.text)]
                    )
            elif not ft_text and merged.abstract:
                ft_text = merged.abstract
                ft_src = "abstract_only"
                ft_url = merged.url
                ft_sections = [("Abstract", merged.abstract)]

            if old_canonical and old_canonical != canonical_id:
                self._conn.execute("DELETE FROM papers_fts WHERE paper_id = ?", (old_canonical,))
                self._conn.execute("DELETE FROM papers WHERE canonical_id = ?", (old_canonical,))

            self._conn.execute(
                """
                INSERT INTO papers (
                    canonical_id, doi, arxiv_base, arxiv_id, pmcid, pmid, norm_title,
                    title, authors_json, year, venue, abstract, url,
                    pdf_urls_json, html_urls_json, is_open_access, oa_status,
                    citation_count, sources_json, full_text, full_text_source,
                    full_text_url, indexed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_id) DO UPDATE SET
                    doi=excluded.doi,
                    arxiv_base=excluded.arxiv_base,
                    arxiv_id=excluded.arxiv_id,
                    pmcid=excluded.pmcid,
                    pmid=excluded.pmid,
                    norm_title=excluded.norm_title,
                    title=excluded.title,
                    authors_json=excluded.authors_json,
                    year=excluded.year,
                    venue=excluded.venue,
                    abstract=excluded.abstract,
                    url=excluded.url,
                    pdf_urls_json=excluded.pdf_urls_json,
                    html_urls_json=excluded.html_urls_json,
                    is_open_access=excluded.is_open_access,
                    oa_status=excluded.oa_status,
                    citation_count=excluded.citation_count,
                    sources_json=excluded.sources_json,
                    full_text=excluded.full_text,
                    full_text_source=excluded.full_text_source,
                    full_text_url=excluded.full_text_url,
                    updated_at=excluded.updated_at
                """,
                (
                    canonical_id,
                    merged.doi,
                    strip_arxiv_version(merged.arxiv_id),
                    merged.arxiv_id,
                    merged.pmcid,
                    merged.pmid,
                    normalize_title(merged.title),
                    merged.title,
                    json.dumps(merged.authors),
                    merged.year,
                    merged.venue,
                    merged.abstract,
                    merged.url,
                    json.dumps(merged.pdf_urls),
                    json.dumps(merged.html_urls),
                    1 if merged.is_open_access else 0,
                    merged.oa_status,
                    merged.citation_count,
                    json.dumps(merged.sources),
                    ft_text,
                    ft_src,
                    ft_url,
                    indexed_at,
                    now,
                ),
            )

            self._conn.execute("DELETE FROM paper_sections WHERE paper_id = ?", (canonical_id,))
            if ft_sections:
                self._conn.executemany(
                    "INSERT INTO paper_sections (paper_id, position, heading, body) VALUES (?, ?, ?, ?)",
                    [(canonical_id, idx, h, b) for idx, (h, b) in enumerate(ft_sections)],
                )

            self._conn.execute("DELETE FROM papers_fts WHERE paper_id = ?", (canonical_id,))
            self._conn.execute(
                """
                INSERT INTO papers_fts (paper_id, title, authors, venue, abstract, full_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical_id,
                    merged.title,
                    " ".join(merged.authors),
                    merged.venue or "",
                    merged.abstract or "",
                    ft_text,
                ),
            )
            self._conn.commit()
            return canonical_id

    def get_paper(self, paper_id: str) -> IndexedPaperRecord | None:
        """Retrieve a paper by canonical_id, DOI, arXiv ID, PMCID, or PMID."""
        raw = (paper_id or "").strip()
        if not raw:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM papers WHERE canonical_id = ? LIMIT 1", (raw,)
            ).fetchone()
            if row is None:
                doi = normalize_doi(raw)
                if doi:
                    row = self._conn.execute(
                        "SELECT * FROM papers WHERE doi = ? LIMIT 1", (doi,)
                    ).fetchone()
            if row is None:
                aid = strip_arxiv_version(normalize_arxiv_id(raw))
                if aid:
                    row = self._conn.execute(
                        "SELECT * FROM papers WHERE arxiv_base = ? LIMIT 1", (aid,)
                    ).fetchone()
            if row is None:
                pmcid = normalize_pmcid(raw)
                if pmcid:
                    row = self._conn.execute(
                        "SELECT * FROM papers WHERE pmcid = ? LIMIT 1", (pmcid,)
                    ).fetchone()
            if row is None:
                return None

            sec_rows = self._conn.execute(
                "SELECT heading, body FROM paper_sections WHERE paper_id = ? ORDER BY position",
                (row["canonical_id"],),
            ).fetchall()
            return IndexedPaperRecord(
                paper=self._row_to_paper(row),
                full_text=row["full_text"] or "",
                full_text_source=row["full_text_source"] or "unavailable",
                full_text_url=row["full_text_url"],
                sections=[(r["heading"], r["body"]) for r in sec_rows],
                indexed_at=float(row["indexed_at"]),
                updated_at=float(row["updated_at"]),
            )

    def delete_paper(self, paper_id: str) -> bool:
        with self._lock:
            rec = self.get_paper(paper_id)
            if rec is None:
                return False
            cid = rec.paper.canonical_id
            self._conn.execute("DELETE FROM papers_fts WHERE paper_id = ?", (cid,))
            cur = self._conn.execute("DELETE FROM papers WHERE canonical_id = ?", (cid,))
            self._conn.commit()
            return cur.rowcount > 0

    def search(
        self,
        query: str = "",
        *,
        limit: int = 20,
        offset: int = 0,
        author: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        source: str | None = None,
        oa_only: bool = False,
        has_full_text: bool = False,
    ) -> LocalSearchResponse:
        """Full-text BM25 search with structured metadata filters."""
        limit = max(1, min(100, limit))
        offset = max(0, offset)
        fts_query = build_fts5_query(query)

        where_clauses: list[str] = []
        params: list[Any] = []

        if author:
            where_clauses.append("LOWER(p.authors_json) LIKE ?")
            params.append(f"%{author.strip().lower()}%")
        if year_min is not None:
            where_clauses.append("p.year >= ?")
            params.append(year_min)
        if year_max is not None:
            where_clauses.append("p.year <= ?")
            params.append(year_max)
        if source:
            where_clauses.append("LOWER(p.sources_json) LIKE ?")
            params.append(f'%"{source.strip().lower()}"%')
        if oa_only:
            where_clauses.append("p.is_open_access = 1")
        if has_full_text:
            where_clauses.append("p.full_text_source IN ('europepmc_xml', 'jats_xml', 'arxiv_html', 'pdf')")

        filters_meta = {
            k: v
            for k, v in {
                "author": author,
                "year_min": year_min,
                "year_max": year_max,
                "source": source,
                "oa_only": oa_only or None,
                "has_full_text": has_full_text or None,
            }.items()
            if v is not None
        }

        with self._lock:
            if fts_query:
                where_sql = (" AND " + " AND ".join(where_clauses)) if where_clauses else ""
                count_sql = f"""
                    SELECT COUNT(*) FROM papers_fts f
                    JOIN papers p ON p.canonical_id = f.paper_id
                    WHERE papers_fts MATCH ?{where_sql}
                """
                total = int(self._conn.execute(count_sql, [fts_query, *params]).fetchone()[0])

                search_sql = f"""
                    SELECT
                        p.*,
                        -bm25(papers_fts, {_BM25_WEIGHTS}) AS bm25_score,
                        COALESCE(
                            NULLIF(snippet(papers_fts, 5, '<mark>', '</mark>', ' … ', 28), ''),
                            snippet(papers_fts, 4, '<mark>', '</mark>', ' … ', 28)
                        ) AS match_snippet,
                        (SELECT COUNT(*) FROM paper_sections s WHERE s.paper_id = p.canonical_id) AS sec_count
                    FROM papers_fts f
                    JOIN papers p ON p.canonical_id = f.paper_id
                    WHERE papers_fts MATCH ?{where_sql}
                    ORDER BY bm25_score DESC, p.updated_at DESC
                    LIMIT ? OFFSET ?
                """
                rows = self._conn.execute(
                    search_sql, [fts_query, *params, limit, offset]
                ).fetchall()
            else:
                where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
                count_sql = f"SELECT COUNT(*) FROM papers p{where_sql}"
                total = int(self._conn.execute(count_sql, params).fetchone()[0])

                browse_sql = f"""
                    SELECT
                        p.*,
                        0.0 AS bm25_score,
                        SUBSTR(COALESCE(p.abstract, p.full_text, ''), 1, 240) AS match_snippet,
                        (SELECT COUNT(*) FROM paper_sections s WHERE s.paper_id = p.canonical_id) AS sec_count
                    FROM papers p{where_sql}
                    ORDER BY p.updated_at DESC
                    LIMIT ? OFFSET ?
                """
                rows = self._conn.execute(browse_sql, [*params, limit, offset]).fetchall()

            hits = [
                LocalSearchHit(
                    paper=self._row_to_paper(r),
                    score=float(r["bm25_score"] or 0.0),
                    snippet=r["match_snippet"] or "",
                    has_full_text=r["full_text_source"] in {"europepmc_xml", "jats_xml", "arxiv_html", "pdf"},
                    full_text_source=r["full_text_source"] or "unavailable",
                    section_count=int(r["sec_count"] or 0),
                    indexed_at=float(r["indexed_at"]),
                )
                for r in rows
            ]
            return LocalSearchResponse(query=query, total=total, hits=hits, filters=filters_meta)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS papers,
                    SUM(CASE WHEN full_text_source IN ('europepmc_xml', 'jats_xml', 'arxiv_html', 'pdf') THEN 1 ELSE 0 END) AS full_text_papers,
                    SUM(CASE WHEN is_open_access = 1 THEN 1 ELSE 0 END) AS open_access_papers,
                    MIN(year) AS min_year,
                    MAX(year) AS max_year
                FROM papers
                """
            ).fetchone()
            sec_count = int(self._conn.execute("SELECT COUNT(*) FROM paper_sections").fetchone()[0])
            source_counts: dict[str, int] = {}
            ft_source_counts: dict[str, int] = {}
            for r in self._conn.execute("SELECT sources_json, full_text_source FROM papers").fetchall():
                for s in json.loads(r["sources_json"] or "[]"):
                    source_counts[s] = source_counts.get(s, 0) + 1
                fts = r["full_text_source"] or "unavailable"
                ft_source_counts[fts] = ft_source_counts.get(fts, 0) + 1

            db_bytes = (
                os.path.getsize(self.db_path)
                if self.db_path != ":memory:" and os.path.exists(self.db_path)
                else 0
            )
            return {
                "db_path": self.db_path,
                "papers": int(row["papers"] or 0),
                "full_text_papers": int(row["full_text_papers"] or 0),
                "open_access_papers": int(row["open_access_papers"] or 0),
                "sections": sec_count,
                "year_range": [row["min_year"], row["max_year"]] if row["min_year"] else None,
                "sources": dict(sorted(source_counts.items())),
                "full_text_sources": dict(sorted(ft_source_counts.items())),
                "db_bytes": db_bytes,
            }
