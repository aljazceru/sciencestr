# ScienceStr

**Zero-infrastructure open-access scientific paper discovery, structured full-text extraction, local SQLite FTS5 search library, Web UI, CLI, MCP server, and Nostr Q&A bot.**

ScienceStr replaces legacy torrent/IPFS/vector-DB stacks with a fast, 100% legal, zero-Docker pipeline over public open-access scholarly APIs and a persistent local SQLite FTS5 hybrid index.

---

## Architecture

```text
                        ┌──────────────────────────────────────────────┐
                        │   Interfaces: Web UI · JSON API · CLI · MCP  │
                        │              · Optional Nostr Bot            │
                        └──────────────────────┬───────────────────────┘
                                               │
                        ┌──────────────────────▼───────────────────────┐
                        │               PaperPipeline                  │
                        │  • Multi-provider federated search           │
                        │  • DOI / arXiv / PMCID / PMID deduplication  │
                        │  • Relevance + OA availability ranking       │
                        └────────┬────────────────────────────┬────────┘
                                 │                            │
          ┌──────────────────────▼──────────┐   ┌─────────────▼──────────────────────┐
          │   Legal Open-Access Providers   │   │       Full-Text Waterfall          │
          │  • arXiv (Atom API + HTML5/PDF) │   │  1. Europe PMC JATS-XML (sections) │
          │  • Europe PMC (REST + JATS XML) │   │  2. arXiv HTML5 (LaTeXML sections) │
          │  • Crossref (DOI metadata)      │   │  3. Unpaywall OA PDF enrichment    │
          │  • Unpaywall (OA PDF resolver)  │   │  4. OA PDF (pypdf + pdftotext +    │
          │  • OpenAlex (optional API key)  │   │     structured heading splitter)   │
          │  • Semantic Scholar (optional)  │   │  5. Abstract fallback              │
          └──────────────────────┬──────────┘   └─────────────┬──────────────────────┘
                                 │                            │
                        ┌────────▼────────────────────────────▼────────┐
                        │      Zero-Infra Local Storage (SQLite)       │
                        │  • LocalPaperIndex (SQLite FTS5 + BM25)      │
                        │    - Title / Abstract / Author / Body weights│
                        │    - Section table + highlighted snippets    │
                        │    - Author / Year / Source / OA filters     │
                        │  • TTLCache (SQLite response & FT cache)     │
                        └──────────────────────────────────────────────┘
```

---

## Legal Open-Access Sources

| Source | Coverage | Full-Text Format | API Key Required? |
| :--- | :--- | :--- | :--- |
| **arXiv** | Physics, CS, Math, Q-Bio, Finance | HTML5 (LaTeXML) + OA PDF | No |
| **Europe PMC** | Biomedical & life sciences (PubMed + PMC) | Structured **JATS-XML** (`fullTextXML`) | No |
| **Crossref** | Global DOI registry & citations | Metadata + OA links | No (polite email recommended) |
| **Unpaywall** | Legal OA PDF/repository locations by DOI | Direct OA PDF URLs | No (contact email only) |
| **OpenAlex** | 250M+ scholarly works across all fields | Metadata + OA PDF URLs | Optional (`OPENALEX_API_KEY`) |
| **Semantic Scholar** | CS, AI, biomedicine, citation graphs | Metadata + openAccessPdf | Optional (`SEMANTIC_SCHOLAR_API_KEY`) |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 1. Launch the Web UI & JSON API

```bash
sciencestr serve --host 127.0.0.1 --port 6000
```

Open **`http://127.0.0.1:6000`** in your browser for:
- **Live OA Search** across all 5 federated providers with source badges & OA PDF/HTML links
- **Local Library (FTS5)** instant BM25 full-text search with highlighted snippets & author/year/source/full-text filters
- **Structured Full-Text Reader** with section Table of Contents and one-click **BibTeX** export
- **Resolve ID** (DOI, arXiv ID, PMCID, PMID) and **Ask / Research** grounded Q&A

### 2. CLI Usage

```bash
# Federated open-access search
sciencestr search "CRISPR base editing" --limit 10

# Resolve a paper with structured full text or BibTeX
sciencestr resolve 1706.03762 --fulltext
sciencestr resolve 1706.03762 --bibtex

# Ingest papers + full text into your local SQLite FTS5 library
sciencestr ingest "confidential computing GPU" --limit 10
sciencestr ingest --id 1706.03762 --id PMC7095418

# Instant local BM25 full-text search with filters
sciencestr library search "scaled dot-product attention" --year-min 2017 --fulltext-only
sciencestr library show 1706.03762 --bibtex
sciencestr library stats

# Grounded Q&A (works without an LLM key via extractive synthesis, or with any OpenAI-compatible LLM)
sciencestr ask "How does CRISPR prime editing work?"
sciencestr research "What are the main limitations of lipid nanoparticles for mRNA delivery?"
```

### 3. MCP Server Mode (Claude, Cursor, AI Agents)

Run ScienceStr as a zero-dependency stdio **Model Context Protocol (MCP)** server:

```bash
sciencestr mcp
```

Exposes 6 tools: `search_papers`, `resolve_paper`, `get_full_text`, `search_local_library`, `ingest_papers`, and `paper_bibtex`.

---

## HTTP JSON API

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Self-contained scholarly Web UI |
| `/health` | `GET` | Health status, active providers, cache & local FTS5 library stats |
| `/papers/search` | `GET` | Federated search (`query`, `limit`, `oa_only`, `sources`) |
| `/papers/resolve` | `GET` | Resolve DOI / arXiv / PMCID / PMID (`id`, `include_text=true`) + BibTeX/APA |
| `/papers/bibtex` | `GET` | Raw `application/x-bibtex` entry for `id` |
| `/library/search` | `GET` | Local SQLite FTS5 BM25 search (`q`, `author`, `year_min`, `year_max`, `source`, `has_full_text`, `oa_only`) |
| `/library/papers` | `GET` | Browse recently indexed local papers |
| `/library/papers/<id>` | `GET` / `DELETE` | Inspect full paper + sections + BibTeX, or delete from library |
| `/library/ingest` | `POST` | Batch ingest by `{"query": "...", "ids": [...], "limit": 10, "fetch_fulltext": true}` |
| `/library/stats` | `GET` | Local FTS5 index statistics |
| `/ask` / `/research` | `GET` | Grounded scientific Q&A (`query`, `format=text|json`) |

---

## Configuration

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `SCIENCESTR_CONTACT_EMAIL` | `sciencestr@example.org` | Polite-pool email for Unpaywall, Crossref, and OpenAlex |
| `SCIENCESTR_INDEX_DB` | `sciencestr_index.db` | Path to persistent SQLite FTS5 library database |
| `SCIENCESTR_CACHE_DB` | `sciencestr_cache.db` | Path to SQLite HTTP/full-text TTL cache |
| `SCIENCESTR_AUTO_INDEX` | `true` | Automatically index papers fetched via search/resolve/fulltext |
| `OPENALEX_API_KEY` | *(unset)* | Optional OpenAlex API key for higher rate limits |
| `SEMANTIC_SCHOLAR_API_KEY` | *(unset)* | Optional Semantic Scholar API key |
| `OPENAI_API_KEY` | *(unset)* | Optional OpenAI-compatible key for LLM synthesis (extractive fallback when unset) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Custom OpenAI-compatible endpoint |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name for `/ask` and `/research` |

---

## Testing

```bash
# Fast offline unit tests
pytest -m "not live"

# Live end-to-end integration test against arXiv & Europe PMC
pytest -m live

# Lint
ruff check sciencestr tests
```
