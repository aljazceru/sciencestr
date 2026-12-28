# ScienceStr

Nostr bot and HTTP API that answers scientific questions by discovering and retrieving **publicly accessible (open-access) research papers**, extracting full text, and constructing cited answers.

## How It Works

ScienceStr replaces the old `cybrex` / IPFS / Qdrant stack with a lightweight, zero-infrastructure **open-access scholarly pipeline**:

1. **Multi-source paper discovery** (queried concurrently with graceful per-provider fallback & SQLite TTL caching):
   - **[arXiv](https://arxiv.org)** — preprints across CS, physics, math, economics, and q-bio, with direct PDF and HTML5 full text.
   - **[Europe PMC](https://europepmc.org)** — PubMed, PMC, and bioRxiv/medRxiv preprints, with structured **JATS full-text XML** for open-access PMC articles.
   - **[Crossref](https://www.crossref.org)** — broad cross-disciplinary DOI discovery and metadata.
   - **[Unpaywall](https://unpaywall.org)** — legal open-access PDF and repository URL resolution for any DOI.
   - **[OpenAlex](https://openalex.org)** & **[Semantic Scholar](https://www.semanticscholar.org)** — optional citation & OA enrichment (work automatically with graceful fallback on rate limits; set `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` for higher quotas).
2. **Full-text extraction waterfall**:
   - Europe PMC JATS XML → arXiv HTML5 → direct OA PDF (`pypdf`) → abstract fallback.
3. **Section-aware chunking & BM25 passage ranking** — pure Python, no external vector database required.
4. **Grounded Q&A synthesis**:
   - With `OPENAI_API_KEY` (supports any OpenAI-compatible `OPENAI_BASE_URL` such as OpenAI, OpenRouter, Enclava, or Ollama): synthesizes a cited answer with `[1]`, `[2]` references and direct OA paper links.
   - Without an LLM key: works out of the box in **extractive mode**, returning the top relevant passages with citations and direct OA PDF links.

## Quickstart

### Local

```bash
git clone https://github.com/aljazceru/sciencestr
cd sciencestr

pip install -e ".[dev]"
# Optional: set an OpenAI-compatible key for LLM synthesis (works without it too)
export OPENAI_API_KEY="sk-..."
export SCIENCESTR_CONTACT_EMAIL="you@example.com"

python api.py
```

Query the API:

```bash
# Health & provider status
curl "http://127.0.0.1:6000/health"

# Search open-access papers (JSON)
curl "http://127.0.0.1:6000/papers/search?query=CRISPR+base+editing&limit=5"

# Resolve a DOI, arXiv ID, PMCID, or PMID (+ optional full text)
curl "http://127.0.0.1:6000/papers/resolve?id=1706.03762&include_text=true"

# Concise cited answer (text or format=json)
curl "http://127.0.0.1:6000/ask?query=how+does+CRISPR+Cas9+work"

# Deeper multi-paper research synthesis
curl "http://127.0.0.1:6000/research?query=self+attention+transformers&format=json"
```

### Nostr Bot

```bash
pip install -r requirements-bot.txt
export NOSTR_PRIVATE_KEY="<hex or nsec key>"
export SCIENCESTR_API_URL="http://127.0.0.1:6000"
python science-bot.py
```

Supported DM commands:
- `<question>` — concise answer with open-access citations (`/ask`)
- `/research <question>` — deeper multi-paper synthesis (`/research`)
- `/find <topic>` — list top open-access papers with PDF links
- `/paper <DOI | arXiv ID | PMCID | PMID>` — resolve metadata and OA PDF link
- `/help` — show usage

### Docker Compose

```bash
export OPENAI_API_KEY="sk-..."         # optional
export NOSTR_PRIVATE_KEY="<your-key>"  # required for science_bot
docker compose up --build
```

## Tests

```bash
# Unit + mocked integration tests
pytest

# Live end-to-end tests against public OA APIs (arXiv, Europe PMC, Crossref, Unpaywall)
pytest -m live
```

## Demo
![image](./screenshot2.jpg)
![image](./screenshot3.jpg)
