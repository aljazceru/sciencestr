"""Quart HTTP API & self-contained Web UI for open-access paper search, FTS5 library, and Q&A."""

from __future__ import annotations

import logging
import sys

from quart import Quart, Response, jsonify, request

from sciencestr import __version__
from sciencestr.config import Settings
from sciencestr.pipeline import PaperPipeline
from sciencestr.qa import ScienceQAEngine
from sciencestr.web import WEB_UI_HTML

logging.basicConfig(stream=sys.stdout, level=logging.INFO)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(raw: str | None, default: int, minimum: int, maximum: int) -> int:
    if raw is None:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, val))


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def create_app(
    settings: Settings | None = None,
    pipeline: PaperPipeline | None = None,
) -> Quart:
    app = Quart(__name__)
    cfg = settings or Settings()
    owns_pipeline = pipeline is None

    state: dict[str, object] = {}

    def _get_pipeline() -> PaperPipeline:
        if "pipeline" not in state:
            state["pipeline"] = pipeline or PaperPipeline(settings=cfg)
            state["qa"] = ScienceQAEngine(state["pipeline"], settings=cfg)  # type: ignore[arg-type]
        return state["pipeline"]  # type: ignore[return-value]

    def _get_qa() -> ScienceQAEngine:
        _get_pipeline()
        return state["qa"]  # type: ignore[return-value]

    @app.before_serving
    async def _startup() -> None:
        _get_pipeline()

    @app.after_serving
    async def _shutdown() -> None:
        if owns_pipeline and "pipeline" in state:
            await state["pipeline"].close()  # type: ignore[union-attr]
            state.clear()

    @app.route("/")
    async def index_page():
        return Response(WEB_UI_HTML, status=200, mimetype="text/html; charset=utf-8")

    @app.route("/health")
    async def health():
        pipe = _get_pipeline()
        return jsonify(
            {
                "status": "ok",
                "version": __version__,
                "providers": list(pipe.providers.keys()),
                "unpaywall_enabled": cfg.enable_unpaywall,
                "llm_configured": cfg.llm_configured,
                "llm_model": cfg.openai_model if cfg.llm_configured else None,
                "cache": pipe.cache.stats(),
                "library": pipe.index.stats(),
            }
        )

    @app.route("/papers/search")
    async def papers_search():
        query = (request.args.get("query") or request.args.get("q") or "").strip()
        if not query:
            return jsonify({"error": "Please provide a query parameter"}), 400
        limit = _parse_int(request.args.get("limit"), default=10, minimum=1, maximum=25)
        oa_only = _parse_bool(request.args.get("oa_only"), default=True)
        sources_raw = request.args.get("sources")
        sources = [s.strip().lower() for s in sources_raw.split(",") if s.strip()] if sources_raw else None

        pipe = _get_pipeline()
        res = await pipe.search(query=query, limit=limit, oa_only=oa_only, sources=sources)
        return jsonify(res.to_dict())

    @app.route("/papers/resolve")
    async def papers_resolve():
        identifier = (request.args.get("id") or request.args.get("doi") or "").strip()
        if not identifier:
            return jsonify({"error": "Please provide an id parameter (DOI, arXiv ID, PMCID, or PMID)"}), 400
        include_text = _parse_bool(request.args.get("include_text"), default=False)

        pipe = _get_pipeline()
        paper = await pipe.resolve(identifier)
        if paper is None:
            return jsonify({"error": f"No paper found for identifier: {identifier}"}), 404

        payload: dict[str, object] = {
            "paper": paper.to_dict(),
            "canonical_id": paper.canonical_id,
            "bibtex": paper.to_bibtex(),
            "apa": paper.to_apa(),
        }
        if include_text:
            ft = await pipe.get_full_text(paper)
            payload["full_text"] = ft.to_dict()
        return jsonify(payload)

    @app.route("/papers/bibtex")
    async def papers_bibtex():
        identifier = (request.args.get("id") or request.args.get("doi") or "").strip()
        if not identifier:
            return jsonify({"error": "Please provide an id parameter"}), 400
        pipe = _get_pipeline()
        rec = pipe.index.get_paper(identifier)
        paper = rec.paper if rec is not None else await pipe.resolve(identifier)
        if paper is None:
            return jsonify({"error": f"No paper found for identifier: {identifier}"}), 404
        return Response(paper.to_bibtex(), status=200, mimetype="application/x-bibtex; charset=utf-8")

    @app.route("/library/stats")
    async def library_stats():
        pipe = _get_pipeline()
        return jsonify(pipe.index.stats())

    @app.route("/library/search")
    async def library_search():
        query = (request.args.get("q") or request.args.get("query") or "").strip()
        limit = _parse_int(request.args.get("limit"), default=20, minimum=1, maximum=100)
        offset = _parse_int(request.args.get("offset"), default=0, minimum=0, maximum=10000)
        author = (request.args.get("author") or "").strip() or None
        year_min = _parse_optional_int(request.args.get("year_min"))
        year_max = _parse_optional_int(request.args.get("year_max"))
        source = (request.args.get("source") or "").strip().lower() or None
        oa_only = _parse_bool(request.args.get("oa_only"), default=False)
        has_full_text = _parse_bool(request.args.get("has_full_text"), default=False)

        pipe = _get_pipeline()
        res = pipe.local_search(
            query=query,
            limit=limit,
            offset=offset,
            author=author,
            year_min=year_min,
            year_max=year_max,
            source=source,
            oa_only=oa_only,
            has_full_text=has_full_text,
        )
        return jsonify(res.to_dict())

    @app.route("/library/papers")
    async def library_papers():
        limit = _parse_int(request.args.get("limit"), default=25, minimum=1, maximum=100)
        offset = _parse_int(request.args.get("offset"), default=0, minimum=0, maximum=10000)
        pipe = _get_pipeline()
        res = pipe.local_search(query="", limit=limit, offset=offset)
        return jsonify(res.to_dict())

    @app.route("/library/papers/<path:paper_id>", methods=["GET", "DELETE"])
    async def library_paper_detail(paper_id: str):
        pipe = _get_pipeline()
        if request.method == "DELETE":
            deleted = pipe.index.delete_paper(paper_id)
            if not deleted:
                return jsonify({"error": f"Paper not found in library: {paper_id}"}), 404
            return jsonify({"deleted": True, "paper_id": paper_id})

        rec = pipe.index.get_paper(paper_id)
        if rec is None:
            return jsonify({"error": f"Paper not found in library: {paper_id}"}), 404
        return jsonify(rec.to_dict())

    @app.route("/library/ingest", methods=["POST"])
    async def library_ingest():
        body = await request.get_json(silent=True) or {}
        query = (body.get("query") or "").strip() or None
        raw_ids = body.get("ids") or body.get("identifiers") or []
        identifiers = [str(i).strip() for i in raw_ids if str(i).strip()] if isinstance(raw_ids, list) else []
        if not query and not identifiers:
            return jsonify({"error": "Provide 'query' and/or 'ids' in JSON body"}), 400

        limit = max(1, min(30, int(body.get("limit") or 10)))
        oa_only = bool(body.get("oa_only", True))
        fetch_fulltext = bool(body.get("fetch_fulltext", True))
        raw_sources = body.get("sources")
        sources = (
            [str(s).strip().lower() for s in raw_sources if str(s).strip()]
            if isinstance(raw_sources, list) and raw_sources
            else None
        )

        pipe = _get_pipeline()
        outcome = await pipe.ingest(
            query=query,
            identifiers=identifiers or None,
            limit=limit,
            oa_only=oa_only,
            sources=sources,
            fetch_fulltext=fetch_fulltext,
        )
        return jsonify(outcome)

    @app.route("/ask")
    async def ask():
        query = (request.args.get("query") or request.args.get("q") or "").strip()
        if not query:
            return jsonify({"error": "Please provide a query parameter"}), 400
        fmt = (request.args.get("format") or "text").strip().lower()

        qa = _get_qa()
        result = await qa.answer(query=query, n_papers=5, n_fulltext=2, n_chunks=5, detailed=False)
        if fmt == "json":
            return jsonify(result.to_dict())
        return result.to_text(), 200, {"Content-Type": "text/plain; charset=utf-8"}

    @app.route("/research")
    async def research():
        query = (request.args.get("query") or request.args.get("q") or "").strip()
        if not query:
            return jsonify({"error": "Please provide a query parameter"}), 400
        fmt = (request.args.get("format") or "text").strip().lower()

        qa = _get_qa()
        result = await qa.answer(query=query, n_papers=10, n_fulltext=4, n_chunks=10, detailed=True)
        if fmt == "json":
            return jsonify(result.to_dict())
        return result.to_text(), 200, {"Content-Type": "text/plain; charset=utf-8"}

    return app
