"""Quart HTTP API for open-access paper search, resolution, and grounded scientific Q&A."""

from __future__ import annotations

import logging
import sys

from quart import Quart, jsonify, request

from sciencestr import __version__
from sciencestr.config import Settings
from sciencestr.pipeline import PaperPipeline
from sciencestr.qa import ScienceQAEngine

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

        payload = {"paper": paper.to_dict()}
        if include_text:
            ft = await pipe.get_full_text(paper)
            payload["full_text"] = ft.to_dict()
        return jsonify(payload)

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
