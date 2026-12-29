"""Command-line interface for ScienceStr (search, resolve, ingest, FTS5 library, Q&A, Web UI, MCP)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence

from sciencestr import __version__
from sciencestr.api import create_app
from sciencestr.config import Settings
from sciencestr.mcp_server import run_stdio_server
from sciencestr.pipeline import PaperPipeline
from sciencestr.qa import ScienceQAEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sciencestr",
        description="Open-access scientific paper discovery, full-text extraction, local FTS5 library & Q&A.",
    )
    parser.add_argument("--version", action="version", version=f"sciencestr {__version__}")
    parser.add_argument("--db", help="Path to local SQLite FTS5 index database (overrides SCIENCESTR_INDEX_DB)")

    sub = parser.add_subparsers(dest="command", required=True)

    # search
    p_search = sub.add_parser("search", help="Federated search across open-access scholarly providers")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("-n", "--limit", type=int, default=10, help="Max papers to return (1-25)")
    p_search.add_argument("--sources", help="Comma-separated provider list (arxiv,europepmc,openalex,crossref,semanticscholar)")
    p_search.add_argument("--all", dest="include_closed", action="store_true", help="Include non-OA papers")
    p_search.add_argument("--json", action="store_true", help="Output JSON")

    # resolve
    p_res = sub.add_parser("resolve", help="Resolve a DOI, arXiv ID, PMCID, or PMID")
    p_res.add_argument("identifier", help="DOI, arXiv ID, PMCID, or PMID")
    p_res.add_argument("--fulltext", action="store_true", help="Extract open-access full text")
    p_res.add_argument("--bibtex", action="store_true", help="Print BibTeX citation")
    p_res.add_argument("--json", action="store_true", help="Output JSON")

    # ingest
    p_ing = sub.add_parser("ingest", help="Ingest papers + full text into the local SQLite FTS5 index")
    p_ing.add_argument("query", nargs="?", help="Search query to ingest")
    p_ing.add_argument("--id", dest="ids", action="append", default=[], help="Specific DOI/arXiv/PMCID to ingest (repeatable)")
    p_ing.add_argument("-n", "--limit", type=int, default=10, help="Max papers to ingest from query")
    p_ing.add_argument("--sources", help="Comma-separated provider list")
    p_ing.add_argument("--no-fulltext", action="store_true", help="Index metadata & abstracts only")
    p_ing.add_argument("--json", action="store_true", help="Output JSON")

    # library
    p_lib = sub.add_parser("library", help="Query and inspect your local SQLite FTS5 paper library")
    lib_sub = p_lib.add_subparsers(dest="lib_command", required=True)

    p_ls = lib_sub.add_parser("search", help="BM25 full-text search in the local FTS5 library")
    p_ls.add_argument("query", nargs="?", default="", help="FTS5 search query (empty to browse recent)")
    p_ls.add_argument("-n", "--limit", type=int, default=15)
    p_ls.add_argument("--author", help="Filter by author substring")
    p_ls.add_argument("--year-min", type=int, help="Minimum publication year")
    p_ls.add_argument("--year-max", type=int, help="Maximum publication year")
    p_ls.add_argument("--source", help="Filter by provider source (e.g. arxiv, europepmc)")
    p_ls.add_argument("--fulltext-only", action="store_true", help="Only papers with extracted full text")
    p_ls.add_argument("--json", action="store_true", help="Output JSON")

    p_lshow = lib_sub.add_parser("show", help="Show an indexed paper, sections, and BibTeX")
    p_lshow.add_argument("paper_id", help="Canonical ID, DOI, arXiv ID, or PMCID")
    p_lshow.add_argument("--bibtex", action="store_true", help="Print BibTeX only")
    p_lshow.add_argument("--json", action="store_true", help="Output JSON")

    p_lstats = lib_sub.add_parser("stats", help="Show local FTS5 library statistics")
    p_lstats.add_argument("--json", action="store_true", help="Output JSON")

    # ask / research
    for cmd_name, help_text in [("ask", "Quick grounded Q&A"), ("research", "Deep literature synthesis")]:
        p_q = sub.add_parser(cmd_name, help=help_text)
        p_q.add_argument("question", help="Scientific question")
        p_q.add_argument("--json", action="store_true", help="Output JSON")

    # serve
    p_srv = sub.add_parser("serve", help="Launch the ScienceStr Web UI & JSON API server")
    p_srv.add_argument("--host", default=None, help="Bind host (default: SCIENCESTR_HOST or 0.0.0.0)")
    p_srv.add_argument("--port", type=int, default=None, help="Bind port (default: SCIENCESTR_PORT or 6000)")

    # mcp
    sub.add_parser("mcp", help="Run ScienceStr as a stdio MCP server for AI agents")

    return parser


def _make_settings(args: argparse.Namespace) -> Settings:
    cfg = Settings()
    if getattr(args, "db", None):
        cfg.index_db_path = args.db
    return cfg


async def _run_async(args: argparse.Namespace) -> int:
    cfg = _make_settings(args)

    if args.command == "mcp":
        await run_stdio_server(settings=cfg)
        return 0

    pipeline = PaperPipeline(settings=cfg)
    try:
        if args.command == "search":
            sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()] if args.sources else None
            res = await pipeline.search(
                query=args.query,
                limit=args.limit,
                oa_only=not args.include_closed,
                sources=sources,
            )
            if args.json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                print(f"Found {len(res.papers)} papers for {args.query!r}:")
                for i, p in enumerate(res.papers, 1):
                    print(f"  {p.citation_line(i)}")
            return 0

        if args.command == "resolve":
            paper = await pipeline.resolve(args.identifier)
            if paper is None:
                print(f"Paper not found: {args.identifier}", file=sys.stderr)
                return 1
            ft = await pipeline.get_full_text(paper) if args.fulltext else None
            if args.bibtex:
                print(paper.to_bibtex())
                return 0
            if args.json:
                payload = {"paper": paper.to_dict(), "bibtex": paper.to_bibtex(), "apa": paper.to_apa()}
                if ft is not None:
                    payload["full_text"] = ft.to_dict()
                print(json.dumps(payload, indent=2))
            else:
                print(paper.citation_line(1))
                print(f"  ID: {paper.canonical_id}")
                if paper.pdf_urls:
                    print(f"  OA PDF: {paper.pdf_urls[0]}")
                if ft is not None:
                    print(f"  Full text: {ft.source} ({len(ft.text)} chars, {len(ft.sections)} sections)")
            return 0

        if args.command == "ingest":
            if not args.query and not args.ids:
                print("Provide a query and/or --id to ingest.", file=sys.stderr)
                return 2
            sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()] if args.sources else None
            out = await pipeline.ingest(
                query=args.query,
                identifiers=args.ids or None,
                limit=args.limit,
                sources=sources,
                fetch_fulltext=not args.no_fulltext,
            )
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Indexed {out['ingested']} papers ({out['full_text_extracted']} with full text). "
                    f"Library total: {out['library_stats']['papers']} papers."
                )
            return 0

        if args.command == "library":
            if args.lib_command == "stats":
                st = pipeline.index.stats()
                if args.json:
                    print(json.dumps(st, indent=2))
                else:
                    print(
                        f"Library ({st['db_path']}): {st['papers']} papers "
                        f"({st['full_text_papers']} full text, {st['sections']} sections)"
                    )
                return 0

            if args.lib_command == "show":
                rec = pipeline.index.get_paper(args.paper_id)
                if rec is None:
                    print(f"Paper not in local library: {args.paper_id}", file=sys.stderr)
                    return 1
                if args.bibtex:
                    print(rec.paper.to_bibtex())
                elif args.json:
                    print(json.dumps(rec.to_dict(), indent=2))
                else:
                    print(rec.paper.citation_line(1))
                    print(f"  Full text: {rec.full_text_source} ({len(rec.full_text)} chars, {len(rec.sections)} sections)")
                    for heading, _ in rec.sections[:12]:
                        print(f"    - {heading}")
                return 0

            if args.lib_command == "search":
                res = pipeline.local_search(
                    query=args.query,
                    limit=args.limit,
                    author=args.author,
                    year_min=args.year_min,
                    year_max=args.year_max,
                    source=args.source,
                    has_full_text=args.fulltext_only,
                )
                if args.json:
                    print(json.dumps(res.to_dict(), indent=2))
                else:
                    print(f"{res.total} matching papers in local library (showing {len(res.hits)}):")
                    for i, hit in enumerate(res.hits, 1):
                        score_txt = f" [BM25 {hit.score:.2f}]" if hit.score > 0 else ""
                        print(f"  {hit.paper.citation_line(i)}{score_txt} ({hit.full_text_source})")
                return 0

        if args.command in {"ask", "research"}:
            qa = ScienceQAEngine(pipeline, settings=cfg)
            detailed = args.command == "research"
            result = await qa.answer(
                query=args.question,
                n_papers=10 if detailed else 5,
                n_fulltext=4 if detailed else 2,
                n_chunks=10 if detailed else 5,
                detailed=detailed,
            )
            if args.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print(result.to_text())
            return 0
    finally:
        await pipeline.close()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        cfg = _make_settings(args)
        host = args.host or cfg.api_host
        port = args.port or cfg.api_port
        app = create_app(settings=cfg)
        app.run(host=host, port=port)
        return 0
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
