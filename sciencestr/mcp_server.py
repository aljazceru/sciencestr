"""Zero-dependency stdio Model Context Protocol (MCP) server for ScienceStr."""

from __future__ import annotations

import json
import sys
from typing import Any

from sciencestr import __version__
from sciencestr.config import Settings
from sciencestr.pipeline import PaperPipeline

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_papers",
        "description": "Search open-access scientific papers across arXiv, Europe PMC, OpenAlex, Crossref, and Semantic Scholar.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 25},
                "oa_only": {"type": "boolean", "default": True},
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of providers: arxiv, europepmc, openalex, crossref, semanticscholar",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "resolve_paper",
        "description": "Resolve a DOI, arXiv ID, PMCID, or PMID to normalized metadata, OA links, and BibTeX.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "identifier": {"type": "string", "description": "DOI, arXiv ID, PMCID, or PMID"},
                "include_text": {"type": "boolean", "default": False},
            },
            "required": ["identifier"],
        },
    },
    {
        "name": "get_full_text",
        "description": "Extract structured open-access full text (JATS XML, arXiv HTML5, OA PDF, or abstract fallback) for a paper identifier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "identifier": {"type": "string", "description": "DOI, arXiv ID, PMCID, or PMID"},
            },
            "required": ["identifier"],
        },
    },
    {
        "name": "search_local_library",
        "description": "Search the local SQLite FTS5 scholarly library with BM25 ranking and author/year/source filters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": ""},
                "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 50},
                "author": {"type": "string"},
                "year_min": {"type": "integer"},
                "year_max": {"type": "integer"},
                "source": {"type": "string"},
                "has_full_text": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "ingest_papers",
        "description": "Ingest papers by search query and/or identifiers into the local SQLite FTS5 library with full-text extraction.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "identifiers": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "default": 8, "minimum": 1, "maximum": 25},
                "fetch_fulltext": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "paper_bibtex",
        "description": "Generate a BibTeX citation entry for a DOI, arXiv ID, PMCID, or local canonical paper ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "identifier": {"type": "string", "description": "DOI, arXiv ID, PMCID, or canonical_id"},
            },
            "required": ["identifier"],
        },
    },
]


class ScienceStrMCPServer:
    """Handles MCP JSON-RPC 2.0 requests over stdio."""

    def __init__(self, pipeline: PaperPipeline) -> None:
        self.pipeline = pipeline

    async def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        msg_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # Notifications have no id and require no response
        if method and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "sciencestr", "version": __version__},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                name = params.get("name")
                arguments = params.get("arguments") or {}
                tool_data = await self._call_tool(str(name), arguments)
                result = {
                    "content": [{"type": "text", "text": json.dumps(tool_data, indent=2)}],
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    async def _call_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "search_papers":
            res = await self.pipeline.search(
                query=str(args["query"]),
                limit=int(args.get("limit", 10)),
                oa_only=bool(args.get("oa_only", True)),
                sources=args.get("sources"),
            )
            return res.to_dict()

        if name == "resolve_paper":
            paper = await self.pipeline.resolve(str(args["identifier"]))
            if paper is None:
                return {"error": f"Paper not found: {args['identifier']}"}
            out: dict[str, Any] = {
                "paper": paper.to_dict(),
                "canonical_id": paper.canonical_id,
                "bibtex": paper.to_bibtex(),
                "apa": paper.to_apa(),
            }
            if args.get("include_text"):
                ft = await self.pipeline.get_full_text(paper)
                out["full_text"] = ft.to_dict()
            return out

        if name == "get_full_text":
            ident = str(args["identifier"])
            rec = self.pipeline.index.get_paper(ident)
            if rec is not None and rec.has_full_text:
                return rec.to_dict()
            paper = rec.paper if rec is not None else await self.pipeline.resolve(ident)
            if paper is None:
                return {"error": f"Paper not found: {ident}"}
            ft = await self.pipeline.get_full_text(paper)
            return {"paper": paper.to_dict(), "full_text": ft.to_dict()}

        if name == "search_local_library":
            res = self.pipeline.local_search(
                query=str(args.get("query", "")),
                limit=int(args.get("limit", 10)),
                author=args.get("author"),
                year_min=args.get("year_min"),
                year_max=args.get("year_max"),
                source=args.get("source"),
                has_full_text=bool(args.get("has_full_text", False)),
            )
            return res.to_dict()

        if name == "ingest_papers":
            return await self.pipeline.ingest(
                query=args.get("query"),
                identifiers=args.get("identifiers"),
                limit=int(args.get("limit", 8)),
                fetch_fulltext=bool(args.get("fetch_fulltext", True)),
            )

        if name == "paper_bibtex":
            ident = str(args["identifier"])
            rec = self.pipeline.index.get_paper(ident)
            paper = rec.paper if rec is not None else await self.pipeline.resolve(ident)
            if paper is None:
                return {"error": f"Paper not found: {ident}"}
            return {"canonical_id": paper.canonical_id, "bibtex": paper.to_bibtex(), "apa": paper.to_apa()}

        raise ValueError(f"Unknown tool: {name}")


async def run_stdio_server(settings: Settings | None = None) -> None:
    """Run the MCP server reading newline-delimited JSON-RPC from stdin."""
    pipeline = PaperPipeline(settings=settings or Settings())
    server = ScienceStrMCPServer(pipeline)
    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            resp = await server.handle_message(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        await pipeline.close()
