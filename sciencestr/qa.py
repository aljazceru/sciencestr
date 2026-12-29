"""Grounded scientific Q&A synthesis (OpenAI-compatible LLM + extractive fallback)."""

from __future__ import annotations

import asyncio
import logging

from sciencestr.chunking import build_chunks_for_paper, rank_chunks_bm25
from sciencestr.config import Settings
from sciencestr.models import AnswerResponse, Paper, PaperChunk
from sciencestr.pipeline import PaperPipeline

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are ScienceStr, a scientific research assistant grounded strictly in open-access research papers.
Answer the user's question accurately and concisely using ONLY the provided paper excerpts.
Cite supporting papers inline using bracketed numbers like [1], [2] matching the provided source list.
If the excerpts do not fully answer the question, state clearly what is supported and what remains uncertain.
Do not invent citations, numbers, or studies not present in the excerpts."""


class ScienceQAEngine:
    """Retrieves open-access papers, extracts relevant passages, and synthesizes cited answers."""

    def __init__(self, pipeline: PaperPipeline, settings: Settings | None = None) -> None:
        self.pipeline = pipeline
        self.settings = settings or pipeline.settings

    async def answer(
        self,
        query: str,
        *,
        n_papers: int = 5,
        n_fulltext: int = 3,
        n_chunks: int = 6,
        detailed: bool = False,
    ) -> AnswerResponse:
        search_res = await self.pipeline.search(query, limit=n_papers, oa_only=True)
        papers = search_res.papers
        if not papers:
            return AnswerResponse(
                query=query,
                answer="No publicly accessible papers matched your query. Try broadening the search terms.",
                mode="extractive",
                papers=[],
                chunks=[],
                provider_status=search_res.provider_status,
            )

        # Fetch full text concurrently for top N papers; use abstracts for the rest
        ft_targets = papers[: max(1, min(n_fulltext, len(papers)))]
        ft_results = await asyncio.gather(*(self.pipeline.get_full_text(p) for p in ft_targets))

        all_chunks: list[PaperChunk] = []
        for paper, ft in zip(ft_targets, ft_results):
            all_chunks.extend(build_chunks_for_paper(paper, ft))

        for paper in papers[len(ft_targets) :]:
            if paper.abstract:
                all_chunks.append(
                    PaperChunk(
                        paper=paper,
                        section="Abstract",
                        text=paper.abstract,
                        source="abstract_only",
                    )
                )

        top_chunks = rank_chunks_bm25(query, all_chunks, top_k=n_chunks, max_per_paper=3 if detailed else 2)

        # Keep only papers referenced in top_chunks (fallback to top search results)
        cited_papers: list[Paper] = []
        seen_ids: set[str] = set()
        for chunk in top_chunks:
            cid = chunk.paper.canonical_id
            if cid not in seen_ids:
                seen_ids.add(cid)
                cited_papers.append(chunk.paper)
        if not cited_papers:
            cited_papers = papers[:3]

        if self.settings.llm_configured:
            llm_answer = await self._synthesize_with_llm(query, cited_papers, top_chunks, detailed=detailed)
            if llm_answer:
                return AnswerResponse(
                    query=query,
                    answer=llm_answer,
                    mode="llm",
                    papers=cited_papers,
                    chunks=top_chunks,
                    provider_status=search_res.provider_status,
                )

        extractive = self._build_extractive_answer(query, cited_papers, top_chunks, detailed=detailed)
        return AnswerResponse(
            query=query,
            answer=extractive,
            mode="extractive",
            papers=cited_papers,
            chunks=top_chunks,
            provider_status=search_res.provider_status,
        )

    async def _synthesize_with_llm(
        self,
        query: str,
        papers: list[Paper],
        chunks: list[PaperChunk],
        *,
        detailed: bool,
    ) -> str | None:
        id_to_idx = {p.canonical_id: i + 1 for i, p in enumerate(papers)}
        context_blocks: list[str] = []
        for chunk in chunks:
            idx = id_to_idx.get(chunk.paper.canonical_id, 1)
            context_blocks.append(
                f"[{idx}] {chunk.paper.title} ({chunk.paper.year or 'n.d.'}) — {chunk.section} [{chunk.source}]:\n"
                f"{chunk.text}"
            )

        style_hint = (
            "Provide a thorough, structured synthesis (2-4 short paragraphs) comparing findings across the sources."
            if detailed
            else "Provide a clear, concise answer in 1-2 short paragraphs."
        )
        user_prompt = (
            f"Question: {query}\n\n"
            f"Instructions: {style_hint}\n\n"
            f"Paper excerpts:\n\n" + "\n\n---\n\n".join(context_blocks)
        )

        url = f"{self.settings.openai_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.openai_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }
        try:
            resp = await self.pipeline.client.post(url, headers=headers, json=payload, timeout=45.0)
            resp.raise_for_status()
            data = resp.json()
            content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            return content or None
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM synthesis failed; falling back to extractive summary: %s", exc)
            return None

    @staticmethod
    def _build_extractive_answer(
        query: str,
        papers: list[Paper],
        chunks: list[PaperChunk],
        *,
        detailed: bool,
    ) -> str:
        id_to_idx = {p.canonical_id: i + 1 for i, p in enumerate(papers)}
        max_excerpts = 5 if detailed else 3
        max_len = 480 if detailed else 320

        lines = [
            f"Open-access evidence for: {query}",
            "(Extractive mode — set OPENAI_API_KEY for LLM synthesis.)",
            "",
        ]
        for chunk in chunks[:max_excerpts]:
            idx = id_to_idx.get(chunk.paper.canonical_id, 1)
            excerpt = chunk.text.replace("\n", " ").strip()
            if len(excerpt) > max_len:
                excerpt = excerpt[: max_len - 1].rsplit(" ", 1)[0] + "…"
            lines.append(f"• [{idx}] ({chunk.section}, {chunk.source}): {excerpt}")

        return "\n".join(lines)
