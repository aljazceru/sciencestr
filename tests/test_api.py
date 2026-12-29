"""Integration tests for the Quart HTTP API routes."""

from __future__ import annotations

import httpx

from sciencestr.api import create_app
from sciencestr.cache import TTLCache
from sciencestr.config import Settings
from sciencestr.pipeline import PaperPipeline
from tests.test_pipeline_and_qa import _mock_transport


async def test_api_endpoints(tmp_path) -> None:
    cfg = Settings(cache_db_path=str(tmp_path / "api.db"), openai_api_key=None)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport)) as http_client:
        cache = TTLCache(str(tmp_path / "api.db"))
        pipe = PaperPipeline(settings=cfg, client=http_client, cache=cache)
        app = create_app(settings=cfg, pipeline=pipe)
        test_client = app.test_client()

        try:
            health = await test_client.get("/health")
            assert health.status_code == 200
            hdata = await health.get_json()
            assert hdata["status"] == "ok"
            assert "arxiv" in hdata["providers"]

            bad_search = await test_client.get("/papers/search")
            assert bad_search.status_code == 400

            search = await test_client.get("/papers/search?query=self+attention&limit=3")
            assert search.status_code == 200
            sdata = await search.get_json()
            assert sdata["count"] >= 1
            assert sdata["papers"][0]["is_open_access"] is True

            resolve = await test_client.get("/papers/resolve?id=1706.03762&include_text=true")
            assert resolve.status_code == 200
            rdata = await resolve.get_json()
            assert rdata["paper"]["arxiv_id"] == "1706.03762v7"
            assert "full_text" in rdata

            ask_txt = await test_client.get("/ask?query=self+attention")
            assert ask_txt.status_code == 200
            body = await ask_txt.get_data(as_text=True)
            assert "Sources:" in body

            research_json = await test_client.get("/research?query=self+attention&format=json")
            assert research_json.status_code == 200
            jdata = await research_json.get_json()
            assert jdata["mode"] == "extractive"
            assert len(jdata["papers"]) >= 1
        finally:
            cache.close()
