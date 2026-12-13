"""Smoke tests for step 1.1: the app package imports and FastAPI serves its schema."""

import httpx

from app.main import app


async def test_openapi_schema_is_served() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["title"] == "LLM Gateway"
