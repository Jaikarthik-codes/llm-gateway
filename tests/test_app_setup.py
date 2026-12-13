"""Smoke tests for step 1.1: the app package imports and FastAPI serves its schema."""

import httpx


async def test_openapi_schema_is_served(client: httpx.AsyncClient) -> None:
    response = await client.get("/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["title"] == "LLM Gateway"
