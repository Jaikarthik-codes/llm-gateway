"""Step 1.10: every authenticated call to /v1/chat/completions is stored in `requests`."""

import httpx
import pytest
import respx
from fastapi import FastAPI
from sqlalchemy import select

from app.db.models import RequestLog
from tests.conftest import ADMIN_HEADERS, create_api_key

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_OK = {
    "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
}


def _body(model: str = "fast") -> dict[str, object]:
    return {"model": model, "messages": [{"role": "user", "content": "Hi"}]}


async def _rows(app: FastAPI) -> list[RequestLog]:
    async with app.state.session_factory() as session:
        return list((await session.scalars(select(RequestLog).order_by(RequestLog.id))).all())


@pytest.fixture
async def key(client: httpx.AsyncClient) -> dict:
    return await create_api_key(client)


def _auth(key: dict) -> dict[str, str]:
    return {"Authorization": f"Bearer {key['key']}"}


async def test_successful_call_is_logged(
    client: httpx.AsyncClient, app: FastAPI, key: dict, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(200, json=GROQ_OK))
    response = await client.post("/v1/chat/completions", json=_body(), headers=_auth(key))
    assert response.status_code == 200

    [row] = await _rows(app)
    assert str(row.api_key_id) == key["id"]
    assert row.request_id == response.headers["x-request-id"]
    assert (row.provider, row.model) == ("groq", "fast")
    assert (row.prompt_tokens, row.completion_tokens, row.total_tokens) == (3, 2, 5)
    assert row.status_code == 200
    assert row.latency_ms >= 0
    assert row.error is None


async def test_provider_failure_is_logged_with_error(
    client: httpx.AsyncClient, app: FastAPI, key: dict, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(503, text="down"))
    response = await client.post("/v1/chat/completions", json=_body(), headers=_auth(key))
    assert response.status_code == 502

    [row] = await _rows(app)
    assert row.status_code == 502
    assert row.provider == "groq"
    assert row.total_tokens == 0
    assert row.error is not None
    assert row.error.startswith("provider_unavailable")


async def test_unknown_model_is_logged(client: httpx.AsyncClient, app: FastAPI, key: dict) -> None:
    await client.post("/v1/chat/completions", json=_body("gpt-9"), headers=_auth(key))
    [row] = await _rows(app)
    assert (row.status_code, row.model, row.provider) == (400, "gpt-9", None)
    assert row.error is not None
    assert row.error.startswith("model_not_found")


async def test_invalid_body_is_logged_without_model(
    client: httpx.AsyncClient, app: FastAPI, key: dict
) -> None:
    await client.post("/v1/chat/completions", json={"messages": []}, headers=_auth(key))
    [row] = await _rows(app)
    assert row.status_code == 400
    assert row.model is None
    assert row.error is not None
    assert row.error.startswith("invalid_request")


async def test_unauthenticated_calls_are_not_stored(
    client: httpx.AsyncClient, app: FastAPI
) -> None:
    response = await client.post("/v1/chat/completions", json=_body())
    assert response.status_code == 401
    assert await _rows(app) == []


async def test_non_llm_endpoints_are_not_logged(
    client: httpx.AsyncClient, app: FastAPI, key: dict
) -> None:
    await client.get("/health")
    await client.get("/admin/keys", headers=ADMIN_HEADERS)
    await client.get("/v1/models", headers=_auth(key))
    assert await _rows(app) == []


async def test_log_write_failure_does_not_break_the_response(
    client: httpx.AsyncClient, app: FastAPI, key: dict, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(200, json=GROQ_OK))

    async def broken_writer(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database is down")

    app.state.request_log_writer = broken_writer
    response = await client.post("/v1/chat/completions", json=_body(), headers=_auth(key))
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hi"
