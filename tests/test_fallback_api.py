"""Step 2.1 end to end: the backup provider answers, and the log says which one did."""

import httpx
import respx
from fastapi import FastAPI
from sqlalchemy import select

from app.db.models import RequestLog
from tests.conftest import auth_headers

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"
)
GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": "backup here"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
}


def _body(model: str) -> dict[str, object]:
    return {"model": model, "messages": [{"role": "user", "content": "Hi"}]}


async def _only_row(app: FastAPI) -> RequestLog:
    async with app.state.session_factory() as session:
        return (await session.scalars(select(RequestLog))).one()


async def test_backup_provider_answers_when_primary_is_down(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    groq = respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(503, text="down"))
    respx_mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=GEMINI_OK))
    headers = await auth_headers(client)

    response = await client.post("/v1/chat/completions", json=_body("fast-ha"), headers=headers)

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "backup here"
    assert response.json()["model"] == "fast-ha"
    assert response.headers["x-gateway-provider"] == "gemini"
    assert response.headers["x-gateway-fallback"] == "true"
    assert response.headers["x-gateway-attempts"] == "4"  # 1 + 2 retries on groq, 1 on gemini
    assert groq.call_count == 3

    row = await _only_row(app)
    assert (row.provider, row.attempts, row.fallback_used) == ("gemini", 4, True)
    assert row.status_code == 200


async def test_no_fallback_means_error_after_retries(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(503, text="down"))
    headers = await auth_headers(client)

    response = await client.post("/v1/chat/completions", json=_body("fast"), headers=headers)

    assert response.status_code == 502
    row = await _only_row(app)
    assert (row.provider, row.attempts, row.fallback_used) == ("groq", 3, False)


async def test_first_try_success_is_not_a_fallback(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )
    )
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_body("fast-ha"), headers=headers)
    assert response.headers["x-gateway-fallback"] == "false"
    row = await _only_row(app)
    assert (row.provider, row.attempts, row.fallback_used) == ("groq", 1, False)


# --- Step 2.2: circuit breaker through the API ---


async def test_open_circuit_returns_503_without_calling_the_provider(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    groq = respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(503, text="down"))
    headers = await auth_headers(client)
    threshold = app.state.circuit_breaker.failure_threshold

    # Keep failing until the circuit opens (each request makes up to 3 attempts).
    while app.state.circuit_breaker.state("groq") != "open":
        await client.post("/v1/chat/completions", json=_body("fast"), headers=headers)
    assert groq.call_count == threshold

    response = await client.post("/v1/chat/completions", json=_body("fast"), headers=headers)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "provider_circuit_open"
    assert int(response.headers["retry-after"]) > 0
    assert groq.call_count == threshold  # not called again


async def test_open_primary_circuit_goes_straight_to_fallback(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    groq = respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(503, text="down"))
    respx_mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=GEMINI_OK))
    for _ in range(app.state.circuit_breaker.failure_threshold):
        app.state.circuit_breaker.record_failure("groq")
    headers = await auth_headers(client)

    response = await client.post("/v1/chat/completions", json=_body("fast-ha"), headers=headers)
    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "gemini"
    assert response.headers["x-gateway-attempts"] == "1"
    assert groq.call_count == 0
