"""Step 1.9: POST /v1/chat/completions routes by model name; GET /v1/models lists them."""

import httpx
import pytest
import respx

from tests.conftest import auth_headers

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"
)

GROQ_OK = {
    "choices": [{"message": {"content": "from groq"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
}
GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": "from gemini"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 5},
}


def _body(model: str = "fast", **extra: object) -> dict[str, object]:
    return {"model": model, "messages": [{"role": "user", "content": "Hi"}], **extra}


async def test_requires_api_key(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat/completions", json=_body())
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


async def test_routes_fast_to_groq(client: httpx.AsyncClient, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(200, json=GROQ_OK))
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_body("fast"), headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "fast"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "from groq"}
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert response.headers["x-gateway-provider"] == "groq"
    assert response.headers["x-gateway-upstream-model"] == "openai/gpt-oss-20b"
    assert route.calls.last.request.headers["authorization"] == "Bearer test-groq-key"


async def test_routes_smart_to_gemini(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=GEMINI_OK))
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_body("smart"), headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "from gemini"
    assert response.headers["x-gateway-provider"] == "gemini"


async def test_unknown_model_is_400_with_available_models(client: httpx.AsyncClient) -> None:
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_body("gpt-9"), headers=headers)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert error["param"] == "model"
    assert "fast" in error["message"]
    assert "smart" in error["message"]


async def test_invalid_body_is_400(client: httpx.AsyncClient) -> None:
    headers = await auth_headers(client)
    response = await client.post(
        "/v1/chat/completions", json={"model": "fast", "messages": []}, headers=headers
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "messages"


async def test_stream_is_not_supported_yet(client: httpx.AsyncClient) -> None:
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_body(stream=True), headers=headers)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "stream"


@pytest.mark.parametrize(
    ("upstream", "status", "code"),
    [
        (httpx.Response(429, headers={"retry-after": "3"}, json={}), 429, "provider_rate_limited"),
        (httpx.Response(503, text="down"), 502, "provider_unavailable"),
        (httpx.Response(401, json={"error": {"message": "bad key"}}), 502, "provider_auth_failed"),
        (
            httpx.Response(400, json={"error": {"message": "context too long"}}),
            400,
            "provider_bad_request",
        ),
    ],
    ids=["rate-limited", "unavailable", "auth", "bad-request"],
)
async def test_provider_errors_map_to_http(
    client: httpx.AsyncClient,
    respx_mock: respx.MockRouter,
    upstream: httpx.Response,
    status: int,
    code: str,
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=upstream)
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_body(), headers=headers)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    if status == 429:
        assert response.headers["retry-after"] == "3"
    if code == "provider_auth_failed":
        assert "bad key" not in response.text  # don't leak upstream auth details
    if code == "provider_bad_request":
        assert "context too long" in response.json()["error"]["message"]


async def test_provider_timeout_is_504(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    headers = await auth_headers(client)
    response = await client.post("/v1/chat/completions", json=_body(), headers=headers)
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "provider_timeout"


async def test_list_models(client: httpx.AsyncClient) -> None:
    headers = await auth_headers(client)
    response = await client.get("/v1/models", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert {(m["id"], m["owned_by"]) for m in body["data"]} == {
        ("fast", "groq"),
        ("smart", "gemini"),
        ("fast-ha", "groq"),
    }
    assert all(m["object"] == "model" for m in body["data"])


async def test_list_models_requires_api_key(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/models")
    assert response.status_code == 401
