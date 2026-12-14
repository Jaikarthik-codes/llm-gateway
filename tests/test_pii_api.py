"""Step 2.7 end to end: providers and caches never see raw PII; clients get it back."""

import json
import os

import httpx
import pytest
import respx
from asgi_lifespan import LifespanManager
from redis.asyncio import Redis

from app.config import Settings
from app.main import create_app
from tests.conftest import auth_headers

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def _reply(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5},
        },
    )


def _ask(text: str) -> dict[str, object]:
    return {"model": "fast", "messages": [{"role": "user", "content": text}]}


async def test_provider_sees_placeholders_and_client_gets_values_back(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GROQ_URL).mock(return_value=_reply("I will email [EMAIL_1]."))
    headers = await auth_headers(client)
    response = await client.post(
        "/v1/chat/completions",
        json=_ask("Email ravi@example.com, phone +91 98765 43210"),
        headers=headers,
    )

    sent = json.loads(route.calls.last.request.content)["messages"][0]["content"]
    assert sent == "Email [EMAIL_1], phone [PHONE_1]"
    assert response.json()["choices"][0]["message"]["content"] == "I will email ravi@example.com."
    assert response.headers["x-pii-masked"] == "2"


async def test_restore_can_be_turned_off_per_request(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=_reply("Noted [EMAIL_1]."))
    headers = {**await auth_headers(client), "x-pii-restore": "false"}
    response = await client.post(
        "/v1/chat/completions", json=_ask("I am ravi@example.com"), headers=headers
    )
    assert response.json()["choices"][0]["message"]["content"] == "Noted [EMAIL_1]."


async def test_cached_answer_is_restored_with_each_callers_own_values(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GROQ_URL).mock(return_value=_reply("[EMAIL_1] looks valid."))
    headers = await auth_headers(client)

    first = await client.post(
        "/v1/chat/completions", json=_ask("Is a@x.com valid?"), headers=headers
    )
    second = await client.post(
        "/v1/chat/completions", json=_ask("Is b@y.org valid?"), headers=headers
    )

    assert first.json()["choices"][0]["message"]["content"] == "a@x.com looks valid."
    assert second.headers["x-cache"] == "exact"
    assert second.json()["choices"][0]["message"]["content"] == "b@y.org looks valid."
    assert route.call_count == 1

    redis = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    stored = [await redis.get(key) for key in await redis.keys("cache:exact:*")]
    await redis.aclose()
    assert stored
    assert all("a@x.com" not in value for value in stored)


async def test_masking_can_be_disabled(
    settings: Settings, clean_db: None, clean_redis: None, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(GROQ_URL).mock(return_value=_reply("ok"))
    app = create_app(settings.model_copy(update={"pii_masking_enabled": False}))
    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            headers = await auth_headers(client)
            response = await client.post(
                "/v1/chat/completions", json=_ask("I am ravi@example.com"), headers=headers
            )
    sent = json.loads(route.calls.last.request.content)["messages"][0]["content"]
    assert sent == "I am ravi@example.com"
    assert "x-pii-masked" not in response.headers


@pytest.mark.parametrize("value", ["false", "0", "no"])
async def test_restore_header_values(
    client: httpx.AsyncClient, respx_mock: respx.MockRouter, value: str
) -> None:
    respx_mock.post(GROQ_URL).mock(return_value=_reply("[EMAIL_1]"))
    headers = {**await auth_headers(client), "x-pii-restore": value}
    response = await client.post("/v1/chat/completions", json=_ask("a@x.com"), headers=headers)
    assert response.json()["choices"][0]["message"]["content"] == "[EMAIL_1]"
