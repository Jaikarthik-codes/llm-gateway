"""Compatibility: the official OpenAI Python SDK works against the gateway unchanged.

The SDK is pointed at the app in-process (ASGI transport); providers are mocked with respx.
"""

from collections.abc import AsyncIterator

import httpx
import openai
import pytest
import respx
from fastapi import FastAPI
from openai import AsyncOpenAI

from tests.conftest import auth_headers
from tests.providers.sse import sse_response

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


@pytest.fixture
async def sdk(client: httpx.AsyncClient, app: FastAPI) -> AsyncIterator[AsyncOpenAI]:
    key = (await auth_headers(client))["Authorization"].removeprefix("Bearer ")
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    async with AsyncOpenAI(
        api_key=key, base_url="http://test/v1", http_client=http, max_retries=0
    ) as sdk_client:
        yield sdk_client


async def test_sdk_chat_completion(sdk: AsyncOpenAI, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Namaste!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        )
    )
    completion = await sdk.chat.completions.create(
        model="fast", messages=[{"role": "user", "content": "Say hello in Hindi"}]
    )
    assert completion.choices[0].message.content == "Namaste!"
    assert completion.usage is not None
    assert completion.usage.total_tokens == 6


async def test_sdk_streaming(sdk: AsyncOpenAI, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(GROQ_URL).mock(
        return_value=sse_response(
            {"choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
            "[DONE]",
        )
    )
    stream = await sdk.chat.completions.create(
        model="fast",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    text, usage = "", None
    async for chunk in stream:
        if chunk.choices:
            text += chunk.choices[0].delta.content or ""
        if chunk.usage:
            usage = chunk.usage
    assert text == "Hello"
    assert usage is not None
    assert usage.total_tokens == 5


async def test_sdk_sees_gateway_errors_as_typed_exceptions(sdk: AsyncOpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as excinfo:
        await sdk.chat.completions.create(
            model="no-such-model", messages=[{"role": "user", "content": "Hi"}]
        )
    assert excinfo.value.code == "model_not_found"


async def test_sdk_lists_models(sdk: AsyncOpenAI) -> None:
    models = [model.id async for model in sdk.models.list()]
    assert "fast" in models
