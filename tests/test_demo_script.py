"""Step 3.4: the OpenAI-SDK demo script runs end to end against the gateway (mocked providers)."""

import importlib.util
import json
from pathlib import Path

import httpx
import respx
from fastapi import FastAPI
from openai import AsyncOpenAI

from tests.conftest import auth_headers
from tests.providers.sse import sse_response

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "demo_openai_client.py"


def _load_script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("demo_openai_client", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _groq(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if body.get("stream"):
        return sse_response(
            *[{"choices": [{"index": 0, "delta": {"content": c}}]} for c in "12345"],
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            "[DONE]",
        )
    text = body["messages"][-1]["content"]
    answer = "Hello [EMAIL_1]!" if "[EMAIL_1]" in text else "A single front door for APIs."
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 8},
        },
    )


async def test_demo_script_runs(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(GROQ_URL).mock(side_effect=_groq)
    key = (await auth_headers(client))["Authorization"].removeprefix("Bearer ")
    lines: list[str] = []
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    async with AsyncOpenAI(api_key=key, base_url="http://test/v1", http_client=http) as sdk:
        await _load_script().run_demo(sdk, out=lines.append)

    output = "\n".join(lines)
    assert "A single front door for APIs." in output
    assert "x-gateway-provider=groq" in output
    assert "x-cache=exact" in output
    assert "streamed 5 text chunks: 12345" in output
    assert "Hello ravi@example.com!" in output
    assert "x-pii-masked=1" in output
    assert "BadRequestError: code=model_not_found" in output
