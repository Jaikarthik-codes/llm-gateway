"""Provider base URLs are configurable (proxies, mock servers for offline demos)."""

import httpx
import respx

from app.config import Settings
from app.providers.registry import build_providers
from app.schemas.chat import ChatCompletionRequest

REQUEST = ChatCompletionRequest.model_validate(
    {"model": "fast", "messages": [{"role": "user", "content": "Hi"}]}
)


async def test_custom_base_urls_are_used(settings: Settings, respx_mock: respx.MockRouter) -> None:
    custom = settings.model_copy(
        update={
            "groq_base_url": "http://mock.local/openai/v1",
            "gemini_base_url": "http://mock.local/v1beta",
        }
    )
    groq = respx_mock.post("http://mock.local/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "g"}, "finish_reason": "stop"}]}
        )
    )
    gemini = respx_mock.post("http://mock.local/v1beta/models/m:generateContent").mock(
        return_value=httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "m"}]}}]}
        )
    )
    async with httpx.AsyncClient() as http:
        providers = build_providers(custom, http)
        await providers["groq"].chat(REQUEST, "x")
        await providers["gemini"].chat(REQUEST, "m")
    assert groq.called and gemini.called
