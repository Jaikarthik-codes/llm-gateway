"""Groq adapter. Groq's API is OpenAI-compatible, with a few gaps handled here.

Docs: https://console.groq.com/docs/openai
- messages[].name is not supported (400), so it is dropped.
- 'developer' role is sent as 'system' for broad model support.
"""

from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.providers.base import (
    Provider,
    ProviderUnavailableError,
    StreamDelta,
    normalize_finish_reason,
    post_json,
    stream_sse,
)
from app.schemas.chat import ChatCompletion, ChatCompletionRequest, Usage

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"


class _Message(BaseModel):
    content: str | None = None


class _Choice(BaseModel):
    message: _Message
    finish_reason: str | None = None


class _Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class _GroqResponse(BaseModel):
    choices: list[_Choice] = Field(min_length=1)
    usage: _Usage | None = None


class _Delta(BaseModel):
    content: str | None = None


class _StreamChoice(BaseModel):
    delta: _Delta = _Delta()
    finish_reason: str | None = None


class _XGroq(BaseModel):
    usage: _Usage | None = None


class _StreamChunk(BaseModel):
    choices: list[_StreamChoice] = []
    usage: _Usage | None = None
    x_groq: _XGroq | None = None  # Groq also reports usage here on the last chunk


class GroqProvider(Provider):
    name = "groq"

    def __init__(
        self,
        api_key: str,
        http: httpx.AsyncClient,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._http = http
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout = timeout

    def build_payload(self, request: ChatCompletionRequest, model: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system" if m.role == "developer" else m.role, "content": m.content}
                for m in request.messages
            ],
        }
        optional = {
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_completion_tokens": request.output_token_limit,
            "stop": request.stop_sequences or None,
        }
        payload.update({key: value for key, value in optional.items() if value is not None})
        payload["stream"] = False
        return payload

    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        data = await post_json(
            self._http,
            self.name,
            self._url,
            payload=self.build_payload(request, model),
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout_seconds=self._timeout,
        )
        try:
            parsed = _GroqResponse.model_validate(data)
        except ValidationError as exc:
            raise ProviderUnavailableError(self.name, "unexpected response shape") from exc

        choice = parsed.choices[0]
        usage = parsed.usage or _Usage()
        return ChatCompletion.create(
            model=model,
            content=choice.message.content,
            finish_reason=normalize_finish_reason(choice.finish_reason),
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )

    async def stream(  # type: ignore[override]
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        payload = self.build_payload(request, model)
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        events = stream_sse(
            self._http,
            self.name,
            self._url,
            payload=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout_seconds=self._timeout,
        )
        async for event in events:
            try:
                chunk = _StreamChunk.model_validate(event)
            except ValidationError as exc:
                raise ProviderUnavailableError(self.name, "unexpected stream chunk") from exc
            content, finish = "", None
            if chunk.choices:
                content = chunk.choices[0].delta.content or ""
                finish = normalize_finish_reason(chunk.choices[0].finish_reason)
            raw_usage = chunk.usage or (chunk.x_groq.usage if chunk.x_groq else None)
            usage = (
                Usage(
                    prompt_tokens=raw_usage.prompt_tokens,
                    completion_tokens=raw_usage.completion_tokens,
                    total_tokens=raw_usage.prompt_tokens + raw_usage.completion_tokens,
                )
                if raw_usage
                else None
            )
            if content or finish or usage:
                yield StreamDelta(content=content, finish_reason=finish, usage=usage)
