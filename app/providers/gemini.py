"""Google Gemini adapter using the native generateContent REST API.

Docs: https://ai.google.dev/api/generate-content
- system/developer messages -> systemInstruction; assistant -> role "model"
- the API key goes in the x-goog-api-key header, never in the URL
"""

from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.providers.base import (
    Provider,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderUnavailableError,
    StreamDelta,
    post_json,
    stream_sse,
)
from app.schemas.chat import ChatCompletion, ChatCompletionRequest, FinishReason, Usage

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

_FINISH_REASONS: dict[str, FinishReason] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "CONTINUATION": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
}


class _Part(BaseModel):
    text: str | None = None
    thought: bool = False


class _Content(BaseModel):
    parts: list[_Part] = []


class _Candidate(BaseModel):
    content: _Content | None = None
    finishReason: str | None = None


class _Usage(BaseModel):
    promptTokenCount: int = 0
    candidatesTokenCount: int = 0
    thoughtsTokenCount: int = 0


class _PromptFeedback(BaseModel):
    blockReason: str | None = None


class _GeminiResponse(BaseModel):
    candidates: list[_Candidate] = []
    usageMetadata: _Usage | None = None
    promptFeedback: _PromptFeedback | None = None


def _contents(request: ChatCompletionRequest) -> tuple[list[dict[str, Any]], list[str]]:
    """Split messages into Gemini `contents` and system-instruction texts."""
    system: list[str] = []
    contents: list[dict[str, Any]] = []
    for message in request.messages:
        if not message.content:
            continue
        if message.role in ("system", "developer"):
            system.append(message.content)
            continue
        role = "model" if message.role == "assistant" else "user"
        part = {"text": message.content}
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append(part)  # merge consecutive same-role turns
        else:
            contents.append({"role": role, "parts": [part]})
    return contents, system


class GeminiProvider(Provider):
    name = "gemini"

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
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def build_payload(self, request: ChatCompletionRequest) -> dict[str, Any]:
        contents, system = _contents(request)
        payload: dict[str, Any] = {"contents": contents}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": text} for text in system]}
        config = {
            "temperature": request.temperature,
            "topP": request.top_p,
            "maxOutputTokens": request.output_token_limit,
            "stopSequences": request.stop_sequences or None,
        }
        config = {key: value for key, value in config.items() if value is not None}
        if config:
            payload["generationConfig"] = config
        return payload

    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        try:
            data = await post_json(
                self._http,
                self.name,
                f"{self._base_url}/models/{model}:generateContent",
                payload=self.build_payload(request),
                headers={"x-goog-api-key": self._api_key},
                timeout_seconds=self._timeout,
            )
        except ProviderBadRequestError as exc:
            # Gemini answers a bad API key with 400 INVALID_ARGUMENT, not 401.
            if "API key" in exc.message:
                raise ProviderAuthError(self.name, exc.message, status_code=400) from exc
            raise

        try:
            parsed = _GeminiResponse.model_validate(data)
        except ValidationError as exc:
            raise ProviderUnavailableError(self.name, "unexpected response shape") from exc

        usage = parsed.usageMetadata or _Usage()
        completion_tokens = usage.candidatesTokenCount + usage.thoughtsTokenCount

        if not parsed.candidates:
            if parsed.promptFeedback and parsed.promptFeedback.blockReason:
                return ChatCompletion.create(
                    model=model,
                    content="",
                    finish_reason="content_filter",
                    prompt_tokens=usage.promptTokenCount,
                    completion_tokens=completion_tokens,
                )
            raise ProviderUnavailableError(self.name, "response had no candidates")

        candidate = parsed.candidates[0]
        parts = candidate.content.parts if candidate.content else []
        text = "".join(part.text for part in parts if part.text and not part.thought)
        reason = _FINISH_REASONS.get(candidate.finishReason or "STOP", "stop")
        return ChatCompletion.create(
            model=model,
            content=text,
            finish_reason=reason,
            prompt_tokens=usage.promptTokenCount,
            completion_tokens=completion_tokens,
        )

    async def stream(  # type: ignore[override]
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        events = stream_sse(
            self._http,
            self.name,
            f"{self._base_url}/models/{model}:streamGenerateContent",
            payload=self.build_payload(request),
            headers={"x-goog-api-key": self._api_key},
            params={"alt": "sse"},
            timeout_seconds=self._timeout,
        )
        async for event in events:
            try:
                chunk = _GeminiResponse.model_validate(event)
            except ValidationError as exc:
                raise ProviderUnavailableError(self.name, "unexpected stream chunk") from exc
            content, finish = "", None
            if chunk.candidates:
                candidate = chunk.candidates[0]
                parts = candidate.content.parts if candidate.content else []
                content = "".join(p.text for p in parts if p.text and not p.thought)
                if candidate.finishReason:
                    finish = _FINISH_REASONS.get(candidate.finishReason, "stop")
            elif chunk.promptFeedback and chunk.promptFeedback.blockReason:
                finish = "content_filter"
            usage = None
            if chunk.usageMetadata is not None:  # cumulative: the last one is the total
                meta = chunk.usageMetadata
                completion = meta.candidatesTokenCount + meta.thoughtsTokenCount
                usage = Usage(
                    prompt_tokens=meta.promptTokenCount,
                    completion_tokens=completion,
                    total_tokens=meta.promptTokenCount + completion,
                )
            if content or finish or usage:
                yield StreamDelta(content=content, finish_reason=finish, usage=usage)
