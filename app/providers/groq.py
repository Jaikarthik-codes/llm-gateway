"""Groq adapter. Groq's API is OpenAI-compatible, with a few gaps handled here.

Docs: https://console.groq.com/docs/openai
- messages[].name is not supported (400), so it is dropped.
- 'developer' role is sent as 'system' for broad model support.
"""

from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.providers.base import (
    Provider,
    ProviderUnavailableError,
    normalize_finish_reason,
    post_json,
)
from app.schemas.chat import ChatCompletion, ChatCompletionRequest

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
