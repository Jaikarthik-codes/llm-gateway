"""Gemini text embeddings (REST embedContent) for the semantic cache.

Docs: https://ai.google.dev/gemini-api/docs/embeddings
- gemini-embedding-2 takes the task as a text prefix; for comparing short texts the docs
  give "task: sentence similarity | query: {content}".
- Gemini embeddings are Matryoshka-trained: a longer vector may be truncated to the first
  N values and re-normalized without losing much quality. We do that if the API ever
  returns more than EMBEDDING_DIM values, so stored vectors always match the DB column.
"""

import math
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from app.db.models import EMBEDDING_DIM
from app.providers.base import ProviderUnavailableError, post_json
from app.providers.gemini import DEFAULT_BASE_URL


class Embedder(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class _Embedding(BaseModel):
    values: list[float]


class _EmbedResponse(BaseModel):
    embedding: _Embedding


def _truncate_and_normalize(values: list[float], dims: int) -> list[float]:
    head = values[:dims]
    norm = math.sqrt(sum(v * v for v in head))
    return [v / norm for v in head] if norm else head


class GeminiEmbedder:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        http: httpx.AsyncClient,
        *,
        model: str = "gemini-embedding-2",
        dimensions: int = EMBEDDING_DIM,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 10.0,
    ) -> None:
        self._api_key = api_key
        self._http = http
        self._model = model
        self._dims = dimensions
        self._url = f"{base_url.rstrip('/')}/models/{model}:embedContent"
        self._timeout = timeout

    async def embed(self, text: str) -> list[float]:
        data = await post_json(
            self._http,
            self.name,
            self._url,
            payload={
                "model": f"models/{self._model}",
                "content": {"parts": [{"text": f"task: sentence similarity | query: {text}"}]},
                "outputDimensionality": self._dims,
            },
            headers={"x-goog-api-key": self._api_key},
            timeout_seconds=self._timeout,
        )
        try:
            values = _EmbedResponse.model_validate(data).embedding.values
        except ValidationError as exc:
            raise ProviderUnavailableError(self.name, "unexpected embedding response") from exc
        if len(values) < self._dims:
            raise ProviderUnavailableError(
                self.name, f"embedding has {len(values)} values, expected {self._dims}"
            )
        if len(values) > self._dims:
            values = _truncate_and_normalize(values, self._dims)
        return values
