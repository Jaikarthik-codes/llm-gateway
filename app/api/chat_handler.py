"""One chat request through the gateway, for both normal and streaming responses.

Order of work: resolve the model -> mask PII -> exact cache -> semantic cache ->
daily token budget -> providers (retries, fallback, circuit breaker) -> store in caches,
count tokens, price the call -> restore PII -> respond. The request log row is written
by RequestLogMiddleware from the CallRecord filled in here.
"""

import json
import time
import uuid
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

from fastapi import Request, Response, status
from fastapi.responses import StreamingResponse

from app.api.deps import key_limits
from app.api.errors import GatewayError, error_body, from_provider_error, rate_limited
from app.config import Settings
from app.db.models import ApiKey
from app.providers.base import ProviderError, StreamDelta
from app.schemas.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChunkChoice,
    ChunkDelta,
    FinishReason,
    Usage,
)
from app.services.cache import CacheMode, ExactCache, cache_key
from app.services.fallback import (
    Candidate,
    FallbackResult,
    call_with_fallback,
    open_stream_with_fallback,
)
from app.services.pii import PiiMasker, StreamRestorer, restore_completion
from app.services.pricing import PriceTable
from app.services.ratelimit import RateLimiter
from app.services.request_log import call_record
from app.services.router import ModelRouter, UnknownModelError
from app.services.semantic_cache import SemanticCache

_FALSE_VALUES = {"false", "0", "no", "off"}


def _sse(payload: ChatCompletionChunk | dict[str, Any]) -> str:
    """One server-sent event line."""
    if isinstance(payload, ChatCompletionChunk):
        return f"data: {payload.model_dump_json()}\n\n"
    return f"data: {json.dumps(payload)}\n\n"


class ChatHandler:
    def __init__(
        self,
        body: ChatCompletionRequest,
        api_key: ApiKey,
        settings: Settings,
        request: Request,
        response: Response,
    ) -> None:
        self.api_key = api_key
        self.settings = settings
        self.request = request
        self.response = response
        self.state = request.app.state
        self.record = call_record(request)
        if self.record is not None:
            self.record.model = body.model
        self.model_name = body.model

        router: ModelRouter = self.state.model_router
        try:  # unknown model: 400 before any cache or provider work
            self.candidates: list[Candidate] = router.candidates(body.model)
        except UnknownModelError as exc:
            raise GatewayError(
                status.HTTP_400_BAD_REQUEST,
                f"Unknown model '{exc.name}'. Available models: {', '.join(exc.available)}.",
                code="model_not_found",
                param="model",
            ) from None

        # Mask PII first: cache keys, embeddings and provider calls only see placeholders.
        self.pii_mapping: dict[str, str] = {}
        if settings.pii_masking_enabled:
            masked = PiiMasker().mask_request(body)
            body, self.pii_mapping = masked.request, masked.mapping
            response.headers["x-pii-masked"] = str(masked.count)
        header = request.headers.get("x-pii-restore")
        wanted = (
            settings.pii_restore_response
            if header is None
            else header.strip().lower() not in _FALSE_VALUES
        )
        self.restore = bool(self.pii_mapping) and wanted
        self.body = body

        self.exact: ExactCache = self.state.exact_cache
        self.semantic: SemanticCache = self.state.semantic_cache
        self.limiter: RateLimiter = self.state.rate_limiter
        self.prices: PriceTable = self.state.prices
        self.mode = CacheMode.from_header(request.headers.get("cache-control"))
        self.namespace = "shared" if settings.cache_shared_across_keys else str(api_key.id)
        self.key = cache_key(body, self.namespace)
        self.embedding: list[float] | None = None

    # --- shared steps -------------------------------------------------------------------------

    async def cached(self) -> ChatCompletion | None:
        """Exact cache, then semantic cache. Sets cache headers and the log record."""
        if self.mode.read and (hit := await self.exact.get(self.key)) is not None:
            return self._cache_hit(hit, "exact")
        if self.mode.read or self.mode.write:  # no-store: skip the embedding call entirely
            self.embedding = await self.semantic.embed_query(self.body)  # reused for the store
        if self.mode.read and self.embedding is not None:
            found = await self.semantic.lookup(self.body, self.namespace, self.embedding)
            if found is not None:
                if self.mode.write:
                    await self.exact.set(self.key, found.completion)
                self.response.headers["x-cache-similarity"] = f"{found.similarity:.4f}"
                return self._cache_hit(found.completion, "semantic")
        return None

    def _cache_hit(self, cached: ChatCompletion, kind: str) -> ChatCompletion:
        if self.record is not None:
            self.record.cache = kind
            self.record.cost_usd = Decimal(0)
            if cached.usage is not None:
                self._record_usage(cached.usage)
                provider, route = self.candidates[0]
                self.record.cost_saved_usd = self.prices.cost(
                    provider.name,
                    route.model,
                    cached.usage.prompt_tokens,
                    cached.usage.completion_tokens,
                )
        self.response.headers["x-cache"] = kind
        self.response.headers["x-gateway-cost-usd"] = "0"
        return cached.model_copy(
            update={"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time())}
        )

    async def check_token_budget(self) -> None:
        """The daily token budget only guards provider calls: cache hits are free."""
        tokens = await self.limiter.check_tokens(
            str(self.api_key.id), key_limits(self.api_key, self.settings)
        )
        if not tokens.allowed:
            raise rate_limited("tokens", tokens.limit, tokens.retry_after)
        self.response.headers["x-ratelimit-limit-tokens"] = str(tokens.limit)
        self.response.headers["x-ratelimit-remaining-tokens"] = str(tokens.remaining)

    def _record_usage(self, usage: Usage) -> None:
        if self.record is not None:
            self.record.prompt_tokens = usage.prompt_tokens
            self.record.completion_tokens = usage.completion_tokens

    def _record_provider(self, result: FallbackResult) -> None:
        if self.record is not None:
            self.record.provider = result.provider.name
            self.record.upstream_model = result.route.model
            self.record.attempts = result.attempts
            self.record.fallback_used = result.fallback_used
        self.response.headers["x-cache"] = "miss" if self.mode.read else "bypass"
        self.response.headers["x-gateway-provider"] = result.provider.name
        self.response.headers["x-gateway-upstream-model"] = result.route.model
        self.response.headers["x-gateway-attempts"] = str(result.attempts)
        self.response.headers["x-gateway-fallback"] = str(result.fallback_used).lower()

    def _provider_failed(self, exc: ProviderError) -> GatewayError:
        if self.record is not None:
            self.record.provider, self.record.attempts = exc.provider, exc.attempts
        return from_provider_error(exc)

    async def _after_success(
        self, completion: ChatCompletion, result: FallbackResult
    ) -> Decimal | None:
        """Count tokens, store in caches (masked text), price the call."""
        usage = completion.usage
        if usage is not None:
            self._record_usage(usage)
            await self.limiter.add_tokens(str(self.api_key.id), usage.total_tokens)
        if self.mode.write:
            await self.exact.set(self.key, completion)
            if self.embedding is not None:
                await self.semantic.store(self.body, self.namespace, self.embedding, completion)
        cost = (
            self.prices.cost(
                result.provider.name,
                result.route.model,
                usage.prompt_tokens,
                usage.completion_tokens,
            )
            if usage is not None
            else None
        )
        if self.record is not None:
            self.record.cost_usd = cost
        return cost

    def _restored(self, completion: ChatCompletion) -> ChatCompletion:
        return restore_completion(completion, self.pii_mapping) if self.restore else completion

    # --- normal response ------------------------------------------------------------------------

    async def complete(self) -> ChatCompletion:
        if (hit := await self.cached()) is not None:
            return self._restored(hit)
        await self.check_token_budget()
        try:
            result = await call_with_fallback(
                self.candidates,
                self.body,
                self.state.retry_policy,
                breaker=self.state.circuit_breaker,
            )
        except ProviderError as exc:
            raise self._provider_failed(exc) from exc
        self._record_provider(result)
        completion = result.value
        completion.model = self.model_name
        cost = await self._after_success(completion, result)
        if cost is not None:
            self.response.headers["x-gateway-cost-usd"] = f"{cost:f}"
        return self._restored(completion)

    # --- streaming response ---------------------------------------------------------------------

    async def stream(self) -> StreamingResponse:
        if (hit := await self.cached()) is not None:
            return self._streaming_response(self._replay(self._restored(hit)))
        await self.check_token_budget()
        try:
            result = await open_stream_with_fallback(
                self.candidates,
                self.body,
                self.state.retry_policy,
                breaker=self.state.circuit_breaker,
            )
        except ProviderError as exc:  # nothing sent yet: a normal JSON error response
            raise self._provider_failed(exc) from exc
        self._record_provider(result)
        return self._streaming_response(self._relay(result))

    def _streaming_response(self, events: AsyncIterator[str]) -> StreamingResponse:
        headers = dict(self.response.headers)
        headers["cache-control"] = "no-cache"
        headers["x-accel-buffering"] = "no"  # stop proxies such as nginx buffering the stream
        return StreamingResponse(events, media_type="text/event-stream", headers=headers)

    def _chunk(
        self,
        chunk_id: str,
        created: int,
        delta: ChunkDelta | None = None,
        finish: FinishReason | None = None,
        usage: Usage | None = None,
    ) -> str:
        choices = [] if delta is None else [ChunkChoice(delta=delta, finish_reason=finish)]
        return _sse(
            ChatCompletionChunk(
                id=chunk_id, created=created, model=self.model_name, choices=choices, usage=usage
            )
        )

    def _include_usage(self) -> bool:
        options = self.body.stream_options
        return bool(options and options.include_usage)

    async def _replay(self, completion: ChatCompletion) -> AsyncIterator[str]:
        """A cached answer, sent in the same event format as a live stream."""
        chunk_id, created = completion.id, completion.created
        choice = completion.choices[0]
        yield self._chunk(chunk_id, created, ChunkDelta(role="assistant", content=""))
        yield self._chunk(chunk_id, created, ChunkDelta(content=choice.message.content or ""))
        yield self._chunk(chunk_id, created, ChunkDelta(), finish=choice.finish_reason)
        if self._include_usage():
            yield self._chunk(chunk_id, created, usage=completion.usage)
        yield "data: [DONE]\n\n"

    async def _relay(self, result: FallbackResult) -> AsyncIterator[str]:
        """Forward the provider stream, restoring PII and collecting the full answer."""
        chunk_id, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        restorer = StreamRestorer(self.pii_mapping if self.restore else {})
        parts: list[str] = []
        finish: FinishReason | None = None
        usage: Usage | None = None

        async def deltas() -> AsyncIterator[StreamDelta]:
            yield result.value.first
            async for delta in result.value.rest:
                yield delta

        yield self._chunk(chunk_id, created, ChunkDelta(role="assistant", content=""))
        try:
            async for delta in deltas():
                if delta.content:
                    parts.append(delta.content)
                    if text := restorer.feed(delta.content):
                        yield self._chunk(chunk_id, created, ChunkDelta(content=text))
                finish = delta.finish_reason or finish
                usage = delta.usage or usage
        except ProviderError as exc:
            # Text was already sent, so no fallback now: tell the client and stop.
            if self.record is not None:
                self.record.error = f"stream_interrupted: {exc.message}"[:500]
            self.state.circuit_breaker.record_failure(exc.provider)
            gateway_error = from_provider_error(exc)
            yield _sse(error_body(gateway_error.message, gateway_error.type, gateway_error.code))
            return
        finally:
            await result.value.rest.aclose()

        if tail := restorer.flush():
            yield self._chunk(chunk_id, created, ChunkDelta(content=tail))
        yield self._chunk(chunk_id, created, ChunkDelta(), finish=finish or "stop")

        completion = ChatCompletion.create(
            model=self.model_name,
            content="".join(parts),  # masked text: this is what the caches store
            finish_reason=finish or "stop",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )
        await self._after_success(completion, result)
        if self._include_usage():
            yield self._chunk(chunk_id, created, usage=completion.usage)
        yield "data: [DONE]\n\n"
