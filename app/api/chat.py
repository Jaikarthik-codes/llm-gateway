"""OpenAI-compatible endpoints: POST /v1/chat/completions and GET /v1/models."""

import time
import uuid
from decimal import Decimal
from typing import Literal

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from app.api.deps import ApiKeyDep, RateLimitedKeyDep, SettingsDep, key_limits
from app.api.errors import GatewayError, from_provider_error, rate_limited
from app.providers.base import ProviderError
from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.cache import CacheMode, ExactCache, cache_key
from app.services.fallback import Candidate, FallbackResult, call_with_fallback
from app.services.pii import PiiMasker, restore_completion
from app.services.pricing import PriceTable
from app.services.ratelimit import RateLimiter
from app.services.request_log import CallRecord, call_record
from app.services.router import ModelRouter, UnknownModelError
from app.services.semantic_cache import SemanticCache

router = APIRouter(prefix="/v1", tags=["chat"])


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


_FALSE_VALUES = {"false", "0", "no", "off"}


def _restore_wanted(request: Request, default: bool) -> bool:
    header = request.headers.get("x-pii-restore")
    return default if header is None else header.strip().lower() not in _FALSE_VALUES


def _model_router(request: Request) -> ModelRouter:
    return request.app.state.model_router


def _record_usage(record: CallRecord | None, completion: ChatCompletion) -> None:
    if record is not None and completion.usage is not None:
        record.prompt_tokens = completion.usage.prompt_tokens
        record.completion_tokens = completion.usage.completion_tokens


def _serve_cached(
    cached: ChatCompletion,
    kind: str,
    primary: Candidate,
    request: Request,
    record: CallRecord | None,
    response: Response,
) -> ChatCompletion:
    if record is not None:
        record.cache = kind
        _record_usage(record, cached)
        record.cost_usd = Decimal(0)
        if cached.usage is not None:
            provider, route = primary
            prices: PriceTable = request.app.state.prices
            record.cost_saved_usd = prices.cost(
                provider.name,
                route.model,
                cached.usage.prompt_tokens,
                cached.usage.completion_tokens,
            )
    response.headers["x-cache"] = kind
    response.headers["x-gateway-cost-usd"] = "0"
    # A cached answer is a new completion for the client: give it a fresh id and time.
    return cached.model_copy(
        update={"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time())}
    )


def _candidates(model: str, request: Request) -> list[Candidate]:
    try:
        return _model_router(request).candidates(model)
    except UnknownModelError as exc:
        raise GatewayError(
            status.HTTP_400_BAD_REQUEST,
            f"Unknown model '{exc.name}'. Available models: {', '.join(exc.available)}.",
            code="model_not_found",
            param="model",
        ) from None


async def _call_providers(
    candidates: list[Candidate],
    body: ChatCompletionRequest,
    request: Request,
    record: CallRecord | None,
) -> FallbackResult[ChatCompletion]:
    try:
        result = await call_with_fallback(
            candidates,
            body,
            request.app.state.retry_policy,
            breaker=request.app.state.circuit_breaker,
        )
    except ProviderError as exc:
        if record is not None:
            record.provider, record.attempts = exc.provider, exc.attempts
        raise from_provider_error(exc) from exc
    if record is not None:
        record.provider = result.provider.name
        record.upstream_model = result.route.model
        record.attempts = result.attempts
        record.fallback_used = result.fallback_used
    return result


@router.post("/chat/completions", response_model=ChatCompletion)
async def chat_completions(
    body: ChatCompletionRequest,
    api_key: RateLimitedKeyDep,
    settings: SettingsDep,
    request: Request,
    response: Response,
) -> ChatCompletion:
    record = call_record(request)
    if record is not None:
        record.model = body.model
    if body.stream:
        raise GatewayError(
            status.HTTP_400_BAD_REQUEST,
            "stream=true is not supported yet.",
            code="unsupported_parameter",
            param="stream",
        )
    candidates = _candidates(body.model, request)  # unknown model: 400 before any cache work

    # Mask PII first: cache keys, embeddings and provider calls only ever see placeholders.
    pii_mapping: dict[str, str] = {}
    if settings.pii_masking_enabled:
        masked = PiiMasker().mask_request(body)
        body, pii_mapping = masked.request, masked.mapping
        response.headers["x-pii-masked"] = str(masked.count)
    restore = bool(pii_mapping) and _restore_wanted(request, settings.pii_restore_response)

    def finish(completion: ChatCompletion) -> ChatCompletion:
        return restore_completion(completion, pii_mapping) if restore else completion

    cache: ExactCache = request.app.state.exact_cache
    mode = CacheMode.from_header(request.headers.get("cache-control"))
    namespace = "shared" if settings.cache_shared_across_keys else str(api_key.id)
    key = cache_key(body, namespace)

    if mode.read and (cached := await cache.get(key)) is not None:
        return finish(_serve_cached(cached, "exact", candidates[0], request, record, response))

    semantic: SemanticCache = request.app.state.semantic_cache
    # One embedding per request, used for both the lookup and the store.
    embedding = await semantic.embed_query(body)
    if mode.read and embedding is not None:
        hit = await semantic.lookup(body, namespace, embedding)
        if hit is not None:
            if mode.write:
                await cache.set(key, hit.completion)  # next identical request: exact hit
            response.headers["x-cache-similarity"] = f"{hit.similarity:.4f}"
            return finish(
                _serve_cached(hit.completion, "semantic", candidates[0], request, record, response)
            )

    # The daily token budget only guards provider calls: cache hits above are free.
    limiter: RateLimiter = request.app.state.rate_limiter
    tokens = await limiter.check_tokens(str(api_key.id), key_limits(api_key, settings))
    if not tokens.allowed:
        raise rate_limited("tokens", tokens.limit, tokens.retry_after)
    response.headers["x-ratelimit-limit-tokens"] = str(tokens.limit)
    response.headers["x-ratelimit-remaining-tokens"] = str(tokens.remaining)

    result = await _call_providers(candidates, body, request, record)
    completion = result.value
    completion.model = body.model
    _record_usage(record, completion)
    if completion.usage is not None:
        await limiter.add_tokens(str(api_key.id), completion.usage.total_tokens)
    if mode.write:
        await cache.set(key, completion)
        if embedding is not None:
            await semantic.store(body, namespace, embedding, completion)

    usage = completion.usage
    prices: PriceTable = request.app.state.prices
    cost = (
        prices.cost(
            result.provider.name, result.route.model, usage.prompt_tokens, usage.completion_tokens
        )
        if usage is not None
        else None
    )
    if record is not None:
        record.cost_usd = cost
    if cost is not None:
        response.headers["x-gateway-cost-usd"] = f"{cost:f}"
    response.headers["x-cache"] = "miss" if mode.read else "bypass"
    response.headers["x-gateway-provider"] = result.provider.name
    response.headers["x-gateway-upstream-model"] = result.route.model
    response.headers["x-gateway-attempts"] = str(result.attempts)
    response.headers["x-gateway-fallback"] = str(result.fallback_used).lower()
    return finish(completion)


@router.get("/models", response_model=ModelList)
async def list_models(_: ApiKeyDep, request: Request) -> ModelList:
    routes = _model_router(request).routes()
    return ModelList(
        data=[ModelInfo(id=name, owned_by=route.provider) for name, route in routes.items()]
    )
