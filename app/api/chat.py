"""OpenAI-compatible endpoints: POST /v1/chat/completions and GET /v1/models."""

from typing import Literal

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from app.api.deps import ApiKeyDep
from app.api.errors import GatewayError, from_provider_error
from app.providers.base import ProviderError
from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.fallback import call_with_fallback
from app.services.request_log import call_record
from app.services.router import ModelRouter, UnknownModelError

router = APIRouter(prefix="/v1", tags=["chat"])


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


def _model_router(request: Request) -> ModelRouter:
    return request.app.state.model_router


@router.post("/chat/completions", response_model=ChatCompletion)
async def chat_completions(
    body: ChatCompletionRequest, _: ApiKeyDep, request: Request, response: Response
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
    try:
        candidates = _model_router(request).candidates(body.model)
    except UnknownModelError as exc:
        raise GatewayError(
            status.HTTP_400_BAD_REQUEST,
            f"Unknown model '{exc.name}'. Available models: {', '.join(exc.available)}.",
            code="model_not_found",
            param="model",
        ) from None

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

    completion = result.completion
    if record is not None:
        record.provider = result.provider.name
        record.attempts = result.attempts
        record.fallback_used = result.fallback_used
        if completion.usage is not None:
            record.prompt_tokens = completion.usage.prompt_tokens
            record.completion_tokens = completion.usage.completion_tokens

    completion.model = body.model
    response.headers["x-gateway-provider"] = result.provider.name
    response.headers["x-gateway-upstream-model"] = result.route.model
    response.headers["x-gateway-attempts"] = str(result.attempts)
    response.headers["x-gateway-fallback"] = str(result.fallback_used).lower()
    return completion


@router.get("/models", response_model=ModelList)
async def list_models(_: ApiKeyDep, request: Request) -> ModelList:
    routes = _model_router(request).routes()
    return ModelList(
        data=[ModelInfo(id=name, owned_by=route.provider) for name, route in routes.items()]
    )
