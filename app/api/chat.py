"""OpenAI-compatible endpoints: POST /v1/chat/completions and GET /v1/models."""

from typing import Literal

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.chat_handler import ChatHandler
from app.api.deps import ApiKeyDep, RateLimitedKeyDep, SettingsDep
from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.router import ModelRouter

router = APIRouter(prefix="/v1", tags=["chat"])


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


@router.post(
    "/chat/completions",
    response_model=ChatCompletion,
    responses={200: {"content": {"text/event-stream": {}}, "description": "stream=true"}},
)
async def chat_completions(
    body: ChatCompletionRequest,
    api_key: RateLimitedKeyDep,
    settings: SettingsDep,
    request: Request,
    response: Response,
) -> ChatCompletion | StreamingResponse:
    handler = ChatHandler(body, api_key, settings, request, response)
    if body.stream:
        return await handler.stream()
    return await handler.complete()


@router.get("/models", response_model=ModelList)
async def list_models(_: ApiKeyDep, request: Request) -> ModelList:
    model_router: ModelRouter = request.app.state.model_router
    return ModelList(
        data=[
            ModelInfo(id=name, owned_by=route.provider)
            for name, route in model_router.routes().items()
        ]
    )
