"""Offline mock of the Groq and Gemini APIs, for demos and the simulated benchmark.

    uv run uvicorn benchmarks.mock_providers:app --port 9100

Then start the gateway with GROQ_BASE_URL=http://localhost:9100/openai/v1 and
GEMINI_BASE_URL=http://localhost:9100/v1beta (any non-empty API keys).

Answers are canned text with a realistic delay (MOCK_LATENCY_MS +/- MOCK_JITTER_MS).
Embeddings are a toy bag-of-words hash, NOT a real embedding model: semantic-cache
results from this server only show the mechanism, not real-world hit rates.
"""

import asyncio
import hashlib
import json
import math
import os
import random
import re
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

LATENCY_MS = float(os.environ.get("MOCK_LATENCY_MS", "400"))
JITTER_MS = float(os.environ.get("MOCK_JITTER_MS", "150"))
EMBED_LATENCY_MS = float(os.environ.get("MOCK_EMBED_LATENCY_MS", "40"))
DIMS = 768
STOPWORDS = {
    "a", "an", "the", "is", "are", "what", "how", "do", "does", "i", "in", "of", "to", "and",
    "can", "you", "explain", "me", "for", "on", "it", "which", "why", "we", "use", "with",
}  # fmt: skip

app = FastAPI(title="Mock LLM providers")
_rng = random.Random(42)  # noqa: S311 (simulation, not security)


async def _delay(base_ms: float) -> None:
    jitter = _rng.uniform(-JITTER_MS, JITTER_MS) if base_ms == LATENCY_MS else 0
    await asyncio.sleep(max(0.0, base_ms + jitter) / 1000)


def _answer(question: str) -> str:
    placeholders = " ".join(re.findall(r"\[[A-Z]+_\d+\]", question))
    return f"(mock answer) You asked: {question[:120]} {placeholders}".strip()


def _tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3))


def _sse(events: list[dict[str, Any] | str]) -> StreamingResponse:
    async def body() -> AsyncIterator[str]:
        for event in events:
            data = event if isinstance(event, str) else json.dumps(event)
            yield f"data: {data}\n\n"
            await asyncio.sleep(0.01)

    return StreamingResponse(body(), media_type="text/event-stream")


@app.post("/openai/v1/chat/completions")
async def groq_chat(request: Request) -> Any:
    body = await request.json()
    question = body["messages"][-1].get("content") or ""
    answer = _answer(question)
    usage = {"prompt_tokens": _tokens(question), "completion_tokens": _tokens(answer)}
    await _delay(LATENCY_MS)
    if body.get("stream"):
        words = answer.split(" ")
        chunks: list[dict[str, Any] | str] = [
            {"choices": [{"index": 0, "delta": {"content": w + " "}, "finish_reason": None}]}
            for w in words
        ]
        chunks += [
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": usage},
            "[DONE]",
        ]
        return _sse(chunks)
    return JSONResponse(
        {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": body.get("model"),
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": answer},
                 "finish_reason": "stop"}
            ],
            "usage": usage,
        }
    )  # fmt: skip


def _embedding(text: str) -> list[float]:
    """Feature-hashed bag of words: same words -> same vector. A toy, not a model."""
    vector = [0.0] * DIMS
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        word = word.removesuffix("s")
        digest = hashlib.sha256(word.encode()).digest()
        index = int.from_bytes(digest[:4], "big") % DIMS
        vector[index] += 1.0 if digest[4] % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


@app.post("/v1beta/models/{model_action}")
async def gemini(model_action: str, request: Request) -> Any:
    _, _, action = model_action.partition(":")
    body = await request.json()
    if action == "embedContent":
        await asyncio.sleep(EMBED_LATENCY_MS / 1000)
        text = body["content"]["parts"][0]["text"].split("query:", 1)[-1]
        return {"embedding": {"values": _embedding(text)}}

    question = body["contents"][-1]["parts"][-1]["text"]
    answer = _answer(question)
    usage = {"promptTokenCount": _tokens(question), "candidatesTokenCount": _tokens(answer)}
    await _delay(LATENCY_MS)
    if action == "streamGenerateContent":
        words = answer.split(" ")
        chunks: list[dict[str, Any] | str] = [
            {"candidates": [{"content": {"role": "model", "parts": [{"text": w + " "}]}}]}
            for w in words[:-1]
        ]
        chunks.append(
            {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": words[-1]}]},
                     "finishReason": "STOP"}
                ],
                "usageMetadata": usage,
            }
        )  # fmt: skip
        return _sse(chunks)
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": answer}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": usage,
    }
