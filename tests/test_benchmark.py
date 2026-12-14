"""Step 3.5: benchmark sequence, summary maths, report, and the mock provider server."""

import json
import math
from pathlib import Path

import httpx
import pytest

from benchmarks.mock_providers import app as mock_app
from benchmarks.run_benchmark import (
    RequestResult,
    build_sequence,
    load_questions,
    render_markdown,
    summarize,
)

QUESTIONS = Path(__file__).resolve().parent.parent / "benchmarks" / "questions.json"


def test_question_file_is_well_formed() -> None:
    questions = load_questions(QUESTIONS)
    assert len(questions) >= 40
    assert len({q.id for q in questions}) == len(questions)
    assert all(q.text != q.paraphrase for q in questions)


def test_sequence_mix_and_order() -> None:
    items = build_sequence(load_questions(QUESTIONS), seed=42)
    kinds = [item.kind for item in items]
    assert len(items) == 100
    assert (kinds.count("new"), kinds.count("repeat"), kinds.count("paraphrase")) == (40, 30, 30)
    seen: set[str] = set()
    for item in items:  # a repeat or paraphrase always comes after its original
        if item.kind == "new":
            seen.add(item.question_id)
        else:
            assert item.question_id in seen


def test_sequence_is_reproducible() -> None:
    questions = load_questions(QUESTIONS)
    assert build_sequence(questions, seed=1) == build_sequence(questions, seed=1)
    assert build_sequence(questions, seed=1) != build_sequence(questions, seed=2)


def _result(kind: str, latency: float, cache: str = "miss", status: int = 200) -> RequestResult:
    return RequestResult(kind=kind, latency_ms=latency, status_code=status, cache=cache)


def test_summary_maths() -> None:
    results = [
        _result("new", 400),
        _result("new", 600),
        _result("repeat", 10, cache="exact"),
        _result("paraphrase", 50, cache="semantic"),
        _result("paraphrase", 500),
        _result("new", 100, status=502),
    ]
    summary = summarize(results)
    assert summary["requests"] == 6
    assert summary["errors"] == 1
    assert summary["provider_calls"] == 3
    assert summary["cache_hits"] == {"exact": 1, "semantic": 1}
    assert summary["hit_rate"] == pytest.approx(2 / 5)
    assert summary["latency_ms"]["avg"] == pytest.approx((400 + 600 + 10 + 50 + 500) / 5)
    assert summary["latency_ms"]["p50"] == 400
    assert summary["latency_ms"]["avg_cache_hit"] == pytest.approx(30)
    assert summary["by_kind"]["paraphrase"]["hits"] == 1


def test_markdown_report_has_both_columns() -> None:
    before = summarize([_result("new", 400), _result("repeat", 420)])
    after = summarize([_result("new", 400), _result("repeat", 8, cache="exact")])
    report = render_markdown(
        {"label": "simulated", "model": "fast", "before": before, "after": after}
    )
    assert "| Metric | Without cache | With cache |" in report
    assert "simulated" in report
    assert "50%" in report


# --- mock provider server ---


@pytest.fixture
async def mock() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock") as client:
        yield client  # type: ignore[misc]


async def test_mock_groq_chat_is_openai_shaped(mock: httpx.AsyncClient) -> None:
    response = await mock.post(
        "/openai/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "Hi [EMAIL_1]"}]},
    )
    body = response.json()
    assert body["choices"][0]["finish_reason"] == "stop"
    assert "[EMAIL_1]" in body["choices"][0]["message"]["content"]
    assert body["usage"]["prompt_tokens"] > 0


async def test_mock_groq_stream(mock: httpx.AsyncClient) -> None:
    response = await mock.post(
        "/openai/v1/chat/completions",
        json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.text.rstrip().endswith("data: [DONE]")


async def test_mock_gemini_generate_and_stream(mock: httpx.AsyncClient) -> None:
    body = {"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}
    plain = await mock.post("/v1beta/models/gemini-x:generateContent", json=body)
    assert plain.json()["candidates"][0]["finishReason"] == "STOP"
    streamed = await mock.post("/v1beta/models/gemini-x:streamGenerateContent?alt=sse", json=body)
    assert streamed.text.startswith("data: ")


async def _embed(mock: httpx.AsyncClient, text: str) -> list[float]:
    response = await mock.post(
        "/v1beta/models/gemini-embedding-2:embedContent",
        json={"content": {"parts": [{"text": f"task: sentence similarity | query: {text}"}]}},
    )
    return response.json()["embedding"]["values"]


async def test_mock_embeddings_are_normalised_and_word_based(mock: httpx.AsyncClient) -> None:
    a = await _embed(mock, "What is the capital of France?")
    b = await _embed(mock, "what is the capital of france")
    c = await _embed(mock, "How do I bake sourdough bread?")
    assert len(a) == 768
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-6)
    cosine = lambda x, y: sum(p * q for p, q in zip(x, y, strict=True))  # noqa: E731
    assert cosine(a, b) > 0.99
    assert cosine(a, c) < 0.5


def test_results_folder_is_documented() -> None:
    readme = QUESTIONS.parent / "README.md"
    assert "simulated" in readme.read_text().lower()
    json.loads(QUESTIONS.read_text())
