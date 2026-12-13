# LLM Gateway

A self-hosted gateway that sits between your apps and LLM providers (Groq, Google Gemini).
Apps call one OpenAI-compatible endpoint; the gateway handles auth, routing, fallback,
semantic caching, rate limits, cost tracking and PII masking.

> Work in progress. See [PLAN.md](PLAN.md) for the build plan and progress log.

## Quick start (local)

```bash
uv sync
cp .env.example .env   # then fill in the values
uv run uvicorn app.main:app --reload
```

## Development

```bash
uv run ruff check .
uv run pytest
```
