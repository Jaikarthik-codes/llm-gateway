# CLAUDE.md: LLM Gateway

## What this project is
A self-hosted gateway that sits between apps and LLM providers. Apps call one
OpenAI-compatible endpoint; the gateway handles auth, routing, fallback,
semantic caching, rate limits, cost tracking and PII masking.
Portfolio project for a Python backend + AI role. Code quality matters more than feature count.

## How to work in this repo (read every session)
1. Read PLAN.md. Continue from the first unchecked step. Never skip ahead.
2. Do one step at a time: write code, write tests, run them, then tick the box.
3. After each finished step: run `ruff check .` and `pytest`, commit with a clear
   message, and push. Small commits, one step each.
4. Add a dated line to the "Progress log" at the bottom of PLAN.md before you stop,
   saying what is done and what is next. A new session must be able to resume from it.
5. If a step is blocked (missing key, failing service), write why in PLAN.md and
   move to the next step that does not depend on it.
6. Library APIs change. Check current official docs for FastAPI, SQLAlchemy,
   pgvector, Groq and Gemini before using them. Never guess model names or endpoints.

## Stack
- Python 3.12, FastAPI, Pydantic v2, pydantic-settings
- PostgreSQL 16 + pgvector, SQLAlchemy 2.x (async) + asyncpg, Alembic migrations
- Redis (rate limiting, short-term cache)
- httpx (async) for provider calls
- pytest + pytest-asyncio, respx for mocking HTTP
- ruff for lint/format
- Docker + docker compose for local run; GitHub Actions for CI
- Providers: Groq and Google Gemini (free tiers). Embeddings: Gemini embedding model.

## Rules
- Secrets only from environment variables. Never commit .env. Keep .env.example updated.
- Never call real providers in tests; mock them with respx.
- Every endpoint validates input with Pydantic and returns clear JSON errors.
- Async everywhere in request paths. No blocking calls.
- Structured JSON logs with a request_id on every line.
- Keep files small and modules focused. Type hints everywhere.

## Layout
app/
  main.py            FastAPI app, routers, lifespan
  config.py          settings from env
  api/               routes: chat, keys, stats, health
  providers/         base.py (interface), groq.py, gemini.py
  services/          router (fallback), cache, ratelimit, cost, pii
  db/                models.py, session.py
  schemas/           OpenAI-compatible request/response models
migrations/          Alembic
tests/
dashboard/           simple static page served by FastAPI
