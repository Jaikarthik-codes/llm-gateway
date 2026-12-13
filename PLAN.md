# PLAN.md: LLM Gateway build plan

Rule: continue from the first unchecked box. Tick a box only when its tests pass.

## Milestone 1: Foundation (Dec 14)
- [x] 1.1 Project setup: pyproject, ruff, pytest, app/ layout, .gitignore, .env.example, README stub
- [x] 1.2 docker-compose with api, postgres (pgvector image) and redis; `GET /health` checks db and redis
- [x] 1.3 Settings via pydantic-settings; app fails fast with a clear message if a required env var is missing
- [x] 1.4 DB models + first Alembic migration: api_keys, requests (log), cache_entries (with vector column)
- [x] 1.5 API keys: admin endpoint to create/list/revoke keys; store only a hash; auth dependency on Bearer token
- [x] 1.6 OpenAI-compatible schemas for POST /v1/chat/completions (messages, model, temperature, max_tokens, stream)
- [x] 1.7 Provider interface + Groq adapter (non-streaming), mapped to the OpenAI response shape; tests with respx
- [x] 1.8 Gemini adapter (non-streaming), same shape; tests
- [x] 1.9 Model routing: model name maps to provider (config file); unknown model returns 400
- [x] 1.10 Request logging: every call stored with key, provider, model, tokens, latency, status

## Milestone 2: Smart features (Dec 15)
- [x] 2.1 Fallback: on timeout/429/5xx, retry with backoff, then switch to the backup provider; log which one answered
- [x] 2.2 Simple circuit breaker: skip a provider for N seconds after repeated failures
- [x] 2.3 Exact cache in Redis (hash of normalized request), with TTL
- [x] 2.4 Semantic cache: embed the last user message, pgvector similarity search, threshold in config; return cached answer with header `x-cache: semantic`
- [x] 2.5 Rate limiting per API key in Redis (requests per minute + tokens per day), 429 with Retry-After
- [x] 2.6 Cost tracking: price table per model in config; cost stored per request; `GET /v1/usage` per key
- [x] 2.7 PII masking: emails, phone numbers (incl. Indian +91), card-like numbers, Aadhaar-like 12 digits masked before sending; option to restore in response
- [x] 2.8 Integration test: full request path with mocked providers covering cache hit, fallback and rate limit

## Milestone 3: Ship (Dec 16)
- [x] 3.1 Streaming (SSE) for /v1/chat/completions on both providers
- [x] 3.2 Stats endpoint: requests, cache hit rate, avg latency, cost saved, provider split (last 24h)
- [x] 3.3 Dashboard: one static HTML page calling the stats endpoint, auto-refresh
- [x] 3.4 Demo: script showing the official OpenAI Python client pointed at the gateway by changing base_url
- [ ] 3.5 Benchmark script: run 100 mixed prompts, record cache hit rate and latency before/after; save results for README
  - BLOCKED (real numbers): needs GROQ_API_KEY and GEMINI_API_KEY. Done: script, offline mock providers, simulated run saved in benchmarks/results/simulated.{md,json} (clearly labelled). To finish: run `benchmarks/run_benchmark.py --name real` against real providers, then tick.
- [x] 3.6 GitHub Actions CI: ruff + pytest with postgres and redis services
- [ ] 3.7 Deploy to a free host; write the exact steps in docs/deploy.md
  - BLOCKED (actual deploy): needs Render, Neon and Upstash accounts (+ provider keys). Done: docs/deploy.md with exact steps, container start script (migrations + $PORT), image verified locally on a fresh DB. To finish: follow docs/deploy.md, add the live URL to the README, then tick.
- [x] 3.8 README: problem, architecture diagram (mermaid), features, benchmark numbers, how to run, design decisions and trade-offs

## Progress log
(Add one dated line per session: done / next / blockers.)
- 2026-12-13: Milestone 1 done (1.1–1.10), 127 tests green. Also added JSON logs with request_id (CLAUDE.md rule). Decisions: uv + uv.lock; tests use httpx ASGITransport (Starlette TestClient now wants httpx2); app factory (`uvicorn --factory app.main:create_app`); vector(768) for gemini-embedding-2; models.yaml routes (Groq free tier: openai/gpt-oss-20b/120b; Gemini free tier: gemini-4-hydrogen, gemini-3.5-flash-lite); chat endpoint wired in 1.9; only authenticated calls stored in `requests`. Next: 2.1 fallback.
- 2026-12-13: Milestone 2 done (2.1–2.8), 273 tests green. Decisions: fallbacks are other model names in models.yaml (one level); circuit breaker in memory per process; exact + semantic cache scoped per API key by default; semantic match needs same model + context hash, threshold 0.95; token budget checked only before provider calls (cache hits free); limiter fails open; prices are paid-tier list prices in models.yaml (Decimal); PII masked before cache/embedding/provider, restored per caller. Next: 3.1 streaming (refactor endpoint steps into a shared pipeline first).
- 2026-12-13: Milestone 3 done except two blocked steps; 319 tests green, CI green. Done: 3.1 streaming (shared ChatHandler, OpenAI SDK compat tests), 3.2 /admin/stats, 3.3 dashboard, 3.4 SDK demo, 3.6 CI, 3.8 README; plus offline mock providers + docker-compose.mock.yml (keyless demo) and fix: no-store skipped embedding call. BLOCKED: 3.5 real benchmark (needs GROQ_API_KEY + GEMINI_API_KEY; simulated run saved), 3.7 live deploy (needs Render/Neon/Upstash accounts; docs/deploy.md ready). Deferred minors: expired cache_entries rows are never deleted (add cleanup); pgvector HNSW post-filtering can cause false semantic misses with many keys (pgvector 0.8 iterative scans); streaming latency logged is full stream time (no time-to-first-token); final review was a self-review. Next: get keys -> run `benchmarks/run_benchmark.py --name real`, update README numbers, tick 3.5; then deploy per docs/deploy.md and tick 3.7.
