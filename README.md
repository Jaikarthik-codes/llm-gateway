# LLM Gateway

[![CI](https://github.com/Jaikarthik-codes/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Jaikarthik-codes/llm-gateway/actions/workflows/ci.yml)

A self-hosted gateway between your apps and LLM providers (Groq and Google Gemini).
Apps call **one OpenAI-compatible endpoint**; the gateway handles auth, routing,
retries and fallback, exact and semantic caching, rate limits, cost tracking and
PII masking. Any OpenAI SDK works by changing only `base_url`.

Built with Python 3.12, FastAPI, PostgreSQL + pgvector, Redis, httpx and SQLAlchemy 2 (async).

**Live:** <https://llm-gateway-1-d3dt.onrender.com> ([`/health`](https://llm-gateway-1-d3dt.onrender.com/health),
[`/docs`](https://llm-gateway-1-d3dt.onrender.com/docs)), on free plans: Render + Neon + Upstash.
It sleeps after 15 idle minutes, so the first request can take about a minute.

## The problem

Calling LLM providers directly from every app causes the same problems again and again:

- **Outages and 429s**: one provider slows down or rate-limits you, and your feature breaks.
- **Paying twice**: the same (or almost the same) question is answered from scratch each time.
- **No cost visibility**: nobody knows which app spends what.
- **Personal data leaves your system**: emails, phone numbers and card numbers go to a third party.
- **Lock-in**: each provider has its own API shape.

The gateway solves these once, in one place.

## Architecture

```mermaid
flowchart LR
    client["Client app<br/>(any OpenAI SDK)"] -->|"POST /v1/chat/completions"| auth

    subgraph gateway["LLM Gateway (FastAPI)"]
        direction LR
        auth["API key auth<br/>+ requests/min limit"] --> pii["PII masking"]
        pii --> exact{"Exact cache<br/>(Redis)"}
        exact -->|miss| semantic{"Semantic cache<br/>(pgvector)"}
        semantic -->|miss| budget["Tokens/day budget"]
        budget --> router["Router: retries, fallback,<br/>circuit breaker"]
    end

    exact -->|hit| client
    semantic -->|hit| client
    semantic -. "embed last user message" .-> embed["Gemini embeddings"]
    router --> groq["Groq"]
    router --> gemini["Gemini"]
    gateway -. "one row per call" .-> pg[("Postgres<br/>requests, api_keys,<br/>cache_entries")]
    dashboard["Dashboard<br/>/dashboard"] -->|"GET /admin/stats"| pg
```

The request path, in order:

1. **Auth + requests-per-minute limit** (Redis sliding window).
2. **PII masking**: emails, phones (incl. `+91`), card numbers (Luhn-checked) and Aadhaar-like
   numbers become placeholders like `[EMAIL_1]`. Everything after this step sees only placeholders.
3. **Exact cache** (Redis): hash of the normalised request.
4. **Semantic cache** (pgvector): embedding of the last user message, cosine similarity above a threshold.
5. **Tokens-per-day budget**: only checked before a provider call, so cache hits stay free.
6. **Router**: model name → provider (`models.yaml`), retries with backoff, fallback model, circuit breaker.
7. **After the answer**: store in both caches, count tokens, price the call, restore PII, log one row.

## Features

| Feature | How it works |
|---|---|
| OpenAI-compatible API | `POST /v1/chat/completions` (incl. `stream=true` SSE), `GET /v1/models`; tested with the official `openai` SDK |
| Two providers | Groq (OpenAI-style API) and Gemini (native `generateContent`), mapped to one response shape |
| Routing | `models.yaml`: gateway model name → provider + model id; unknown model → `400 model_not_found` |
| Retries + fallback | Timeouts, 429 and 5xx retried with exponential backoff + jitter, then the fallback model; a long `Retry-After` switches provider at once |
| Circuit breaker | After N failures in a row a provider is skipped for a cooldown, then one trial call |
| Exact cache | Redis, SHA-256 of model + messages + sampling options, TTL, per API key |
| Semantic cache | Gemini embeddings (768-d) in pgvector with an HNSW index; a hit also needs the same model and conversation context |
| Rate limits | Per key: requests/minute (atomic Lua sliding window) and tokens/day; `429` + `Retry-After` |
| Cost tracking | Price table in `models.yaml`, `Decimal` maths, cost and "saved by cache" per request; `GET /v1/usage` |
| PII masking | Masked before cache, embeddings and providers; restored per caller (also across stream chunks) |
| Observability | JSON logs with a `request_id` on every line; one `requests` row per call; `GET /admin/stats`; dashboard |
| Admin | Create / list / revoke API keys (only a SHA-256 hash is stored); per-key limits |

### Dashboard

![Gateway dashboard with sample data](docs/dashboard.png)

*Sample data. The page calls `/admin/stats` every 15 seconds; every chart also has a table view.*

## Quick start

### Try it without any API keys (mock providers)

```bash
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build
```

This starts Postgres, Redis, the gateway and a mock of the Groq and Gemini APIs
(canned answers, ~400 ms delay). The admin token is `local-demo-admin-token-change-me`.

### Run with real providers

```bash
cp .env.example .env      # set ADMIN_TOKEN and GROQ_API_KEY and/or GEMINI_API_KEY
docker compose up --build
```

The container runs database migrations on start. Missing or invalid settings stop it
with one clear message, e.g. `ADMIN_TOKEN: required but not set`.

### Use it

Create an API key for an app (admin only; the full key is shown once):

```bash
curl -X POST localhost:8000/admin/keys \
  -H "Authorization: Bearer $ADMIN_TOKEN" -H "Content-Type: application/json" \
  -d '{"name": "my-app", "requests_per_minute": 60}'
```

Call it with the OpenAI SDK; only `base_url` and the key change:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="gw_...")
reply = client.chat.completions.create(
    model="fast",  # or "smart", or a provider model id from models.yaml
    messages=[{"role": "user", "content": "What is an API gateway?"}],
)
print(reply.choices[0].message.content)
```

`scripts/demo_openai_client.py` shows more (cache hit, streaming, PII, errors):

```bash
GATEWAY_API_KEY=gw_... uv run python scripts/demo_openai_client.py
```

Useful response headers: `x-cache` (`exact` / `semantic` / `miss`), `x-gateway-provider`,
`x-gateway-fallback`, `x-gateway-attempts`, `x-gateway-cost-usd`, `x-pii-masked`,
`x-ratelimit-remaining-requests`, `x-request-id`.
Request headers: `Cache-Control: no-cache | no-store`, `x-pii-restore: false`.

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/v1/chat/completions` | API key | Chat completion (normal or `stream=true`) |
| GET | `/v1/models` | API key | Models this gateway serves |
| GET | `/v1/usage?days=30` | API key | Requests, tokens and cost for the calling key |
| POST / GET / DELETE | `/admin/keys` | Admin token | Create, list, revoke API keys |
| GET | `/admin/stats?hours=24` | Admin token | Gateway-wide stats (dashboard data) |
| GET | `/health` | none | Postgres and Redis reachability (503 if one is down) |
| GET | `/dashboard/` | token in page | Dashboard |
| GET | `/docs` | none | OpenAPI docs |

## Benchmark

`benchmarks/run_benchmark.py` sends 100 mixed prompts (40 new, 30 exact repeats,
30 paraphrases) twice: once with caching off (`Cache-Control: no-store`) and once with it on.

**Real run against the live deploy** (2026-12-14). Render + Neon (Singapore) + Upstash (Mumbai);
model `fast` = Groq `openai/gpt-oss-20b`; Gemini embeddings for the semantic cache.
5 warm-up requests were sent first and not counted. The run was paced under Groq's free-tier
limits, so **every answer came from Groq** (0 fallbacks, 0 errors).

| Metric | Without cache | With cache |
|---|---:|---:|
| Provider calls | 100 | 43 |
| Cache hit rate | 0% | **57%** |
| Exact / semantic hits | 0 / 0 | 30 / 27 |
| Provider tokens | 28,330 | 12,256 |
| Cost at list prices | $0.0083 | $0.0036 |
| Avg latency, all requests | 906 ms | 914 ms |
| Avg latency, exact hit | - | 344 ms |
| Avg latency, semantic hit | - | 813 ms |
| Avg latency, provider call | 906 ms | 1,374 ms |

What the numbers say:

- **Caching cut provider calls, tokens and cost by 57%.** Only 43 of 100 requests reached
  Groq, so with this mix the same free-tier quota serves about 2.3× as many requests.
- **The semantic cache works with real embeddings:** 27 of 30 paraphrases hit (2 of 30 with the
  toy embeddings of the simulated run), and none of the 40 different questions got another
  question's answer.
- **An exact hit is 2.6× faster than a Groq call** (344 ms vs 906 ms). About 290 ms of every
  number is fixed overhead: the test machine was in the US, and `GET /health` (network round
  trip + one Postgres and one Redis check) took 292 ms.
- **Average latency did not improve, and that is an honest result.** Groq answers a short prompt in
  under a second. A semantic hit needs a Gemini embedding call plus a pgvector search, which
  takes about as long. With caching on, a miss also does the cache work before replying
  (exact lookup, embedding, vector search, writing both caches), so misses took 1,374 ms
  instead of 906 ms. Next steps: write the caches after the response is sent (as the request
  log already does), and put Redis in the same region as the API.
- During warm-up, `Warm-up 2: reply with the single word OK.` was a semantic hit for
  `Warm-up 1: …` (the answer "OK" was still right). Prompts that differ only in a number embed
  almost identically, which is why the threshold stays high and the context must match.

Every request used the system prompt "Answer in at most three sentences." because gpt-oss is a
reasoning model: one open question used ~1,700 tokens without it and ~340 with it, and 140+ long
answers would not fit Groq's free daily token limit. Full report:
[`benchmarks/results/real.md`](benchmarks/results/real.md) (per-request data in `real.json`).
The earlier offline run with mock providers is in
[`benchmarks/results/simulated.md`](benchmarks/results/simulated.md).
How to run it yourself: [`benchmarks/README.md`](benchmarks/README.md).

## Design decisions and trade-offs

- **OpenAI-compatible API, not a new one.** Clients switch by changing `base_url`; errors use
  OpenAI's `{"error": {...}}` shape so SDKs raise their normal typed exceptions.
- **Typed provider errors with a `retryable` flag.** Retry/fallback logic stays generic:
  timeouts, 429 and 5xx retry; a bad request (400) never retries or falls back, because
  another provider would reject it too. Auth errors skip retries but do fall back.
- **Streaming commits at the first byte.** Retries and fallback work until the first chunk;
  after that a failure is sent as an error event, because text already sent can't be taken back.
- **Mask PII before the cache.** Cache keys, embeddings and stored answers only contain
  placeholders, and a cached answer is restored with *each* caller's own values. Trade-off:
  regex detection misses free-text PII such as names and addresses.
- **Cache scoped per API key by default.** One app never receives another app's cached
  answer. Sharing (`CACHE_SHARED_ACROSS_KEYS=true`) raises the hit rate when that is acceptable.
- **Semantic cache is conservative.** A hit needs the same model and the same conversation
  context (hashed), plus cosine similarity ≥ 0.95. "Capital of France?" and
  "capital of Germany?" can embed close together, so a wrong answer is worse than a miss.
- **SHA-256 for API keys, not bcrypt.** Keys are 256-bit random values, so brute force isn't
  realistic and a fast hash allows a unique-index lookup on every request.
- **Sliding-window log in a Lua script** for requests/minute: exact (no 2× burst at window
  edges like a fixed window) and atomic across workers. Costs one sorted-set entry per request.
- **Token budget is a soft limit.** Tokens are only known after the answer, so one request can
  overshoot. Cache hits don't use the budget.
- **Fail open on Redis problems** for caching and rate limiting: availability over strictness.
- **Circuit breaker in process memory.** Simple and fast; with several instances each keeps its
  own state (Redis would share it at the cost of a round trip per call).
- **Costs at list prices, in `Decimal`.** Free tiers bill $0, so list prices show what the
  traffic is worth and what the cache saved; floats would drift when summing tiny amounts.
- **Request logging after the response.** A pure ASGI middleware writes the row after the
  last byte is sent, so logging adds no latency and a failed write never breaks a response.

## Project layout

```text
app/
  main.py              app factory, lifespan (DB, Redis, HTTP client, services)
  config.py            settings from env, fail fast with one clear message
  api/                 chat (+ chat_handler), keys, usage, stats, health, errors, deps
  providers/           base (interface, errors, SSE), groq, gemini, embeddings, registry
  services/            router, fallback, circuit_breaker, cache, semantic_cache,
                       ratelimit, pricing, pii, request_log, api_keys
  db/                  models, session, redis
  schemas/             OpenAI-compatible request/response models
migrations/            Alembic (async)
dashboard/             static dashboard page
benchmarks/            benchmark script, questions, offline mock providers, results
scripts/               OpenAI SDK demo, container start script
docs/deploy.md         free deployment: Render + Neon + Upstash
models.yaml            model routes, fallbacks and prices
```

## Development

```bash
uv sync                    # install (Python 3.12)
uv run ruff check .        # lint
uv run ruff format .       # format
uv run pytest              # tests need Postgres (with pgvector) and Redis
```

Tests run against real Postgres and Redis (CI uses service containers), and never call real
providers: every HTTP call to Groq or Gemini is mocked with `respx`. The suite (300+ tests)
includes an end-to-end story test with every feature switched on, a test that models match
migrations, and compatibility tests with the official OpenAI SDK.

## Deployment

Live at <https://llm-gateway-1-d3dt.onrender.com>. [`docs/deploy.md`](docs/deploy.md) has the exact
steps used: Render (Docker web service) + Neon (Postgres with pgvector, Singapore) + Upstash
(Redis, Mumbai), all on free plans.

## Configuration

All settings come from environment variables; see [`.env.example`](.env.example) for the full
list with comments. Required: `DATABASE_URL`, `REDIS_URL`, `ADMIN_TOKEN`, and at least one of
`GROQ_API_KEY` / `GEMINI_API_KEY`.
