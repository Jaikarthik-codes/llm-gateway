# Benchmark

`run_benchmark.py` sends 100 mixed prompts (40 new, 30 exact repeats, 30 paraphrases)
through a running gateway twice: once with `Cache-Control: no-store` (every request goes
to a provider) and once with the caches on. Each phase uses a fresh API key, so its cache
starts empty. Results go to `results/<name>.json` and `results/<name>.md`.

## Real run against the live deploy

Uses one existing API key for both phases. The system prompt then carries a run tag, so
this run starts with an empty cache even if the key was used before (the exact and
semantic cache keys both include the system prompt):

```bash
export GATEWAY_URL=https://YOUR-SERVICE.onrender.com GATEWAY_API_KEY=gw_...
uv run python benchmarks/run_benchmark.py --name real \
  --label "real: live Render deploy, Groq openai/gpt-oss-20b + Gemini embeddings" \
  --system "Answer in at most three sentences." --warmup 5 --rpm 25 --tpm 6000
```

- `--warmup 5`: five requests before the run, not counted, to wake a sleeping host.
- `--rpm` / `--tpm`: pacing under Groq's free tier (30 requests/min, 8K tokens/min for
  `openai/gpt-oss-20b`). Without it the gateway falls back to Gemini on 429 (as designed)
  and the run measures the fallback. The pause happens before the timer starts, so it
  never counts as latency.
- `--system`: gpt-oss is a reasoning model; an open question used ~1,700 tokens without a
  length instruction and ~340 with it, which keeps 140+ calls inside the free daily limits.

Each line of progress (phase, kind, status, cache, provider, latency, tokens) goes to
stderr. Latency is measured from the machine running the script, so it includes the
network round trip to the gateway; the report gives a `GET /health` baseline for that.

## Real run on your machine

```bash
docker compose up -d                       # with GROQ_API_KEY / GEMINI_API_KEY in .env
ADMIN_TOKEN=... uv run python benchmarks/run_benchmark.py --label "real: Groq + Gemini" --name local
```

With `ADMIN_TOKEN` (and no `GATEWAY_API_KEY`) the script creates two fresh keys instead.

## Simulated run (no keys)

`mock_providers.py` imitates the Groq and Gemini APIs with a fixed delay
(`MOCK_LATENCY_MS`, default 400 ms ± 150 ms). Its embeddings are a toy bag-of-words hash,
**not** a real embedding model, so simulated semantic-cache numbers only show the
mechanism. Treat every simulated number as an illustration, not a measurement of real
providers.

```bash
uv run uvicorn benchmarks.mock_providers:app --port 9100 &
GROQ_BASE_URL=http://localhost:9100/openai/v1 GEMINI_BASE_URL=http://localhost:9100/v1beta \
  GROQ_API_KEY=mock GEMINI_API_KEY=mock uv run uvicorn app.main:create_app --factory --port 8000 &
ADMIN_TOKEN=... uv run python benchmarks/run_benchmark.py --label "simulated: mock providers" --name simulated
```
