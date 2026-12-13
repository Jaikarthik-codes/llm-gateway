# Benchmark

`run_benchmark.py` sends 100 mixed prompts (40 new, 30 exact repeats, 30 paraphrases)
through a running gateway twice: once with `Cache-Control: no-store` (every request goes
to a provider) and once with the caches on. Each phase uses a fresh API key, so its cache
starts empty. Results go to `results/<name>.json` and `results/<name>.md`.

## Real run (needs provider keys)

```bash
docker compose up -d                       # with GROQ_API_KEY / GEMINI_API_KEY in .env
ADMIN_TOKEN=... uv run python benchmarks/run_benchmark.py --label "real: Groq + Gemini" --name real
```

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
