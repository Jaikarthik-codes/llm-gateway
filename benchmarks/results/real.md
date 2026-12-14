**real: live Render deploy, Groq openai/gpt-oss-20b + Gemini embeddings** · model `fast` · 2026-12-14

| Metric | Without cache | With cache |
|---|---:|---:|
| Requests | 100 | 100 |
| Errors | 0 | 0 |
| Provider calls | 100 | 43 |
| Answered by (groq / gemini) | 100 / 0 | 43 / 0 |
| Cache hit rate | 0% | 57% |
| Exact / semantic hits | 0 / 0 | 30 / 27 |
| Avg latency | 906 ms | 914 ms |
| p50 latency | 869 ms | 905 ms |
| p95 latency | 1,381 ms | 1,631 ms |
| Avg latency, provider call | 906 ms | 1,374 ms |
| Avg latency, cache hit | - | 566 ms |
| Avg latency, exact hit | - | 344 ms |
| Avg latency, semantic hit | - | 813 ms |
| Provider tokens | 28,330 | 12,256 |
| Cost at list prices | $0.0083 | $0.0036 |

With cache: 30/30 exact repeats and 27/30 paraphrases were served from cache.

- Not counted: 5 warm-up requests before the run (first 1,574 ms, then avg 793 ms).
- Baseline: `GET /health` (network round trip + Postgres + Redis) took 292 ms (median of 5), so that much of every number above is network and the database, not the gateway or a provider.
- System prompt on every request: `Answer in at most three sentences.` (+ run tag).
- Paced to at most 25 requests/min and 6,000 provider tokens/min (free-tier limits).
