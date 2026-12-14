**simulated: mock providers (400 ms ± 150 ms), toy embeddings** · model `fast` · 2026-12-13

| Metric | Without cache | With cache |
|---|---:|---:|
| Requests | 100 | 100 |
| Errors | 0 | 0 |
| Provider calls | 100 | 68 |
| Cache hit rate | 0% | 32% |
| Exact / semantic hits | 0 / 0 | 30 / 2 |
| Avg latency | 422 ms | 326 ms |
| p50 latency | 415 ms | 393 ms |
| p95 latency | 558 ms | 586 ms |
| Avg latency, cache hit | - | 10 ms |
| Cost at list prices | $0.0007 | $0.0005 |

With cache: 30/30 exact repeats and 2/30 paraphrases were served from cache.
