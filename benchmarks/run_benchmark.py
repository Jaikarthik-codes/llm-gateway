"""Benchmark: 100 mixed prompts, without cache and with cache, against a running gateway.

    uv run python benchmarks/run_benchmark.py --label "real: Groq + Gemini free tier"

Auth, either:
- ADMIN_TOKEN: creates two fresh API keys, so each phase starts with an empty cache; or
- GATEWAY_API_KEY: one existing key for both phases. The system prompt then carries a
  run tag, so this run's cache entries never match an earlier run's (exact and semantic
  cache keys both include the system prompt).

The mix: 40 new questions, 30 exact repeats, 30 paraphrases, in a seeded order where a
repeat or paraphrase always comes after its original. Phase "without cache" sends
`Cache-Control: no-store` (every request goes to a provider); phase "with cache" uses the
exact + semantic caches. Optional warm-up requests (not counted) wake a sleeping host,
and optional pacing keeps provider traffic under a free tier's per-minute limits.
Results are written to benchmarks/results/<name>.json and .md.
"""

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

HERE = Path(__file__).resolve().parent
Kind = Literal["new", "repeat", "paraphrase"]


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    paraphrase: str


@dataclass(frozen=True)
class Item:
    kind: Kind
    question_id: str
    text: str


@dataclass(frozen=True)
class RequestResult:
    kind: str
    latency_ms: float
    status_code: int
    cache: str  # "exact", "semantic", "miss", "bypass" or "" on errors
    provider: str = ""  # who answered a provider call ("" for cache hits and errors)
    fallback: bool = False
    tokens: int = 0  # provider tokens used (0 for cache hits)
    cost_usd: float = 0.0  # x-gateway-cost-usd, at list prices


PROVIDER_CACHE_STATES = frozenset({"miss", "bypass"})


@dataclass
class Pacer:
    """Keeps traffic under a requests-per-minute and tokens-per-minute budget.

    Free tiers have small per-minute limits (Groq's openai/gpt-oss-20b: 30 RPM, 8K TPM).
    Without pacing the gateway would correctly answer a 429 by falling back to the other
    provider, and the run would measure the fallback instead of the primary provider.
    The next call's tokens are estimated as the average of the provider calls so far.
    """

    requests_per_minute: int | None = None
    tokens_per_minute: int | None = None
    default_estimate: int = 400
    window_s: float = 60.0
    events: deque[tuple[float, int]] = field(default_factory=deque)
    provider_tokens: list[int] = field(default_factory=list)

    def record(self, at: float, tokens: int) -> None:
        self.events.append((at, tokens))
        if tokens > 0:
            self.provider_tokens.append(tokens)

    def estimate(self) -> int:
        if not self.provider_tokens:
            return self.default_estimate
        return round(statistics.fmean(self.provider_tokens))

    def wait_seconds(self, now: float) -> float:
        while self.events and self.events[0][0] <= now - self.window_s:
            self.events.popleft()
        recent = list(self.events)
        wait = 0.0
        if self.requests_per_minute and len(recent) >= self.requests_per_minute:
            leaving = recent[len(recent) - self.requests_per_minute][0]
            wait = max(wait, leaving + self.window_s - now)
        if self.tokens_per_minute:
            allowed = self.tokens_per_minute - self.estimate()
            used = sum(tokens for _, tokens in recent)
            for at, tokens in recent:
                if used <= allowed:
                    break
                used -= tokens
                wait = max(wait, at + self.window_s - now)
        return max(wait, 0.0)

    async def wait(self, clock: Callable[[], float] = time.monotonic) -> float:
        waited = 0.0
        while (delay := self.wait_seconds(clock())) > 0:
            await asyncio.sleep(delay)
            waited += delay
        return waited


def build_messages(text: str, *, system: str | None, run_tag: str | None) -> list[dict[str, str]]:
    """The user prompt, after an optional system prompt that carries the run tag."""
    parts = [system] if system else []
    if run_tag:
        parts.append(f"[benchmark run {run_tag}]")
    messages = [{"role": "system", "content": " ".join(parts)}] if parts else []
    return [*messages, {"role": "user", "content": text}]


def gateway_root(url: str) -> str:
    """Accept the gateway root or its OpenAI base URL (".../v1"); return the root."""
    root = url.rstrip("/")
    return root.removesuffix("/v1")


def load_questions(path: Path) -> list[Question]:
    return [Question(**q) for q in json.loads(path.read_text(encoding="utf-8"))]


def build_sequence(
    questions: list[Question], *, new: int = 40, repeats: int = 30, paraphrases: int = 30,
    seed: int = 42,
) -> list[Item]:  # fmt: skip
    """Originals in order; each repeat/paraphrase lands at a random point after its original."""
    rng = random.Random(seed)  # noqa: S311 (benchmark order, not security)
    originals = questions[:new]
    keyed: list[tuple[float, Item]] = [
        (float(i), Item("new", q.id, q.text)) for i, q in enumerate(originals)
    ]
    for kind, count in (("repeat", repeats), ("paraphrase", paraphrases)):
        for index in rng.sample(range(len(originals)), count):
            q = originals[index]
            text = q.text if kind == "repeat" else q.paraphrase
            keyed.append((rng.uniform(index + 0.5, len(originals)), Item(kind, q.id, text)))  # type: ignore[arg-type]
    return [item for _, item in sorted(keyed, key=lambda pair: pair[0])]


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct
    low, high = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def summarize(results: list[RequestResult]) -> dict[str, Any]:
    ok = [r for r in results if r.status_code < 400]
    hits = [r for r in ok if r.cache in ("exact", "semantic")]
    misses = [r for r in ok if r.cache not in ("exact", "semantic")]
    latencies = [r.latency_ms for r in ok]
    by_kind = {}
    for kind in ("new", "repeat", "paraphrase"):
        rows = [r for r in ok if r.kind == kind]
        by_kind[kind] = {
            "requests": len(rows),
            "hits": sum(r.cache in ("exact", "semantic") for r in rows),
            "avg_latency_ms": _mean([r.latency_ms for r in rows]),
        }
    providers = {"groq": 0, "gemini": 0}
    for r in misses:
        name = r.provider or "unknown"
        providers[name] = providers.get(name, 0) + 1
    return {
        "requests": len(results),
        "errors": len(results) - len(ok),
        "provider_calls": len(misses),
        "providers": providers,
        "fallbacks": sum(r.fallback for r in ok),
        "provider_tokens": sum(r.tokens for r in misses),
        "cost_usd": sum(r.cost_usd for r in ok),
        "cache_hits": {
            "exact": sum(r.cache == "exact" for r in ok),
            "semantic": sum(r.cache == "semantic" for r in ok),
        },
        "hit_rate": len(hits) / len(ok) if ok else 0.0,
        "latency_ms": {
            "avg": _mean(latencies),
            "p50": _percentile(latencies, 0.5),
            "p95": _percentile(latencies, 0.95),
            "avg_cache_hit": _mean([r.latency_ms for r in hits]),
            "avg_exact_hit": _mean([r.latency_ms for r in hits if r.cache == "exact"]),
            "avg_semantic_hit": _mean([r.latency_ms for r in hits if r.cache == "semantic"]),
            "avg_provider": _mean([r.latency_ms for r in misses]),
        },
        "by_kind": by_kind,
    }


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f} ms"


def _split(summary: dict[str, Any]) -> str:
    providers = summary.get("providers", {})
    return f"{providers.get('groq', 0)} / {providers.get('gemini', 0)}"


def render_markdown(report: dict[str, Any]) -> str:
    before, after = report["before"], report["after"]
    rows = [
        ("Requests", before["requests"], after["requests"]),
        ("Errors", before["errors"], after["errors"]),
        ("Provider calls", before["provider_calls"], after["provider_calls"]),
        ("Answered by (groq / gemini)", _split(before), _split(after)),
        ("Cache hit rate", f"{before['hit_rate']:.0%}", f"{after['hit_rate']:.0%}"),
        ("Exact / semantic hits",
         f"{before['cache_hits']['exact']} / {before['cache_hits']['semantic']}",
         f"{after['cache_hits']['exact']} / {after['cache_hits']['semantic']}"),
        ("Avg latency", _ms(before["latency_ms"]["avg"]), _ms(after["latency_ms"]["avg"])),
        ("p50 latency", _ms(before["latency_ms"]["p50"]), _ms(after["latency_ms"]["p50"])),
        ("p95 latency", _ms(before["latency_ms"]["p95"]), _ms(after["latency_ms"]["p95"])),
        ("Avg latency, provider call",
         _ms(before["latency_ms"]["avg_provider"]), _ms(after["latency_ms"]["avg_provider"])),
        ("Avg latency, cache hit", "-", _ms(after["latency_ms"]["avg_cache_hit"])),
    ]  # fmt: skip
    if "avg_exact_hit" in after["latency_ms"]:
        rows += [
            ("Avg latency, exact hit", "-", _ms(after["latency_ms"]["avg_exact_hit"])),
            ("Avg latency, semantic hit", "-", _ms(after["latency_ms"]["avg_semantic_hit"])),
        ]
    if "provider_tokens" in before:
        rows.append(
            ("Provider tokens", f"{before['provider_tokens']:,}", f"{after['provider_tokens']:,}")
        )
    if "cost_usd" in before:
        rows.append(
            ("Cost at list prices", f"${before['cost_usd']:.4f}", f"${after['cost_usd']:.4f}")
        )
    elif "usage" in report:  # older reports priced each phase via GET /v1/usage
        rows.append(
            ("Cost at list prices",
             f"${report['usage']['before']['cost_usd']:.4f}",
             f"${report['usage']['after']['cost_usd']:.4f}")
        )  # fmt: skip
    lines = [
        f"**{report['label']}** · model `{report['model']}` · {report.get('date', '')}",
        "",
        "| Metric | Without cache | With cache |",
        "|---|---:|---:|",
        *[f"| {name} | {b} | {a} |" for name, b, a in rows],
    ]
    paraphrase = after["by_kind"]["paraphrase"]
    lines += [
        "",
        f"With cache: {after['by_kind']['repeat']['hits']}/{after['by_kind']['repeat']['requests']}"
        f" exact repeats and {paraphrase['hits']}/{paraphrase['requests']} paraphrases were"
        " served from cache.",
    ]
    notes = []
    if warmup := report.get("warmup"):
        first, *rest = warmup["latency_ms"] or [None]
        rest_avg = f", then avg {_ms(_mean(rest))}" if rest else ""
        notes.append(
            f"Not counted: {warmup['requests']} warm-up requests before the run "
            f"(first {_ms(first)}{rest_avg})."
        )
    if report.get("health_ms") is not None:
        notes.append(
            f"Baseline: `GET /health` (network round trip + Postgres + Redis) took "
            f"{_ms(report['health_ms'])} (median of 5), so that much of every number above "
            "is network and the database, not the gateway or a provider."
        )
    if report.get("system"):
        notes.append(f"System prompt on every request: `{report['system']}` (+ run tag).")
    if pacing := report.get("pacing"):
        notes.append(
            f"Paced to at most {pacing['requests_per_minute']} requests/min and "
            f"{pacing['tokens_per_minute']:,} provider tokens/min (free-tier limits)."
        )
    if notes:
        lines += ["", *[f"- {note}" for note in notes]]
    return "\n".join(lines) + "\n"


async def _create_key(client: httpx.AsyncClient, admin_token: str, name: str) -> str:
    response = await client.post(
        "/admin/keys",
        json={"name": name, "requests_per_minute": 10_000, "tokens_per_day": 100_000_000},
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    response.raise_for_status()
    return response.json()["key"]


def _provider_tokens(response: httpx.Response, cache: str) -> int:
    if cache not in PROVIDER_CACHE_STATES:
        return 0
    try:
        return int(response.json()["usage"]["total_tokens"])
    except (ValueError, KeyError, TypeError):
        return 0


async def send(
    client: httpx.AsyncClient, key: str, messages: list[dict[str, str]], model: str,
    *, kind: str, use_cache: bool, pacer: Pacer,
) -> RequestResult:  # fmt: skip
    """One timed chat request. Pacing waits happen before the clock starts."""
    headers = {"Authorization": f"Bearer {key}"}
    if not use_cache:
        headers["Cache-Control"] = "no-store"
    await pacer.wait()
    started = time.perf_counter()
    response = await client.post(
        "/v1/chat/completions", json={"model": model, "messages": messages}, headers=headers
    )
    latency = (time.perf_counter() - started) * 1000
    cache = response.headers.get("x-cache", "")
    tokens = _provider_tokens(response, cache)
    pacer.record(time.monotonic(), tokens)
    return RequestResult(
        kind=kind,
        latency_ms=latency,
        status_code=response.status_code,
        cache=cache,
        provider=response.headers.get("x-gateway-provider", "")
        if cache in PROVIDER_CACHE_STATES
        else "",
        fallback=response.headers.get("x-gateway-fallback") == "true",
        tokens=tokens,
        cost_usd=float(response.headers.get("x-gateway-cost-usd") or 0),
    )


def _progress(phase: str, index: int, total: int, result: RequestResult) -> None:
    print(
        f"{phase:>8} {index:>3}/{total} {result.kind:<10} {result.status_code} "
        f"{result.cache or '-':<8} {result.provider or '-':<6} {result.latency_ms:>7.0f} ms "
        f"{result.tokens:>5} tok",
        file=sys.stderr,
        flush=True,
    )


async def run_phase(
    client: httpx.AsyncClient, key: str, items: list[Item], model: str, *, use_cache: bool,
    pacer: Pacer | None = None, system: str | None = None, run_tag: str | None = None,
) -> list[RequestResult]:  # fmt: skip
    pacer = pacer or Pacer()
    phase = "cache" if use_cache else "no-cache"
    results = []
    for index, item in enumerate(items, start=1):
        messages = build_messages(item.text, system=system, run_tag=run_tag)
        result = await send(
            client, key, messages, model, kind=item.kind, use_cache=use_cache, pacer=pacer
        )
        _progress(phase, index, len(items), result)
        results.append(result)
    return results


async def warm_up(
    client: httpx.AsyncClient, key: str, count: int, model: str, *, pacer: Pacer,
    system: str | None, run_tag: str,
) -> list[RequestResult]:  # fmt: skip
    """Wake the host, database, Redis and providers; caches on, own run tag, not counted."""
    results = []
    for index in range(1, count + 1):
        messages = build_messages(
            f"Warm-up {index}: reply with the single word OK.",
            system=system,
            run_tag=f"{run_tag}-warmup",
        )
        result = await send(
            client, key, messages, model, kind="warmup", use_cache=True, pacer=pacer
        )
        _progress("warm-up", index, count, result)
        results.append(result)
    return results


async def health_baseline(client: httpx.AsyncClient, samples: int = 5) -> float | None:
    """Median time of GET /health: client network round trip + Postgres + Redis."""
    timings = []
    for _ in range(samples):
        started = time.perf_counter()
        response = await client.get("/health")
        if response.status_code == 200:
            timings.append((time.perf_counter() - started) * 1000)
    return statistics.median(timings) if timings else None


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--url",
        default=os.environ.get("GATEWAY_URL")
        or os.environ.get("GATEWAY_BASE")
        or "http://localhost:8000",
        help="gateway root or its /v1 base URL (env GATEWAY_URL)",
    )
    parser.add_argument("--admin-token", default=os.environ.get("ADMIN_TOKEN"))
    parser.add_argument(
        "--api-key",
        default=os.environ.get("GATEWAY_API_KEY"),
        help="use this existing key for both phases instead of creating keys (env GATEWAY_API_KEY)",
    )
    parser.add_argument("--model", default="fast")
    parser.add_argument("--label", required=True, help="e.g. 'real: Groq free tier'")
    parser.add_argument("--name", default="latest", help="output file name (no extension)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--system", help="system prompt for every request, e.g. 'Be brief.'")
    parser.add_argument("--warmup", type=int, default=0, help="warm-up requests, not counted")
    parser.add_argument("--rpm", type=int, help="max requests per minute (pacing)")
    parser.add_argument("--tpm", type=int, help="max provider tokens per minute (pacing)")
    args = parser.parse_args()
    if not (args.api_key or args.admin_token):
        parser.error("set GATEWAY_API_KEY or ADMIN_TOKEN (or pass --api-key / --admin-token)")

    items = build_sequence(load_questions(HERE / "questions.json"), seed=args.seed)
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    # With one shared key the run tag gives this run an empty cache; fresh keys don't need it.
    run_tag = stamp if args.api_key else None
    pacer = Pacer(requests_per_minute=args.rpm, tokens_per_minute=args.tpm)
    async with httpx.AsyncClient(base_url=gateway_root(args.url), timeout=120) as client:
        if args.api_key:
            before_key = after_key = args.api_key
        else:
            before_key = await _create_key(client, args.admin_token, f"bench-{stamp}-nocache")
            after_key = await _create_key(client, args.admin_token, f"bench-{stamp}-cache")
        warmup = await warm_up(
            client, before_key, args.warmup, args.model, pacer=pacer, system=args.system,
            run_tag=run_tag or stamp,
        )  # fmt: skip
        health_ms = await health_baseline(client)
        phase_options = {"pacer": pacer, "system": args.system, "run_tag": run_tag}
        before = await run_phase(
            client, before_key, items, args.model, use_cache=False, **phase_options
        )
        after = await run_phase(
            client, after_key, items, args.model, use_cache=True, **phase_options
        )

    report: dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "seed": args.seed,
        "keys": "one existing key, run-tagged system prompt" if args.api_key else "two fresh keys",
        "system": args.system,
        "pacing": {"requests_per_minute": args.rpm, "tokens_per_minute": args.tpm}
        if args.rpm or args.tpm
        else None,
        "warmup": {
            "requests": len(warmup),
            "latency_ms": [round(r.latency_ms) for r in warmup],
            "status_codes": [r.status_code for r in warmup],
        }
        if warmup
        else None,
        "health_ms": health_ms,
        "before": summarize(before),
        "after": summarize(after),
        "requests": {"before": [asdict(r) for r in before], "after": [asdict(r) for r in after]},
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(report, indent=2) + "\n")
    markdown = render_markdown(report)
    (out / f"{args.name}.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    asyncio.run(main())
