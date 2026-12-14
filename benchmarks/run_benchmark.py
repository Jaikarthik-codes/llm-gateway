"""Benchmark: 100 mixed prompts, without cache and with cache, against a running gateway.

    uv run python benchmarks/run_benchmark.py --label "real: Groq + Gemini free tier"

Needs ADMIN_TOKEN (to create two fresh API keys, so each phase starts with an empty
cache). The mix: 40 new questions, 30 exact repeats, 30 paraphrases, in a seeded order
where a repeat or paraphrase always comes after its original.

Phase "without cache" sends `Cache-Control: no-store` (every request goes to a provider);
phase "with cache" uses the exact + semantic caches. Results are written to
benchmarks/results/<name>.json and .md.
"""

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from dataclasses import asdict, dataclass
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
    return {
        "requests": len(results),
        "errors": len(results) - len(ok),
        "provider_calls": len(misses),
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
            "avg_provider": _mean([r.latency_ms for r in misses]),
        },
        "by_kind": by_kind,
    }


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f} ms"


def render_markdown(report: dict[str, Any]) -> str:
    before, after = report["before"], report["after"]
    rows = [
        ("Requests", before["requests"], after["requests"]),
        ("Errors", before["errors"], after["errors"]),
        ("Provider calls", before["provider_calls"], after["provider_calls"]),
        ("Cache hit rate", f"{before['hit_rate']:.0%}", f"{after['hit_rate']:.0%}"),
        ("Exact / semantic hits",
         f"{before['cache_hits']['exact']} / {before['cache_hits']['semantic']}",
         f"{after['cache_hits']['exact']} / {after['cache_hits']['semantic']}"),
        ("Avg latency", _ms(before["latency_ms"]["avg"]), _ms(after["latency_ms"]["avg"])),
        ("p50 latency", _ms(before["latency_ms"]["p50"]), _ms(after["latency_ms"]["p50"])),
        ("p95 latency", _ms(before["latency_ms"]["p95"]), _ms(after["latency_ms"]["p95"])),
        ("Avg latency, cache hit", "-", _ms(after["latency_ms"]["avg_cache_hit"])),
    ]  # fmt: skip
    if "usage" in report:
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
    return "\n".join(lines) + "\n"


async def _create_key(client: httpx.AsyncClient, admin_token: str, name: str) -> str:
    response = await client.post(
        "/admin/keys",
        json={"name": name, "requests_per_minute": 10_000, "tokens_per_day": 100_000_000},
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    response.raise_for_status()
    return response.json()["key"]


async def run_phase(
    client: httpx.AsyncClient, key: str, items: list[Item], model: str, *, use_cache: bool
) -> list[RequestResult]:
    headers = {"Authorization": f"Bearer {key}"}
    if not use_cache:
        headers["Cache-Control"] = "no-store"
    results = []
    for item in items:
        body = {"model": model, "messages": [{"role": "user", "content": item.text}]}
        started = time.perf_counter()
        response = await client.post("/v1/chat/completions", json=body, headers=headers)
        latency = (time.perf_counter() - started) * 1000
        results.append(
            RequestResult(
                item.kind, latency, response.status_code, response.headers.get("x-cache", "")
            )
        )
    return results


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("GATEWAY_BASE", "http://localhost:8000"))
    parser.add_argument("--admin-token", default=os.environ.get("ADMIN_TOKEN"))
    parser.add_argument("--model", default="fast")
    parser.add_argument("--label", required=True, help="e.g. 'real: Groq free tier'")
    parser.add_argument("--name", default="latest", help="output file name (no extension)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.admin_token:
        parser.error("set ADMIN_TOKEN or pass --admin-token")

    items = build_sequence(load_questions(HERE / "questions.json"), seed=args.seed)
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    async with httpx.AsyncClient(base_url=args.url, timeout=120) as client:
        before_key = await _create_key(client, args.admin_token, f"bench-{stamp}-nocache")
        after_key = await _create_key(client, args.admin_token, f"bench-{stamp}-cache")
        before = await run_phase(client, before_key, items, args.model, use_cache=False)
        after = await run_phase(client, after_key, items, args.model, use_cache=True)
        usage = {}
        for phase, key in (("before", before_key), ("after", after_key)):
            response = await client.get(
                "/v1/usage", params={"days": 1}, headers={"Authorization": f"Bearer {key}"}
            )
            usage[phase] = response.json()["totals"]

    report = {
        "label": args.label,
        "model": args.model,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "seed": args.seed,
        "before": summarize(before),
        "after": summarize(after),
        "usage": usage,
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
