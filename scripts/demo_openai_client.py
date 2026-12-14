"""Demo: the official OpenAI Python SDK talking to the gateway.

The only change from calling OpenAI directly is `base_url` (and the gateway's API key).

    export GATEWAY_API_KEY=gw_...        # create one: POST /admin/keys
    export GATEWAY_URL=http://localhost:8000/v1
    uv run python scripts/demo_openai_client.py
"""

import asyncio
import os
import sys
from collections.abc import Callable

from openai import AsyncOpenAI, BadRequestError

Printer = Callable[[str], None]


def _gateway_headers(headers: object) -> str:
    names = ["x-gateway-provider", "x-cache", "x-gateway-cost-usd", "x-pii-masked"]
    parts = [f"{n}={headers.get(n)}" for n in names if headers.get(n) is not None]  # type: ignore[attr-defined]
    return ", ".join(parts)


async def run_demo(client: AsyncOpenAI, model: str = "fast", out: Printer = print) -> None:
    question = [{"role": "user", "content": "In one sentence, what is an API gateway?"}]

    out("1) A normal chat completion")
    raw = await client.chat.completions.with_raw_response.create(model=model, messages=question)
    completion = raw.parse()
    out(f"   answer : {completion.choices[0].message.content}")
    out(f"   gateway: {_gateway_headers(raw.headers)}")

    out("2) The same question again (served from the cache)")
    raw = await client.chat.completions.with_raw_response.create(model=model, messages=question)
    out(f"   gateway: {_gateway_headers(raw.headers)}")

    out("3) Streaming")
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Count from 1 to 5."}],
        stream=True,
    )
    pieces = [
        chunk.choices[0].delta.content
        async for chunk in stream
        if chunk.choices and chunk.choices[0].delta.content
    ]
    out(f"   streamed {len(pieces)} text chunks: {''.join(pieces)}")

    out("4) PII masking: the provider never sees the email address")
    raw = await client.chat.completions.with_raw_response.create(
        model=model,
        messages=[{"role": "user", "content": "Write a one-line greeting to ravi@example.com"}],
    )
    out(f"   answer : {raw.parse().choices[0].message.content}")
    out(f"   gateway: {_gateway_headers(raw.headers)}")

    out("5) Errors come back as normal OpenAI SDK exceptions")
    try:
        await client.chat.completions.create(model="no-such-model", messages=question)
    except BadRequestError as exc:
        out(f"   {type(exc).__name__}: code={exc.code}")


async def main() -> None:
    api_key = os.environ.get("GATEWAY_API_KEY")
    if not api_key:
        sys.exit("Set GATEWAY_API_KEY first (create a key with POST /admin/keys).")
    base_url = os.environ.get("GATEWAY_URL", "http://localhost:8000/v1")
    async with AsyncOpenAI(base_url=base_url, api_key=api_key) as client:
        await run_demo(client, model=os.environ.get("GATEWAY_MODEL", "fast"))


if __name__ == "__main__":
    asyncio.run(main())
