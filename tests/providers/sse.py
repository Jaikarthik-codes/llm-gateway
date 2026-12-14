"""Build fake server-sent-event bodies for respx."""

import json

import httpx


def sse_response(*events: dict | str) -> httpx.Response:
    lines = []
    for event in events:
        data = event if isinstance(event, str) else json.dumps(event)
        lines.append(f"data: {data}\n\n")
    return httpx.Response(
        200, content="".join(lines).encode(), headers={"content-type": "text/event-stream"}
    )
