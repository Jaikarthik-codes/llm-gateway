"""JSON logs with a request_id on every line (CLAUDE.md rule)."""

import io
import json
import logging
from collections.abc import Iterator

import httpx
import pytest

from app.logging_config import JsonFormatter, request_id_var


@pytest.fixture
def log_stream() -> Iterator[io.StringIO]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("app")
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)


def _lines(stream: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line]


def test_formatter_outputs_json_with_request_id() -> None:
    token = request_id_var.set("abc123")
    try:
        record = logging.LogRecord("app.x", logging.INFO, __file__, 1, "hello %s", ("bob",), None)
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert line["message"] == "hello bob"
    assert line["level"] == "INFO"
    assert line["logger"] == "app.x"
    assert line["request_id"] == "abc123"
    assert "ts" in line


def test_formatter_includes_extra_fields() -> None:
    record = logging.LogRecord("app", logging.INFO, __file__, 1, "done", (), None)
    record.status_code = 200
    line = json.loads(JsonFormatter().format(record))
    assert line["status_code"] == 200
    assert line["request_id"] is None


async def test_response_gets_generated_request_id(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert len(response.headers["x-request-id"]) == 32


async def test_valid_incoming_request_id_is_echoed(client: httpx.AsyncClient) -> None:
    response = await client.get("/health", headers={"x-request-id": "my-trace-01"})
    assert response.headers["x-request-id"] == "my-trace-01"


async def test_unsafe_incoming_request_id_is_replaced(client: httpx.AsyncClient) -> None:
    response = await client.get("/health", headers={"x-request-id": "bad id\nwith newline"})
    assert response.headers["x-request-id"] != "bad id\nwith newline"
    assert len(response.headers["x-request-id"]) == 32


async def test_access_log_line_carries_request_id(
    client: httpx.AsyncClient, log_stream: io.StringIO
) -> None:
    await client.get("/health", headers={"x-request-id": "trace-42"})
    access = [line for line in _lines(log_stream) if line["message"] == "request completed"]
    assert access, "expected one access log line"
    assert access[-1]["request_id"] == "trace-42"
    assert access[-1]["path"] == "/health"
    assert access[-1]["status_code"] == 200
    assert "duration_ms" in access[-1]


def test_configure_logging_is_idempotent() -> None:
    from app.logging_config import configure_logging

    configure_logging("INFO")
    configure_logging("INFO")
    json_handlers = [
        h for h in logging.getLogger().handlers if isinstance(h.formatter, JsonFormatter)
    ]
    assert len(json_handlers) == 1
