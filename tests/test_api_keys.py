"""Step 1.5: admin endpoints for API keys, hashed storage, Bearer auth dependency."""

import hashlib
import uuid
from typing import Annotated

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import Depends, FastAPI
from sqlalchemy import select

from app.api.deps import require_api_key
from app.db.models import ApiKey
from tests.conftest import ADMIN_HEADERS, create_api_key


def _error_code(response: httpx.Response) -> str:
    return response.json()["error"]["code"]


# --- admin auth ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong-token"}, {"Authorization": "Basic abc"}],
    ids=["missing", "wrong", "not-bearer"],
)
async def test_admin_endpoints_require_admin_token(
    client: httpx.AsyncClient, headers: dict[str, str]
) -> None:
    response = await client.post("/admin/keys", json={"name": "x"}, headers=headers)
    assert response.status_code == 401
    assert _error_code(response) == "invalid_admin_token"
    assert response.headers["www-authenticate"] == "Bearer"


# --- create --------------------------------------------------------------------------------------


async def test_create_returns_full_key_once_and_stores_only_hash(
    client: httpx.AsyncClient, app: FastAPI
) -> None:
    body = await create_api_key(client, "billing-service")
    key = body["key"]
    assert key.startswith("gw_")
    assert len(key) > 40
    assert body["name"] == "billing-service"
    assert key.startswith(body["key_prefix"])
    assert body["revoked_at"] is None

    async with app.state.session_factory() as session:
        row = await session.scalar(select(ApiKey).where(ApiKey.id == uuid.UUID(body["id"])))
    assert row is not None
    assert row.key_hash == hashlib.sha256(key.encode()).hexdigest()
    assert key not in (row.key_hash, row.key_prefix)


async def test_each_key_is_unique(client: httpx.AsyncClient) -> None:
    first = await create_api_key(client)
    second = await create_api_key(client)
    assert first["key"] != second["key"]


@pytest.mark.parametrize("payload", [{}, {"name": ""}, {"name": "   "}, {"name": "x" * 101}])
async def test_create_validates_name(client: httpx.AsyncClient, payload: dict) -> None:
    response = await client.post("/admin/keys", json=payload, headers=ADMIN_HEADERS)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


# --- list ----------------------------------------------------------------------------------------


async def test_list_shows_keys_without_secrets(client: httpx.AsyncClient) -> None:
    created = await create_api_key(client, "one")
    await create_api_key(client, "two")

    response = await client.get("/admin/keys", headers=ADMIN_HEADERS)
    assert response.status_code == 200
    keys = response.json()["data"]
    assert [k["name"] for k in keys] == ["two", "one"]  # newest first
    for item in keys:
        assert "key" not in item
        assert "key_hash" not in item
    assert created["key"] not in response.text


# --- revoke --------------------------------------------------------------------------------------


async def test_revoke_sets_revoked_at(client: httpx.AsyncClient) -> None:
    created = await create_api_key(client)
    response = await client.delete(f"/admin/keys/{created['id']}", headers=ADMIN_HEADERS)
    assert response.status_code == 200
    assert response.json()["revoked_at"] is not None


async def test_revoke_twice_keeps_first_timestamp(client: httpx.AsyncClient) -> None:
    created = await create_api_key(client)
    first = await client.delete(f"/admin/keys/{created['id']}", headers=ADMIN_HEADERS)
    second = await client.delete(f"/admin/keys/{created['id']}", headers=ADMIN_HEADERS)
    assert second.status_code == 200
    assert second.json()["revoked_at"] == first.json()["revoked_at"]


async def test_revoke_unknown_key_is_404(client: httpx.AsyncClient) -> None:
    response = await client.delete(f"/admin/keys/{uuid.uuid4()}", headers=ADMIN_HEADERS)
    assert response.status_code == 404
    assert _error_code(response) == "key_not_found"


async def test_revoke_with_malformed_id_is_400(client: httpx.AsyncClient) -> None:
    response = await client.delete("/admin/keys/not-a-uuid", headers=ADMIN_HEADERS)
    assert response.status_code == 400


# --- client auth dependency ----------------------------------------------------------------------


@pytest.fixture
async def protected_client(app: FastAPI, clean_db: None):  # type: ignore[no-untyped-def]
    """The app plus a tiny route guarded by require_api_key."""

    @app.get("/protected")
    async def protected(key: Annotated[ApiKey, Depends(require_api_key)]) -> dict[str, str]:
        return {"key_id": str(key.id)}

    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


async def test_valid_key_is_accepted(protected_client: httpx.AsyncClient) -> None:
    created = await create_api_key(protected_client)
    response = await protected_client.get(
        "/protected", headers={"Authorization": f"Bearer {created['key']}"}
    )
    assert response.status_code == 200
    assert response.json() == {"key_id": created["id"]}


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "gw_nobearer"},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer gw_unknownkey"},
    ],
    ids=["missing", "no-scheme", "empty", "unknown"],
)
async def test_bad_keys_are_rejected(
    protected_client: httpx.AsyncClient, headers: dict[str, str]
) -> None:
    response = await protected_client.get("/protected", headers=headers)
    assert response.status_code == 401
    assert _error_code(response) == "invalid_api_key"


async def test_revoked_key_is_rejected(protected_client: httpx.AsyncClient) -> None:
    created = await create_api_key(protected_client)
    await protected_client.delete(f"/admin/keys/{created['id']}", headers=ADMIN_HEADERS)
    response = await protected_client.get(
        "/protected", headers={"Authorization": f"Bearer {created['key']}"}
    )
    assert response.status_code == 401
    assert _error_code(response) == "invalid_api_key"


async def test_admin_token_is_not_a_client_key(protected_client: httpx.AsyncClient) -> None:
    response = await protected_client.get("/protected", headers=ADMIN_HEADERS)
    assert response.status_code == 401
