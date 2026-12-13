"""Step 3.3: the static dashboard page is served by the app."""

import os

import httpx


async def test_dashboard_page_is_served(client: httpx.AsyncClient) -> None:
    response = await client.get("/dashboard/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert "LLM Gateway" in page
    assert "/admin/stats" in page  # the data source
    assert "setInterval" in page  # auto-refresh


async def test_dashboard_contains_no_secrets(client: httpx.AsyncClient) -> None:
    page = (await client.get("/dashboard/")).text
    assert os.environ["ADMIN_TOKEN"] not in page
    assert "localStorage" not in page  # the token lives in sessionStorage only


async def test_root_redirects_to_dashboard(client: httpx.AsyncClient) -> None:
    response = await client.get("/")
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/dashboard/"
