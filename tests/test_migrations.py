"""Step 1.4: the first migration creates the tables, and models match migrations."""

from collections.abc import AsyncIterator

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.db.models import EMBEDDING_DIM, Base
from tests.conftest import run_alembic

TABLES = {"api_keys", "requests", "cache_entries"}


@pytest.fixture
async def engine(migrated_db: str) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(migrated_db)
    yield engine
    await engine.dispose()


async def _table_names(engine: AsyncEngine) -> set[str]:
    async with engine.connect() as conn:
        return set(await conn.run_sync(lambda c: inspect(c).get_table_names()))


async def test_upgrade_creates_tables(engine: AsyncEngine) -> None:
    assert await _table_names(engine) >= TABLES


async def test_embedding_column_is_a_vector(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        column_type = await conn.scalar(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'cache_entries'::regclass AND attname = 'embedding'"
            )
        )
    assert column_type == f"vector({EMBEDDING_DIM})"


async def test_models_match_migrations(engine: AsyncEngine) -> None:
    """Autogenerate finds nothing to change: nobody edited a model without a migration."""

    def diff(sync_conn):  # type: ignore[no-untyped-def]
        return compare_metadata(MigrationContext.configure(sync_conn), Base.metadata)

    async with engine.connect() as conn:
        changes = await conn.run_sync(diff)
    assert changes == []


async def test_downgrade_to_base_and_back(engine: AsyncEngine) -> None:
    run_alembic("downgrade", "base")
    assert not (TABLES & await _table_names(engine))
    run_alembic("upgrade", "head")
    assert await _table_names(engine) >= TABLES
