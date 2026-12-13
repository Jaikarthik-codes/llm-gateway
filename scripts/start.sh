#!/bin/sh
# Container entrypoint: apply database migrations, then start the API.
# Hosts such as Render pass the port to listen on in $PORT (default 8000 here).
set -eu
alembic upgrade head
exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port "${PORT:-8000}"
