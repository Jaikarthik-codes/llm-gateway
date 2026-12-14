# Deploy for free: Render + Neon + Upstash

The gateway needs three things: a container host, Postgres with **pgvector**, and Redis.
This guide uses free plans that need no credit card and do not expire
(free-tier facts checked on 2026-12-13; they change, so re-check the linked pages).

**These exact steps were used for the live deployment** (verified 2026-12-14):
<https://llm-gateway-1-d3dt.onrender.com> (`/health`, `/docs`, `/dashboard/`).

| Part | Service | Region used | Free plan notes |
|---|---|---|---|
| API (Docker) | [Render](https://render.com/docs/free) web service | see step 4 | 750 instance hours/month; **sleeps after 15 min idle**, ~1 min to wake |
| Postgres + pgvector | [Neon](https://neon.com/pricing) | AWS Singapore (`ap-southeast-1`) | 1 GB per project, scales to zero when idle, no expiry |
| Redis | [Upstash](https://upstash.com/docs/redis/overall/billing) | AWS Mumbai (`ap-south-1`) | 250 MB, 500K commands/month, TLS only |

Render's own free Postgres is not used because it expires after 30 days.

## 1. Postgres on Neon

1. Sign in at <https://console.neon.tech> and create a project. Region: **AWS Asia Pacific
   (Singapore)**. Neon has no India region, and Singapore is also a Render region, so the
   API and the database can sit next to each other.
2. Open **Connect**, turn **Connection pooling off** (use the direct host, the one
   *without* `-pooler`). The gateway uses asyncpg prepared statements, which break
   behind a transaction pooler.
3. Copy the connection string. It looks like:

   ```text
   postgresql://neondb_owner:PASSWORD@ep-cool-name-123456.ap-southeast-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require
   ```

4. Turn it into the form the gateway needs: add `+asyncpg` to the scheme and replace
   the query string with `?ssl=require` (asyncpg does not understand `sslmode` or
   `channel_binding`):

   ```text
   postgresql+asyncpg://neondb_owner:PASSWORD@ep-cool-name-123456.ap-southeast-1.aws.neon.tech/neondb?ssl=require
   ```

   This is your `DATABASE_URL`. You do not need to enable pgvector by hand: the first
   migration runs `CREATE EXTENSION IF NOT EXISTS vector`.

   The two changes matter. Without `+asyncpg`, startup stops with
   `DATABASE_URL: must start with postgresql+asyncpg://`. With `sslmode=…` left in, the
   first query fails with `TypeError: connect() got an unexpected keyword argument 'sslmode'`:
   SQLAlchemy passes URL options straight to asyncpg, which calls this option `ssl`.

## 2. Redis on Upstash

1. Sign in at <https://console.upstash.com> and create a **Redis** database:
   AWS, primary region **Mumbai (`ap-south-1`)**, free plan.
2. On the database page, open **Connect → TCP** and copy the `rediss://` URL:

   ```text
   rediss://default:YOUR_TOKEN@YOUR_ENDPOINT.upstash.io:6379
   ```

   This is your `REDIS_URL`. Note the double `s` in `rediss://`: Upstash only accepts TLS,
   and a plain `redis://` URL fails to connect.

## 3. Provider keys

- Groq: <https://console.groq.com/keys> → **Create API Key** → `GROQ_API_KEY`
- Gemini: <https://aistudio.google.com/apikey> → **Create API key** → `GEMINI_API_KEY`

At least one is required; with only one, models of the other provider are simply not
offered (and the semantic cache needs the Gemini key for embeddings).

## 4. The API on Render

1. Push this repository to GitHub (it already is, if you are reading it there).
2. Sign in at <https://dashboard.render.com> → **New** → **Web Service** → connect the
   GitHub repository.
3. Settings:
   - **Language**: Docker (Render builds the `Dockerfile` in the repo root)
   - **Branch**: `main`
   - **Region**: Singapore, next to Neon. Postgres is on the path of every request
     (API key lookup, semantic cache), so it matters most which region the API shares.
   - **Instance type**: Free
   - **Health Check Path** (under Advanced): `/health`
4. **Environment variables** (Advanced → Add Environment Variable):

   | Key | Value |
   |---|---|
   | `DATABASE_URL` | the `postgresql+asyncpg://…?ssl=require` URL from step 1 |
   | `REDIS_URL` | the `rediss://…` URL from step 2 |
   | `ADMIN_TOKEN` | a long random string, e.g. output of `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
   | `GROQ_API_KEY` | from step 3 |
   | `GEMINI_API_KEY` | from step 3 |

   Do not set `PORT`: Render sets it, and `scripts/start.sh` listens on it.
5. Click **Deploy Web Service**. On start, the container runs `alembic upgrade head`
   and then uvicorn. The deploy is live when the log shows `Application startup complete`.

If a variable is missing or malformed, the deploy log shows one clear message, e.g.
`DATABASE_URL: must start with postgresql+asyncpg://`.

## 5. Check it works

```bash
export GATEWAY=https://YOUR-SERVICE.onrender.com
curl $GATEWAY/health
```

Expected (the live deploy answered exactly this):

```json
{"status":"ok","checks":{"database":"ok","redis":"ok"}}
```

`/health` returns 503 and names the failing part if Postgres or Redis is unreachable,
which is the quickest way to spot a wrong `DATABASE_URL` or `REDIS_URL`.

Create an API key for a client app:

```bash
curl -X POST $GATEWAY/admin/keys \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name": "demo"}'
```

Call it with the OpenAI SDK demo (only `base_url` changes):

```bash
GATEWAY_URL=$GATEWAY/v1 GATEWAY_API_KEY=gw_... uv run python scripts/demo_openai_client.py
```

Open the dashboard at `$GATEWAY/dashboard/` and paste the admin token.

## 6. Benchmark the live deploy

The same script as locally, pointed at the live URL with an existing API key. It sends
5 warm-up requests first (not counted) to wake Render, Neon and Upstash, and paces itself
under Groq's free-tier limits so the answers come from Groq instead of the fallback:

```bash
export GATEWAY_URL=$GATEWAY GATEWAY_API_KEY=gw_...
uv run python benchmarks/run_benchmark.py --name real \
  --label "real: live Render deploy, Groq openai/gpt-oss-20b + Gemini embeddings" \
  --system "Answer in at most three sentences." --warmup 5 --rpm 25 --tpm 6000
```

Results: [`benchmarks/results/real.md`](../benchmarks/results/real.md).

## Updating

Render redeploys on every push to the connected branch. Migrations run on each start,
so schema changes ship with the code.

## Limits of this free setup (good to say in an interview)

- **Cold starts**: Render sleeps the service after 15 idle minutes; the first request
  then takes about a minute. Neon also scales to zero, adding a little to the first query.
- **One instance**: the circuit breaker lives in process memory, so it resets on every
  restart (fine here; a multi-instance deployment would keep it in Redis).
- **Upstash command budget**: each chat request uses roughly 5-6 Redis commands
  (rate limits, token count, exact cache), so 500K commands is roughly 80-100K requests
  a month.
- **Migrations at startup** are safe with one instance. With several instances, run them
  once as a separate release step instead.
- **Redis is in another region.** The API and Postgres are in Singapore, Upstash is in
  Mumbai, so every Redis command (rate limit, token count, exact cache) crosses regions.
  An Upstash database in Singapore would make cache hits faster.
- **Groq free tier limits** (`openai/gpt-oss-20b`, checked 2026-12-14 at
  <https://console.groq.com/docs/rate-limits>): 30 requests/min, 8K tokens/min,
  1K requests/day, 200K tokens/day. gpt-oss is a reasoning model: one open question used
  about 1,700 tokens, so about 5 such requests a minute already reach the tokens/min limit. The gateway
  then falls back to Gemini, as designed.
