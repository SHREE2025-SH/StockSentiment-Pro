"""
FastAPI application entry point.

Endpoints:
    GET /health              — service health + dependency status
    GET /signal/{ticker}     — latest composite signal (Redis → Postgres fallback)
    GET /signal/{ticker}/history — paginated signal history
    GET /tickers             — list of tracked tickers
    GET /metrics             — Prometheus scrape endpoint (via middleware)

Design decisions:
    - Redis is the primary read path (sub-millisecond)
    - Postgres is the fallback when Redis TTL has expired
    - All endpoints return typed Pydantic responses
    - Prometheus middleware instruments every request automatically
    - Lifespan context manager handles storage client lifecycle
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from config import settings
from logger import logger
from monitoring.metrics import api_request_duration_seconds, api_requests_total, start_metrics_server
from schemas import CompositeSignal, HealthResponse, SignalResponse
from storage.influx_client import InfluxStorage
from storage.postgres_client import PostgresStorage
from storage.redis_client import RedisCache

# ── App state (shared across requests) ───────────────────────────────────────

_start_time = time.monotonic()

class AppState:
    influx: InfluxStorage
    postgres: PostgresStorage
    redis: RedisCache


state = AppState()


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init storage clients. Shutdown: close them cleanly."""
    logger.info("FastAPI startup", version=settings.app_version)

    state.influx = InfluxStorage()
    state.postgres = PostgresStorage()
    state.redis = RedisCache()

    await state.postgres.init()
    await state.redis.init()

    logger.info("All storage clients ready")
    yield

    # Shutdown
    await state.postgres.close()
    await state.redis.close()
    state.influx.close()
    logger.info("FastAPI shutdown complete")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="StockSentiment-Pro API",
    description="Real-time stock sentiment analysis — FinBERT + Bi-LSTM + XGBoost ensemble",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ── Prometheus middleware ─────────────────────────────────────────────────────

@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    elapsed = time.monotonic() - start

    endpoint = request.url.path
    method = request.method
    status = str(response.status_code)

    api_request_duration_seconds.labels(method=method, endpoint=endpoint, status_code=status).observe(elapsed)
    api_requests_total.labels(method=method, endpoint=endpoint, status_code=status).inc()

    return response


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    """Service health check — verifies all storage backends are reachable."""
    influx_ok = state.influx.health_check()
    postgres_ok = await state.postgres.health_check()
    redis_ok = await state.redis.health_check()

    all_ok = influx_ok and postgres_ok and redis_ok
    uptime = time.monotonic() - _start_time

    return HealthResponse(
        status="healthy" if all_ok else "degraded",
        version=settings.app_version,
        services={
            "influxdb": influx_ok,
            "postgres": postgres_ok,
            "redis": redis_ok,
        },
        uptime_seconds=round(uptime, 1),
    )


@app.get("/tickers", tags=["signals"])
async def list_tickers() -> dict:
    """Return the list of tracked tickers."""
    return {"tickers": settings.tickers, "count": len(settings.tickers)}


@app.get("/signal/{ticker}", tags=["signals"])
async def get_signal(ticker: str) -> dict:
    """
    Return the latest composite signal for a ticker.

    Read path:
        1. Redis cache (TTL-based, sub-millisecond)
        2. Postgres fallback (if Redis miss)
        3. 404 if no data available
    """
    ticker = ticker.upper()
    if ticker not in settings.tickers:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' not tracked")

    # Try Redis first
    cached = await state.redis.get_signal(ticker)
    if cached:
        cached["_source"] = "redis_cache"
        return cached

    # Fall back to Postgres
    pg_row = await state.postgres.get_latest_signal(ticker)
    if pg_row:
        # Serialize datetime fields
        for k, v in pg_row.items():
            if hasattr(v, "isoformat"):
                pg_row[k] = v.isoformat()
        pg_row["_source"] = "postgres"
        return pg_row

    raise HTTPException(
        status_code=404,
        detail=f"No signal data available for {ticker} — pipeline may not have started yet",
    )


@app.get("/signal/{ticker}/history", tags=["signals"])
async def get_signal_history(
    ticker: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    hours: int = Query(default=24, ge=1, le=720),
) -> dict:
    """
    Return paginated signal history for a ticker.
    Queries InfluxDB for time-series data (fast range queries).
    Falls back to Postgres if InfluxDB is unavailable.
    """
    ticker = ticker.upper()
    if ticker not in settings.tickers:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' not tracked")

    # Try InfluxDB for time-series
    influx_records = state.influx.query_history(ticker, hours=hours, limit=limit)
    if influx_records:
        return {
            "ticker": ticker,
            "source": "influxdb",
            "hours": hours,
            "count": len(influx_records),
            "records": influx_records,
        }

    # Fallback to Postgres
    pg_records = await state.postgres.get_signal_history(ticker, limit=limit, offset=offset)
    for row in pg_records:
        for k, v in row.items():
            if hasattr(v, "isoformat"):
                row[k] = v.isoformat()

    return {
        "ticker": ticker,
        "source": "postgres",
        "count": len(pg_records),
        "records": pg_records,
    }


@app.get("/signal/{ticker}/alert", tags=["signals"])
async def get_alert_status(ticker: str) -> dict:
    """Check if ticker has an active alert (anomaly detected)."""
    ticker = ticker.upper()
    has_alert = await state.redis.get_alert(ticker)
    return {"ticker": ticker, "has_alert": has_alert}


@app.get("/metrics", tags=["ops"], include_in_schema=False)
async def metrics():
    """Prometheus scrape endpoint."""
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)


# ── Dev entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        log_level=settings.log_level.lower(),
    )
