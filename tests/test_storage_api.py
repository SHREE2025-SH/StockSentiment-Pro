"""
Tests for Step 5 — storage clients and FastAPI endpoints.
All external connections (InfluxDB, Postgres, Redis) are fully mocked.
FastAPI endpoints tested via httpx AsyncClient.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest
from httpx import AsyncClient, ASGITransport

from schemas import CompositeSignal, SignalDirection


# ── InfluxDB client ───────────────────────────────────────────────────────────

class TestInfluxStorage:
    @patch("storage.influx_client.InfluxDBClient")
    def test_write_signal_calls_write_api(self, MockClient, sample_composite_signal):
        from storage.influx_client import InfluxStorage

        mock_write_api = MagicMock()
        MockClient.return_value.write_api.return_value = mock_write_api
        MockClient.return_value.query_api.return_value = MagicMock()

        storage = InfluxStorage()
        storage.write_signal(sample_composite_signal)

        mock_write_api.write.assert_called_once()
        call_kwargs = mock_write_api.write.call_args.kwargs
        assert call_kwargs["bucket"] == "signals"

    @patch("storage.influx_client.InfluxDBClient")
    def test_write_batch_sends_all_points(self, MockClient, sample_composite_signal):
        from storage.influx_client import InfluxStorage

        mock_write_api = MagicMock()
        MockClient.return_value.write_api.return_value = mock_write_api
        MockClient.return_value.query_api.return_value = MagicMock()

        storage = InfluxStorage()
        signals = [sample_composite_signal] * 3
        storage.write_batch(signals)

        mock_write_api.write.assert_called_once()

    @patch("storage.influx_client.InfluxDBClient")
    def test_write_batch_empty_does_nothing(self, MockClient):
        from storage.influx_client import InfluxStorage

        mock_write_api = MagicMock()
        MockClient.return_value.write_api.return_value = mock_write_api
        MockClient.return_value.query_api.return_value = MagicMock()

        storage = InfluxStorage()
        storage.write_batch([])   # should not call write

        mock_write_api.write.assert_not_called()

    @patch("storage.influx_client.InfluxDBClient")
    def test_health_check_returns_bool(self, MockClient):
        from storage.influx_client import InfluxStorage

        MockClient.return_value.health.return_value = MagicMock()
        MockClient.return_value.write_api.return_value = MagicMock()
        MockClient.return_value.query_api.return_value = MagicMock()

        storage = InfluxStorage()
        result = storage.health_check()
        assert isinstance(result, bool)
        assert result is True

    @patch("storage.influx_client.InfluxDBClient")
    def test_health_check_false_on_exception(self, MockClient):
        from storage.influx_client import InfluxStorage

        MockClient.return_value.health.side_effect = Exception("connection refused")
        MockClient.return_value.write_api.return_value = MagicMock()
        MockClient.return_value.query_api.return_value = MagicMock()

        storage = InfluxStorage()
        assert storage.health_check() is False


# ── PostgreSQL client ─────────────────────────────────────────────────────────

class TestPostgresStorage:
    @pytest.mark.asyncio
    async def test_write_signal_executes_insert(self, sample_composite_signal):
        from storage.postgres_client import PostgresStorage

        mock_conn = AsyncMock()
        mock_pool = MagicMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)

        storage = PostgresStorage()
        storage._pool = mock_pool

        await storage.write_signal(sample_composite_signal)
        mock_conn.execute.assert_called_once()

        sql_called = mock_conn.execute.call_args[0][0]
        assert "INSERT INTO composite_signals" in sql_called

    @pytest.mark.asyncio
    async def test_write_signal_raises_without_pool(self, sample_composite_signal):
        from storage.postgres_client import PostgresStorage

        storage = PostgresStorage()
        # _pool is None by default
        with pytest.raises(RuntimeError, match="not initialised"):
            await storage.write_signal(sample_composite_signal)

    @pytest.mark.asyncio
    async def test_get_latest_signal_returns_dict(self, now):
        from storage.postgres_client import PostgresStorage

        mock_row = {"ticker": "AAPL", "composite_score": 0.5, "timestamp": now}
        mock_conn = AsyncMock()
        mock_conn.fetchrow = AsyncMock(return_value=mock_row)
        mock_pool = MagicMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)

        storage = PostgresStorage()
        storage._pool = mock_pool

        result = await storage.get_latest_signal("AAPL")
        assert result is not None
        assert result["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_get_latest_signal_returns_none_on_miss(self):
        from storage.postgres_client import PostgresStorage

        mock_conn = AsyncMock()
        mock_conn.fetchrow = AsyncMock(return_value=None)
        mock_pool = MagicMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)

        storage = PostgresStorage()
        storage._pool = mock_pool

        result = await storage.get_latest_signal("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_health_check_returns_true(self):
        from storage.postgres_client import PostgresStorage

        mock_conn = AsyncMock()
        mock_conn.fetchval = AsyncMock(return_value=1)
        mock_pool = MagicMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)

        storage = PostgresStorage()
        storage._pool = mock_pool

        assert await storage.health_check() is True

    @pytest.mark.asyncio
    async def test_health_check_false_without_pool(self):
        from storage.postgres_client import PostgresStorage
        storage = PostgresStorage()
        assert await storage.health_check() is False


# ── Redis client ──────────────────────────────────────────────────────────────

class TestRedisCache:
    @pytest.mark.asyncio
    async def test_set_signal_calls_setex(self, sample_composite_signal):
        from storage.redis_client import RedisCache

        mock_redis = AsyncMock()
        mock_redis.setex = AsyncMock(return_value=True)
        mock_redis.publish = AsyncMock(return_value=1)

        cache = RedisCache()
        cache._redis = mock_redis

        await cache.set_signal(sample_composite_signal)
        mock_redis.setex.assert_called_once()

        call_args = mock_redis.setex.call_args
        assert "AAPL" in call_args.kwargs["name"]

    @pytest.mark.asyncio
    async def test_get_signal_returns_dict(self, sample_composite_signal):
        from storage.redis_client import RedisCache

        mock_redis = AsyncMock()
        mock_redis.get = AsyncMock(return_value=sample_composite_signal.model_dump_json())

        cache = RedisCache()
        cache._redis = mock_redis

        result = await cache.get_signal("AAPL")
        assert result is not None
        assert result["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_get_signal_none_on_miss(self):
        from storage.redis_client import RedisCache

        mock_redis = AsyncMock()
        mock_redis.get = AsyncMock(return_value=None)

        cache = RedisCache()
        cache._redis = mock_redis

        assert await cache.get_signal("AAPL") is None

    @pytest.mark.asyncio
    async def test_set_alert_calls_setex(self):
        from storage.redis_client import RedisCache

        mock_redis = AsyncMock()
        cache = RedisCache()
        cache._redis = mock_redis

        await cache.set_alert("TSLA", ttl=3600)
        mock_redis.setex.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_alert_true_when_set(self):
        from storage.redis_client import RedisCache

        mock_redis = AsyncMock()
        mock_redis.get = AsyncMock(return_value="1")

        cache = RedisCache()
        cache._redis = mock_redis

        assert await cache.get_alert("TSLA") is True

    @pytest.mark.asyncio
    async def test_health_check_pings(self):
        from storage.redis_client import RedisCache

        mock_redis = AsyncMock()
        mock_redis.ping = AsyncMock(return_value=True)

        cache = RedisCache()
        cache._redis = mock_redis

        assert await cache.health_check() is True


# ── FastAPI endpoints ─────────────────────────────────────────────────────────

class TestFastAPIEndpoints:
    """Test FastAPI endpoints with mocked storage backends."""

    @pytest.fixture
    def mock_state(self, sample_composite_signal):
        """Patch app state with mock storage clients."""
        mock_influx = MagicMock()
        mock_influx.health_check.return_value = True
        mock_influx.query_history.return_value = []

        mock_postgres = AsyncMock()
        mock_postgres.health_check = AsyncMock(return_value=True)
        mock_postgres.get_latest_signal = AsyncMock(return_value=None)
        mock_postgres.get_signal_history = AsyncMock(return_value=[])

        mock_redis = AsyncMock()
        mock_redis.health_check = AsyncMock(return_value=True)
        mock_redis.get_signal = AsyncMock(return_value=None)
        mock_redis.get_alert = AsyncMock(return_value=False)

        return mock_influx, mock_postgres, mock_redis

    @pytest.mark.asyncio
    async def test_health_endpoint_returns_200(self, mock_state):
        from api.main import app, state

        mock_influx, mock_postgres, mock_redis = mock_state
        state.influx = mock_influx
        state.postgres = mock_postgres
        state.redis = mock_redis

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/health")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in ("healthy", "degraded")
        assert "services" in data
        assert "uptime_seconds" in data

    @pytest.mark.asyncio
    async def test_tickers_endpoint(self, mock_state):
        from api.main import app, state

        mock_influx, mock_postgres, mock_redis = mock_state
        state.influx = mock_influx
        state.postgres = mock_postgres
        state.redis = mock_redis

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/tickers")

        assert resp.status_code == 200
        data = resp.json()
        assert "tickers" in data
        assert "AAPL" in data["tickers"]

    @pytest.mark.asyncio
    async def test_signal_404_for_unknown_ticker(self, mock_state):
        from api.main import app, state

        mock_influx, mock_postgres, mock_redis = mock_state
        state.influx = mock_influx
        state.postgres = mock_postgres
        state.redis = mock_redis

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/signal/FAKECOIN")

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_signal_returns_cached_data(self, mock_state, sample_composite_signal):
        from api.main import app, state

        mock_influx, mock_postgres, mock_redis = mock_state
        # Redis cache hit
        mock_redis.get_signal = AsyncMock(
            return_value=json.loads(sample_composite_signal.model_dump_json())
        )
        state.influx = mock_influx
        state.postgres = mock_postgres
        state.redis = mock_redis

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/signal/AAPL")

        assert resp.status_code == 200
        data = resp.json()
        assert data["ticker"] == "AAPL"
        assert data["_source"] == "redis_cache"

    @pytest.mark.asyncio
    async def test_signal_404_when_no_data(self, mock_state):
        from api.main import app, state

        mock_influx, mock_postgres, mock_redis = mock_state
        # Both Redis and Postgres return nothing
        mock_redis.get_signal = AsyncMock(return_value=None)
        mock_postgres.get_latest_signal = AsyncMock(return_value=None)

        state.influx = mock_influx
        state.postgres = mock_postgres
        state.redis = mock_redis

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/signal/AAPL")

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_history_endpoint_returns_structure(self, mock_state):
        from api.main import app, state

        mock_influx, mock_postgres, mock_redis = mock_state
        state.influx = mock_influx
        state.postgres = mock_postgres
        state.redis = mock_redis

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/signal/AAPL/history?limit=10&hours=6")

        assert resp.status_code == 200
        data = resp.json()
        assert "ticker" in data
        assert "records" in data
        assert data["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_metrics_endpoint_returns_prometheus_format(self, mock_state):
        from api.main import app, state

        mock_influx, mock_postgres, mock_redis = mock_state
        state.influx = mock_influx
        state.postgres = mock_postgres
        state.redis = mock_redis

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/metrics")

        assert resp.status_code == 200
        assert "text/plain" in resp.headers["content-type"]
