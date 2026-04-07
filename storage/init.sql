-- StockSentiment-Pro — PostgreSQL schema
-- Run once on first container start via docker-entrypoint-initdb.d

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── Composite signals ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS composite_signals (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    ticker          VARCHAR(10) NOT NULL,
    timestamp       TIMESTAMPTZ NOT NULL,
    composite_score DOUBLE PRECISION NOT NULL,
    confidence_lower DOUBLE PRECISION NOT NULL,
    confidence_upper DOUBLE PRECISION NOT NULL,
    direction       VARCHAR(10) NOT NULL,

    -- Component scores
    finbert_score           DOUBLE PRECISION,
    lstm_delta              DOUBLE PRECISION,
    xgb_probability         DOUBLE PRECISION,
    attention_weight_finbert DOUBLE PRECISION,
    attention_weight_lstm    DOUBLE PRECISION,
    attention_weight_xgb     DOUBLE PRECISION,

    -- Anomaly
    is_anomaly      BOOLEAN DEFAULT FALSE,
    anomaly_score   DOUBLE PRECISION DEFAULT 0.0,

    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_signals_ticker_ts
    ON composite_signals (ticker, timestamp DESC);

-- ── Model audit log ────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS model_audit (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name      VARCHAR(50) NOT NULL,
    ticker          VARCHAR(10) NOT NULL,
    timestamp       TIMESTAMPTZ NOT NULL,
    input_hash      VARCHAR(64),           -- SHA-256 of input features
    prediction_raw  JSONB,
    latency_ms      DOUBLE PRECISION,
    error           TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_model_ticker
    ON model_audit (model_name, ticker, timestamp DESC);

-- ── Ticker metadata ────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS tickers (
    symbol          VARCHAR(10) PRIMARY KEY,
    name            VARCHAR(200),
    sector          VARCHAR(100),
    market_cap_usd  BIGINT,
    is_active       BOOLEAN DEFAULT TRUE,
    added_at        TIMESTAMPTZ DEFAULT NOW()
);

INSERT INTO tickers (symbol, name, sector) VALUES
    ('AAPL',  'Apple Inc.',             'Technology'),
    ('MSFT',  'Microsoft Corporation',  'Technology'),
    ('GOOGL', 'Alphabet Inc.',          'Technology'),
    ('AMZN',  'Amazon.com Inc.',        'Consumer Cyclical'),
    ('NVDA',  'NVIDIA Corporation',     'Technology'),
    ('TSLA',  'Tesla Inc.',             'Consumer Cyclical'),
    ('META',  'Meta Platforms Inc.',    'Communication Services')
ON CONFLICT (symbol) DO NOTHING;
