"""
Central configuration — every service imports from here.
Values are loaded from environment variables / .env file.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App meta ────────────────────────────────────────────────────────────
    app_name: str = "StockSentiment-Pro"
    app_version: str = "1.0.0"
    environment: str = "development"       # development | staging | production
    log_level: str = "INFO"

    # ── Kafka ────────────────────────────────────────────────────────────────
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_prices: str = "prices-topic"
    kafka_topic_sentiment: str = "sentiment-topic"
    kafka_topic_news: str = "news-topic"
    kafka_topic_filings: str = "filings-topic"
    kafka_consumer_group: str = "ss-pipeline"
    kafka_auto_offset_reset: str = "latest"

    # ── InfluxDB ─────────────────────────────────────────────────────────────
    influxdb_url: str = "http://localhost:8086"
    influxdb_token: str = "stocksentiment-super-secret-token"
    influxdb_org: str = "stocksentiment"
    influxdb_bucket: str = "signals"

    # ── Postgres ─────────────────────────────────────────────────────────────
    postgres_dsn: str = "postgresql://ssuser:sspassword@localhost:5432/stocksentiment"

    # ── Redis ────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379"
    redis_signal_ttl: int = 300        # seconds before latest signal expires

    # ── External APIs ────────────────────────────────────────────────────────
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "StockSentimentBot/1.0"
    news_api_key: str = ""

    # ── Model settings ───────────────────────────────────────────────────────
    finbert_model_name: str = "ProsusAI/finbert"
    finbert_batch_size: int = 32
    finbert_max_length: int = 512

    lstm_hidden_size: int = 256
    lstm_num_layers: int = 3
    lstm_dropout: float = 0.3
    lstm_sequence_length: int = 60      # 60 time steps lookback

    xgb_n_estimators: int = 500
    xgb_max_depth: int = 7
    xgb_learning_rate: float = 0.05

    # ── Pipeline ─────────────────────────────────────────────────────────────
    tickers: list[str] = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"]
    price_poll_interval_seconds: int = 60
    sentiment_window_minutes: int = 30

    # ── FastAPI ──────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 7860
    api_workers: int = 2

    # ── Prometheus ───────────────────────────────────────────────────────────
    metrics_port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()


settings = get_settings()
