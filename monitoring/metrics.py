"""
Central Prometheus metrics registry.
All services import the specific counters/gauges they need from here.
"""
from prometheus_client import Counter, Gauge, Histogram, Summary, start_http_server
from config import settings

# ── Ingestion metrics ────────────────────────────────────────────────────────

messages_produced_total = Counter(
    "ss_messages_produced_total",
    "Total Kafka messages produced",
    ["topic", "ticker"],
)

ingestion_errors_total = Counter(
    "ss_ingestion_errors_total",
    "Total ingestion errors",
    ["source", "error_type"],
)

# ── Pipeline / model metrics ─────────────────────────────────────────────────

inference_duration_seconds = Histogram(
    "ss_inference_duration_seconds",
    "Model inference latency",
    ["model"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)

model_prediction_total = Counter(
    "ss_model_prediction_total",
    "Total predictions made by each model",
    ["model", "ticker"],
)

composite_score_gauge = Gauge(
    "ss_composite_score",
    "Latest composite sentiment score per ticker",
    ["ticker"],
)

anomaly_detected_total = Counter(
    "ss_anomaly_detected_total",
    "Total anomalies flagged by XGBoost isolation forest",
    ["ticker"],
)

# ── Model drift metrics ──────────────────────────────────────────────────────

lstm_mse_rolling = Gauge(
    "ss_lstm_mse_rolling",
    "Rolling MSE of LSTM predictions",
    ["ticker"],
)

finbert_confidence_avg = Gauge(
    "ss_finbert_confidence_avg",
    "Rolling average FinBERT confidence score",
    ["ticker"],
)

# ── Storage metrics ──────────────────────────────────────────────────────────

storage_write_duration_seconds = Histogram(
    "ss_storage_write_duration_seconds",
    "Latency of storage write operations",
    ["backend"],
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5],
)

storage_errors_total = Counter(
    "ss_storage_errors_total",
    "Total storage write/read errors",
    ["backend", "operation"],
)

# ── API metrics ──────────────────────────────────────────────────────────────

api_request_duration_seconds = Histogram(
    "ss_api_request_duration_seconds",
    "FastAPI endpoint latency",
    ["method", "endpoint", "status_code"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)

api_requests_total = Counter(
    "ss_api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status_code"],
)


def start_metrics_server(port: int | None = None) -> None:
    """Start Prometheus scrape endpoint on given port."""
    p = port or settings.metrics_port
    start_http_server(p)
