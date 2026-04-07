"""
Base Kafka producer with delivery guarantees, retries, and Prometheus metrics.
All topic-specific producers inherit from this.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from confluent_kafka import Producer, KafkaException
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config import settings
from logger import logger
from monitoring.metrics import messages_produced_total, ingestion_errors_total


def _delivery_report(err, msg) -> None:
    """Kafka delivery callback — logs success or failure per message."""
    if err:
        logger.error(
            "Kafka delivery failed",
            topic=msg.topic(),
            partition=msg.partition(),
            error=str(err),
        )
        ingestion_errors_total.labels(source="kafka", error_type="delivery_failure").inc()
    else:
        logger.debug(
            "Message delivered",
            topic=msg.topic(),
            partition=msg.partition(),
            offset=msg.offset(),
        )


class BaseProducer(ABC):
    """
    Thread-safe Kafka producer base class.

    Subclasses implement:
        - `topic` property  — target Kafka topic name
        - `run()`           — infinite poll/produce loop
    """

    def __init__(self) -> None:
        self._producer = Producer(self._kafka_config())
        logger.info(f"{self.__class__.__name__} initialised", topic=self.topic)

    # ── Kafka config ─────────────────────────────────────────────────────────

    @staticmethod
    def _kafka_config() -> dict[str, Any]:
        return {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "acks": "all",                      # wait for full ISR ack
            "retries": 5,
            "retry.backoff.ms": 500,
            "compression.type": "snappy",
            "linger.ms": 50,                    # micro-batching
            "batch.size": 65536,
            "queue.buffering.max.messages": 100_000,
        }

    # ── Abstract interface ────────────────────────────────────────────────────

    @property
    @abstractmethod
    def topic(self) -> str:
        """Kafka topic this producer writes to."""

    @abstractmethod
    async def run(self) -> None:
        """Start the produce loop. Should run indefinitely."""

    # ── Produce helpers ──────────────────────────────────────────────────────

    def produce(self, key: str, value: dict[str, Any]) -> None:
        """
        Serialize value to JSON and produce to self.topic.
        Calls poll() to trigger delivery callbacks.
        """
        try:
            self._producer.produce(
                topic=self.topic,
                key=key.encode("utf-8"),
                value=json.dumps(value, default=str).encode("utf-8"),
                on_delivery=_delivery_report,
            )
            self._producer.poll(0)   # non-blocking — trigger callbacks
            messages_produced_total.labels(topic=self.topic, ticker=key).inc()

        except KafkaException as exc:
            logger.error(
                "Kafka produce error",
                topic=self.topic,
                key=key,
                error=str(exc),
            )
            ingestion_errors_total.labels(source=self.topic, error_type="produce_error").inc()

    def flush(self, timeout: float = 10.0) -> int:
        """Flush all buffered messages. Returns number of messages still queued."""
        remaining = self._producer.flush(timeout)
        if remaining > 0:
            logger.warning(f"Kafka flush timeout — {remaining} messages still queued")
        return remaining

    def __del__(self) -> None:
        try:
            self.flush()
        except Exception:
            pass
