"""
Ingestion service entrypoint.
Runs all four producers concurrently in a single asyncio event loop.
One Docker container handles all data sources.
"""
from __future__ import annotations

import asyncio
import signal
import sys

from logger import logger
from monitoring.metrics import start_metrics_server
from ingestion.price_producer import PriceProducer
from ingestion.reddit_producer import RedditProducer
from ingestion.news_producer import NewsProducer
from ingestion.sec_producer import SECFilingsProducer
from config import settings


async def main() -> None:
    logger.info("Ingestion service starting", version=settings.app_version)

    # Start Prometheus scrape endpoint
    start_metrics_server(port=8000)
    logger.info("Prometheus metrics server started", port=8000)

    producers = [
        PriceProducer(),
        NewsProducer(),
        SECFilingsProducer(),
    ]

    # Reddit producer only starts if credentials are configured
    if settings.reddit_client_id and settings.reddit_client_secret:
        producers.append(RedditProducer())
    else:
        logger.warning("Reddit credentials not set — RedditProducer skipped")

    tasks = [asyncio.create_task(p.run(), name=type(p).__name__) for p in producers]

    # Graceful shutdown on SIGTERM / SIGINT
    loop = asyncio.get_running_loop()

    def _shutdown(sig_name: str) -> None:
        logger.info(f"Received {sig_name} — cancelling all producers")
        for task in tasks:
            task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, lambda s=sig.name: _shutdown(s))

    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for producer, result in zip(producers, results):
            if isinstance(result, Exception) and not isinstance(result, asyncio.CancelledError):
                logger.error(
                    "Producer exited with error",
                    producer=type(producer).__name__,
                    error=str(result),
                )
    except asyncio.CancelledError:
        logger.info("All producers cancelled — shutting down cleanly")
    finally:
        # Flush all remaining Kafka messages
        for p in producers:
            p.flush()
        logger.info("Ingestion service stopped")


if __name__ == "__main__":
    asyncio.run(main())
