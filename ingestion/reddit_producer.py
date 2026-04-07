"""
Reddit sentiment producer.

Streams posts + comments from r/wallstreetbets, r/investing, r/stocks
and emits SentimentMessage records to sentiment-topic.

Uses PRAW (Python Reddit API Wrapper) in streaming mode.
Filters posts mentioning tracked tickers via keyword matching.
"""
from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from typing import Iterator

import praw
from praw.models import Submission, Comment

from config import settings
from logger import logger
from schemas import SentimentMessage
from ingestion.base_producer import BaseProducer
from monitoring.metrics import ingestion_errors_total


# Subreddits to monitor
SUBREDDITS = ["wallstreetbets", "investing", "stocks", "StockMarket", "options"]

# Build regex that matches tickers like $AAPL or standalone AAPL
def _build_ticker_pattern(tickers: list[str]) -> re.Pattern:
    joined = "|".join(re.escape(t) for t in tickers)
    return re.compile(rf"\$?(?:{joined})\b", re.IGNORECASE)


class RedditProducer(BaseProducer):
    """
    Streams Reddit submissions + top comments in real-time.
    Detects ticker mentions and emits SentimentMessage to Kafka.
    """

    def __init__(self) -> None:
        super().__init__()
        self._reddit = self._init_reddit()
        self._ticker_pattern = _build_ticker_pattern(settings.tickers)
        self._ticker_set = set(settings.tickers)

    @property
    def topic(self) -> str:
        return settings.kafka_topic_sentiment

    async def run(self) -> None:
        logger.info("RedditProducer starting", subreddits=SUBREDDITS)
        loop = asyncio.get_running_loop()

        # PRAW streaming is blocking — run in thread pool
        await loop.run_in_executor(None, self._stream_loop)

    # ── Internal ─────────────────────────────────────────────────────────────

    @staticmethod
    def _init_reddit() -> praw.Reddit:
        return praw.Reddit(
            client_id=settings.reddit_client_id,
            client_secret=settings.reddit_client_secret,
            user_agent=settings.reddit_user_agent,
            ratelimit_seconds=1,
        )

    def _stream_loop(self) -> None:
        """Blocking PRAW stream — runs in executor thread."""
        subreddit = self._reddit.subreddit("+".join(SUBREDDITS))

        try:
            for submission in subreddit.stream.submissions(skip_existing=True):
                self._process_submission(submission)
        except Exception as exc:
            logger.error("Reddit stream error", error=str(exc))
            ingestion_errors_total.labels(
                source="reddit", error_type="stream_error"
            ).inc()

    def _process_submission(self, submission: Submission) -> None:
        """Extract text, detect tickers, emit one message per matched ticker."""
        full_text = f"{submission.title} {submission.selftext or ''}"
        tickers_found = self._extract_tickers(full_text)

        if not tickers_found:
            return

        engagement = self._engagement_score(
            upvotes=submission.score,
            comments=submission.num_comments,
        )

        for ticker in tickers_found:
            msg = SentimentMessage(
                ticker=ticker,
                timestamp=datetime.fromtimestamp(
                    submission.created_utc, tz=timezone.utc
                ),
                text=full_text[:1000],   # cap at 1000 chars — FinBERT max tokens
                source="reddit",
                source_id=submission.id,
                upvotes=max(0, submission.score),
                engagement_score=engagement,
            )
            self.produce(key=ticker, value=msg.model_dump(mode="json"))
            logger.debug(
                "Reddit post emitted",
                ticker=ticker,
                post_id=submission.id,
                upvotes=submission.score,
            )

    def _extract_tickers(self, text: str) -> list[str]:
        """Return de-duplicated list of tracked tickers found in text."""
        matches = self._ticker_pattern.findall(text)
        found = set()
        for m in matches:
            clean = m.lstrip("$").upper()
            if clean in self._ticker_set:
                found.add(clean)
        return list(found)

    @staticmethod
    def _engagement_score(upvotes: int, comments: int) -> float:
        """
        Normalised engagement score [0, 1].
        Uses log scale so viral posts don't dominate.
        """
        import math
        raw = math.log1p(max(0, upvotes)) + 0.5 * math.log1p(max(0, comments))
        # Cap at log(10001) + 0.5*log(1001) ≈ 13.3 → normalise to [0,1]
        return min(round(raw / 13.3, 4), 1.0)
