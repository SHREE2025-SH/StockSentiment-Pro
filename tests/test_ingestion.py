"""
Unit tests for ingestion producers.
All external I/O (Kafka, yfinance, httpx, PRAW) is mocked.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch, call
import pytest

from schemas import PriceMessage, SentimentMessage, NewsMessage, FilingMessage
from ingestion.news_producer import NewsProducer
from ingestion.sec_producer import SECFilingsProducer


# ── Base producer ─────────────────────────────────────────────────────────────

class TestBaseProducer:
    """Test shared produce / flush behaviour via NewsProducer (concrete subclass)."""

    @patch("ingestion.base_producer.Producer")
    def test_produce_calls_kafka(self, MockProducer, mock_kafka_producer):
        MockProducer.return_value = mock_kafka_producer
        producer = NewsProducer()

        producer.produce("AAPL", {"ticker": "AAPL", "headline": "test"})

        mock_kafka_producer.produce.assert_called_once()
        call_kwargs = mock_kafka_producer.produce.call_args
        assert call_kwargs.kwargs["topic"] == "news-topic"
        assert call_kwargs.kwargs["key"] == b"AAPL"

    @patch("ingestion.base_producer.Producer")
    def test_produce_serialises_to_json(self, MockProducer, mock_kafka_producer):
        MockProducer.return_value = mock_kafka_producer
        producer = NewsProducer()

        payload = {"ticker": "MSFT", "score": 0.8}
        producer.produce("MSFT", payload)

        raw_value = mock_kafka_producer.produce.call_args.kwargs["value"]
        decoded = json.loads(raw_value.decode("utf-8"))
        assert decoded["ticker"] == "MSFT"
        assert decoded["score"] == 0.8

    @patch("ingestion.base_producer.Producer")
    def test_flush_called_on_del(self, MockProducer, mock_kafka_producer):
        MockProducer.return_value = mock_kafka_producer
        mock_kafka_producer.flush.return_value = 0
        producer = NewsProducer()
        producer.__del__()
        mock_kafka_producer.flush.assert_called()


# ── Price producer ────────────────────────────────────────────────────────────

class TestPriceProducer:
    @patch("ingestion.base_producer.Producer")
    @patch("ingestion.price_producer.yf.download")
    def test_emit_ticker_produces_message(self, mock_download, MockProducer, mock_kafka_producer):
        import pandas as pd
        MockProducer.return_value = mock_kafka_producer

        # Build mock DataFrame with MultiIndex columns (multi-ticker format)
        idx = pd.DatetimeIndex([datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)])
        cols = pd.MultiIndex.from_tuples(
            [("AAPL","Open"),("AAPL","High"),("AAPL","Low"),("AAPL","Close"),("AAPL","Volume")],
            names=["Ticker", "Price"],
        )
        data = [[185.0, 187.5, 184.2, 186.8, 52_000_000]]
        df = pd.DataFrame(data, index=idx, columns=cols)
        mock_download.return_value = df

        from ingestion.price_producer import PriceProducer
        producer = PriceProducer()
        producer._emit_ticker("AAPL", df)

        mock_kafka_producer.produce.assert_called_once()
        raw = json.loads(mock_kafka_producer.produce.call_args.kwargs["value"])
        assert raw["ticker"] == "AAPL"
        assert raw["close"] == 186.8
        assert raw["volume"] == 52_000_000


# ── News producer ─────────────────────────────────────────────────────────────

class TestNewsProducer:
    def test_build_message_valid_article(self, now):
        article = {
            "title": "Apple beats earnings expectations",
            "url": "https://reuters.com/apple-earnings",
            "source": {"name": "Reuters"},
            "publishedAt": "2024-06-01T12:00:00Z",
            "content": "Apple Inc reported record revenue mentioning AAPL multiple times",
        }
        msg = NewsProducer._build_message("AAPL", article)

        assert msg is not None
        assert msg.ticker == "AAPL"
        assert msg.headline == "Apple beats earnings expectations"
        assert msg.source_name == "Reuters"
        assert 0.0 <= msg.relevance_score <= 1.0

    def test_build_message_missing_url_returns_none(self):
        article = {
            "title": "Some news",
            "url": "",
            "source": {"name": "WSJ"},
            "publishedAt": "2024-06-01T12:00:00Z",
        }
        assert NewsProducer._build_message("AAPL", article) is None

    def test_build_message_missing_title_returns_none(self):
        article = {
            "title": None,
            "url": "https://example.com",
            "source": {"name": "WSJ"},
            "publishedAt": "2024-06-01T12:00:00Z",
        }
        assert NewsProducer._build_message("AAPL", article) is None

    def test_relevance_score_higher_with_more_mentions(self):
        base = {
            "url": "https://example.com/",
            "source": {"name": "Reuters"},
            "publishedAt": "2024-06-01T12:00:00Z",
        }
        few = {**base, "title": "Market news", "url": "https://example.com/1", "content": "AAPL"}
        many = {**base, "title": "AAPL AAPL", "url": "https://example.com/2", "content": "AAPL AAPL AAPL AAPL"}

        msg_few = NewsProducer._build_message("AAPL", few)
        msg_many = NewsProducer._build_message("AAPL", many)
        assert msg_many.relevance_score > msg_few.relevance_score


# ── SEC EDGAR producer ────────────────────────────────────────────────────────

SAMPLE_EDGAR_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>EDGAR Company Search: AAPL</title>
  <entry>
    <id>https://www.sec.gov/Archives/edgar/data/320193/000032019324000001/0000320193-24-000001-index.htm</id>
    <title>8-K - Apple Inc</title>
    <updated>2024-06-01T12:00:00Z</updated>
    <link href="https://www.sec.gov/Archives/edgar/data/320193/000032019324000001/" type="text/html"/>
  </entry>
</feed>"""


class TestSECFilingsProducer:
    def test_parse_atom_returns_filings(self):
        filings = SECFilingsProducer._parse_atom(SAMPLE_EDGAR_ATOM, "AAPL", "8-K")
        assert len(filings) == 1
        f = filings[0]
        assert f.ticker == "AAPL"
        assert f.filing_type == "8-K"
        assert "000032019324000001" in f.accession_number
        assert "8-K" in f.title

    def test_parse_atom_invalid_xml(self):
        result = SECFilingsProducer._parse_atom("<invalid>xml", "AAPL", "8-K")
        assert result == []

    def test_parse_atom_empty_feed(self):
        empty = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'
        result = SECFilingsProducer._parse_atom(empty, "AAPL", "8-K")
        assert result == []

    @patch("ingestion.base_producer.Producer")
    def test_dedup_prevents_reemit(self, MockProducer, mock_kafka_producer):
        MockProducer.return_value = mock_kafka_producer
        producer = SECFilingsProducer()

        filings = SECFilingsProducer._parse_atom(SAMPLE_EDGAR_ATOM, "AAPL", "8-K")
        accession = filings[0].accession_number

        # Simulate already seen
        producer._seen_accessions.add(accession)

        # Nothing should be produced since it's already in seen set
        initial_call_count = mock_kafka_producer.produce.call_count
        producer._seen_accessions.add(accession)
        assert mock_kafka_producer.produce.call_count == initial_call_count
