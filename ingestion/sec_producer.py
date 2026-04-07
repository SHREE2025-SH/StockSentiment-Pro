"""
SEC EDGAR producer — polls the EDGAR full-text RSS feed for 8-K, 10-Q, 10-K
filings from tracked tickers and emits FilingMessage to filings-topic.

EDGAR's full-text search is free and rate-limited to 10 req/s.
We poll every 10 minutes — well within limits.
"""
from __future__ import annotations

import asyncio
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from typing import Optional

import httpx

from config import settings
from logger import logger
from schemas import FilingMessage
from ingestion.base_producer import BaseProducer
from monitoring.metrics import ingestion_errors_total

# EDGAR full-text search RSS — returns recent filings matching a query
EDGAR_RSS = "https://efts.sec.gov/LATEST/search-index?q={ticker}&dateRange=custom&startdt={start}&forms={form_type}&hits.hits._source=period_of_report,file_date,entity_name,file_num,period_of_report,biz_location,inc_states,category&hits.hits.total.value=true"

EDGAR_ATOM = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&company={ticker}&type={form_type}&dateb=&owner=include&count=5&search_text=&output=atom"

POLL_INTERVAL_SECONDS = 600     # 10 minutes
FILING_TYPES = ["8-K", "10-Q", "10-K"]

# EDGAR rate limit header: User-Agent must identify you
EDGAR_HEADERS = {
    "User-Agent": "StockSentiment-Pro contact@stocksentiment.ai",
    "Accept-Encoding": "gzip, deflate",
}


class SECFilingsProducer(BaseProducer):
    """
    Monitors SEC EDGAR for new filings by tracked tickers.
    Emits FilingMessage records to filings-topic on new discoveries.
    """

    def __init__(self) -> None:
        super().__init__()
        self._seen_accessions: set[str] = set()

    @property
    def topic(self) -> str:
        return settings.kafka_topic_filings

    async def run(self) -> None:
        logger.info("SECFilingsProducer starting", filing_types=FILING_TYPES)
        async with httpx.AsyncClient(
            headers=EDGAR_HEADERS,
            timeout=30.0,
            follow_redirects=True,
        ) as client:
            while True:
                try:
                    await self._poll_all(client)
                except Exception as exc:
                    logger.exception("SECFilingsProducer poll failed", error=str(exc))
                    ingestion_errors_total.labels(
                        source="sec_edgar", error_type="poll_failure"
                    ).inc()

                await asyncio.sleep(POLL_INTERVAL_SECONDS)

    # ── Internal ─────────────────────────────────────────────────────────────

    async def _poll_all(self, client: httpx.AsyncClient) -> None:
        tasks = []
        for ticker in settings.tickers:
            for form_type in FILING_TYPES:
                tasks.append(self._fetch_filings(client, ticker, form_type))
                await asyncio.sleep(0.1)    # gentle EDGAR rate-limit spacing
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _fetch_filings(
        self, client: httpx.AsyncClient, ticker: str, form_type: str
    ) -> None:
        url = EDGAR_ATOM.format(ticker=ticker, form_type=form_type)

        try:
            resp = await client.get(url)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning(
                "EDGAR HTTP error",
                ticker=ticker,
                form_type=form_type,
                error=str(exc),
            )
            ingestion_errors_total.labels(
                source="sec_edgar", error_type="http_error"
            ).inc()
            return

        filings = self._parse_atom(resp.text, ticker, form_type)
        new_count = 0

        for filing in filings:
            if filing.accession_number in self._seen_accessions:
                continue
            self.produce(key=ticker, value=filing.model_dump(mode="json"))
            self._seen_accessions.add(filing.accession_number)
            new_count += 1

        if new_count:
            logger.info(
                "New filings emitted",
                ticker=ticker,
                form_type=form_type,
                count=new_count,
            )

    @staticmethod
    def _parse_atom(xml_text: str, ticker: str, form_type: str) -> list[FilingMessage]:
        """Parse EDGAR Atom XML feed into FilingMessage list."""
        results: list[FilingMessage] = []

        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            logger.error("EDGAR XML parse error", ticker=ticker, error=str(exc))
            return results

        ns = {"atom": "http://www.w3.org/2005/Atom"}

        for entry in root.findall("atom:entry", ns):
            try:
                title_el = entry.find("atom:title", ns)
                updated_el = entry.find("atom:updated", ns)
                link_el = entry.find("atom:link", ns)
                id_el = entry.find("atom:id", ns)

                if title_el is None or id_el is None:
                    continue

                title = title_el.text or ""
                entry_id = id_el.text or ""

                # Accession number is the last segment of the EDGAR URL id
                accession = entry_id.split("/")[-1].replace("-", "")
                if not accession:
                    continue

                url = link_el.attrib.get("href", "") if link_el is not None else ""

                ts_raw = updated_el.text if updated_el is not None else None
                ts = (
                    datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                    if ts_raw
                    else datetime.now(tz=timezone.utc)
                )

                results.append(
                    FilingMessage(
                        ticker=ticker,
                        timestamp=ts,
                        filing_type=form_type,
                        accession_number=accession,
                        url=url,
                        title=title[:500],
                    )
                )
            except Exception as exc:
                logger.debug("Failed to parse EDGAR entry", error=str(exc))
                continue

        return results
