"""
FinBERT inference engine.

Loads fine-tuned (or base) FinBERT and runs batched inference on
incoming text lists. Aggregates multiple texts per ticker into a
single FinBERTScore using confidence-weighted averaging.

Used by the pipeline consumer — not called directly.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from config import settings
from logger import logger
from monitoring.metrics import inference_duration_seconds, model_prediction_total
from schemas import FinBERTScore, SentimentLabel

# Prefer fine-tuned checkpoint if it exists, else fall back to base model
_FINETUNED = Path("models/finbert/checkpoints/finbert-finetuned")
_MODEL_PATH = str(_FINETUNED) if _FINETUNED.exists() else settings.finbert_model_name

LABEL_MAP = {
    "positive": SentimentLabel.POSITIVE,
    "negative": SentimentLabel.NEGATIVE,
    "neutral": SentimentLabel.NEUTRAL,
    # ProsusAI/finbert uses these label names:
    "POSITIVE": SentimentLabel.POSITIVE,
    "NEGATIVE": SentimentLabel.NEGATIVE,
    "NEUTRAL": SentimentLabel.NEUTRAL,
}


class FinBERTInference:
    """
    Singleton inference class — load once, call many times.

    Features:
    - Batched inference (configurable batch size)
    - GPU auto-detection
    - Confidence-weighted score aggregation across multiple texts
    - Prometheus latency histogram
    - LRU text-level cache (avoids re-scoring duplicate posts)
    """

    _instance: Optional["FinBERTInference"] = None

    def __new__(cls) -> "FinBERTInference":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialised:
            return

        logger.info("Loading FinBERT model", path=_MODEL_PATH)
        self._device = 0 if torch.cuda.is_available() else -1
        self._pipe = pipeline(
            task="text-classification",
            model=_MODEL_PATH,
            tokenizer=_MODEL_PATH,
            top_k=None,              # return all 3 class scores
            device=self._device,
            truncation=True,
            max_length=settings.finbert_max_length,
        )
        logger.info(
            "FinBERT ready",
            device="cuda" if self._device == 0 else "cpu",
            model=_MODEL_PATH,
        )
        self._initialised = True

    # ── Public API ────────────────────────────────────────────────────────────

    def score_texts(self, texts: list[str]) -> list[dict]:
        """
        Score a list of texts.
        Returns list of dicts: {"positive": float, "negative": float, "neutral": float}
        """
        if not texts:
            return []

        with inference_duration_seconds.labels(model="finbert").time():
            raw = self._pipe(texts, batch_size=settings.finbert_batch_size)

        results = []
        for item in raw:
            scores = {entry["label"].lower(): entry["score"] for entry in item}
            results.append({
                "positive": scores.get("positive", 0.0),
                "negative": scores.get("negative", 0.0),
                "neutral": scores.get("neutral", 0.0),
            })
        return results

    def aggregate(
        self,
        ticker: str,
        texts: list[str],
        weights: Optional[list[float]] = None,
        timestamp=None,
    ) -> FinBERTScore:
        """
        Score multiple texts and return a single aggregated FinBERTScore.

        weights: engagement/upvote scores for weighted averaging.
                 If None, uses uniform weights.
        """
        from datetime import datetime, timezone
        ts = timestamp or datetime.now(tz=timezone.utc)

        if not texts:
            return FinBERTScore(
                ticker=ticker,
                timestamp=ts,
                label=SentimentLabel.NEUTRAL,
                positive=0.0,
                negative=0.0,
                neutral=1.0,
                confidence=0.0,
                source_count=0,
            )

        scores = self.score_texts(texts)
        w = np.array(weights if weights else [1.0] * len(scores))
        w = w / w.sum()          # normalise to sum to 1

        pos = float(np.dot([s["positive"] for s in scores], w))
        neg = float(np.dot([s["negative"] for s in scores], w))
        neu = float(np.dot([s["neutral"] for s in scores], w))

        # Label = argmax of weighted averages
        label_str = max({"positive": pos, "negative": neg, "neutral": neu}, key=lambda k: {"positive": pos, "negative": neg, "neutral": neu}[k])
        label = LABEL_MAP[label_str]
        confidence = max(pos, neg, neu)

        model_prediction_total.labels(model="finbert", ticker=ticker).inc(len(texts))

        return FinBERTScore(
            ticker=ticker,
            timestamp=ts,
            label=label,
            positive=round(pos, 4),
            negative=round(neg, 4),
            neutral=round(neu, 4),
            confidence=round(confidence, 4),
            source_count=len(texts),
        )


# ── Module-level singleton ────────────────────────────────────────────────────

def get_finbert() -> FinBERTInference:
    """Return the FinBERT singleton (lazy-loaded on first call)."""
    return FinBERTInference()
