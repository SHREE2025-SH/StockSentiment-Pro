"""
FinBERT fine-tuner.

Loads ProsusAI/finbert (already pre-trained on financial text),
then fine-tunes it on:
  1. Financial PhraseBank (Malo et al., 2014) — 4840 labeled sentences
  2. Any custom CSV you place at data/custom_sentiment.csv

Output: checkpoints/finbert-finetuned/  (saved as HuggingFace model dir)

Usage:
    python -m models.finbert.trainer --epochs 3 --batch-size 16
"""
from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import typer
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from config import settings
from logger import logger

app = typer.Typer()

BASE_MODEL = settings.finbert_model_name          # "ProsusAI/finbert"
CHECKPOINT_DIR = Path("models/finbert/checkpoints")
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_financial_phrasebank(agreement: str = "50agree") -> list[dict]:
    logger.info("Loading Financial PhraseBank", agreement=agreement)
    try:
        ds = load_dataset("financial_phrasebank", f"sentences_{agreement}", trust_remote_code=True)
        records = []
        for item in ds["train"]:
            label_int = item["label"]
            label_str = ["negative", "neutral", "positive"][label_int]
            records.append({"text": item["sentence"], "label": label_str})
        logger.info(f"Loaded {len(records)} phrasebank records")
        return records
    except Exception as exc:
        logger.warning(f"Could not load Financial PhraseBank: {exc} — using synthetic fallback")
        return _synthetic_fallback()


def load_custom_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "").strip().lower()
            text = row.get("text", "").strip()
            if text and label in LABEL2ID:
                records.append({"text": text, "label": label})
    logger.info(f"Loaded {len(records)} custom records from {path}")
    return records


def _synthetic_fallback() -> list[dict]:
    """Minimal synthetic dataset — used when HuggingFace Hub is unavailable."""
    base = [
        {"text": "Record earnings beat all analyst expectations by wide margin", "label": "positive"},
        {"text": "Company reports strongest revenue growth in five years", "label": "positive"},
        {"text": "Stock surges after breakthrough product launch announcement", "label": "positive"},
        {"text": "Dividend raised as management signals confidence in outlook", "label": "positive"},
        {"text": "Institutional investors accumulate shares at multi-year lows", "label": "positive"},
        {"text": "Massive layoffs announced as revenue collapses below guidance", "label": "negative"},
        {"text": "SEC launches fraud investigation into accounting practices", "label": "negative"},
        {"text": "Credit rating downgraded on deteriorating balance sheet", "label": "negative"},
        {"text": "CEO resignation sparks panic selling across the sector", "label": "negative"},
        {"text": "Supply chain disruptions to weigh heavily on next quarter margins", "label": "negative"},
        {"text": "Company files standard quarterly report with no surprises", "label": "neutral"},
        {"text": "Board meeting scheduled to review strategic options", "label": "neutral"},
        {"text": "Annual general meeting set for next month as planned", "label": "neutral"},
        {"text": "Operations continue normally across all business segments", "label": "neutral"},
        {"text": "Company maintains guidance range issued at start of year", "label": "neutral"},
    ]
    return base * 15   # 225 samples — enough for a demo fine-tune


# ── Dataset preparation ───────────────────────────────────────────────────────

def build_dataset(
    records: list[dict],
    tokenizer,
    max_length: int = 512,
    val_split: float = 0.15,
    seed: int = 42,
) -> DatasetDict:
    random.seed(seed)
    random.shuffle(records)
    split_idx = int(len(records) * (1 - val_split))

    def _tokenize(batch):
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        encoded["labels"] = [LABEL2ID[lbl] for lbl in batch["label"]]
        return encoded

    train_ds = Dataset.from_list(records[:split_idx]).map(
        _tokenize, batched=True, remove_columns=["text", "label"]
    )
    val_ds = Dataset.from_list(records[split_idx:]).map(
        _tokenize, batched=True, remove_columns=["text", "label"]
    )
    logger.info(f"Dataset: {len(train_ds)} train / {len(val_ds)} val")
    return DatasetDict({"train": train_ds, "validation": val_ds})


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
    }


# ── Training ──────────────────────────────────────────────────────────────────

@app.command()
def train(
    epochs: int = typer.Option(3, help="Fine-tuning epochs"),
    batch_size: int = typer.Option(16, help="Per-device batch size"),
    lr: float = typer.Option(2e-5, help="Learning rate"),
    warmup_ratio: float = typer.Option(0.1, help="LR warmup ratio"),
    weight_decay: float = typer.Option(0.01, help="L2 weight decay"),
    max_length: int = typer.Option(512, help="Max token length"),
    custom_csv: Optional[Path] = typer.Option(None, help="Custom labeled CSV path"),
    output_dir: Path = typer.Option(CHECKPOINT_DIR / "finbert-finetuned"),
    fp16: bool = typer.Option(False, help="Mixed precision (CUDA only)"),
) -> None:
    logger.info("FinBERT fine-tuning starting", base_model=BASE_MODEL)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    logger.info(f"Model params: {model.num_parameters():,}")

    records = load_financial_phrasebank(agreement="66agree")
    if custom_csv:
        records += load_custom_csv(custom_csv)

    dist = Counter(r["label"] for r in records)
    logger.info("Label distribution", **dist)

    dataset = build_dataset(records, tokenizer, max_length=max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        fp16=fp16 and torch.cuda.is_available(),
        logging_dir=str(output_dir / "logs"),
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=0,   # Windows-safe
        seed=42,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logger.info("Training...")
    result = trainer.train()
    logger.info("Training complete", **result.metrics)

    eval_results = trainer.evaluate()
    logger.info("Eval results", **eval_results)

    preds_out = trainer.predict(dataset["validation"])
    y_pred = np.argmax(preds_out.predictions, axis=-1)
    report = classification_report(preds_out.label_ids, y_pred, target_names=list(LABEL2ID.keys()))
    print(f"\nClassification Report:\n{report}")

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info(f"Saved to {output_dir}")


if __name__ == "__main__":
    app()
