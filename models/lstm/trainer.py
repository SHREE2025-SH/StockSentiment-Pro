"""
Bi-LSTM trainer.

Downloads 2 years of daily OHLCV for all configured tickers,
engineers features, trains the BiLSTMAttention model with:
  - Combined cross-entropy (direction) + MSE (price delta) loss
  - Cosine annealing LR scheduler
  - Early stopping on validation direction accuracy
  - Checkpoint saving on best val accuracy

Usage:
    python -m models.lstm.trainer --epochs 50 --tickers AAPL MSFT GOOGL
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import typer
import yfinance as yf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset, random_split

from config import settings
from logger import logger
from models.lstm.features import compute_features, make_sequences, N_FEATURES
from models.lstm.model import BiLSTMAttention
from monitoring.metrics import inference_duration_seconds

app = typer.Typer()

CHECKPOINT_DIR = Path("models/lstm/checkpoints")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Loss weights
DIRECTION_WEIGHT = 0.7
DELTA_WEIGHT = 0.3


def download_ticker_data(tickers: list[str], period: str = "2y") -> dict:
    """Download OHLCV data for all tickers. Returns dict[ticker → DataFrame]."""
    logger.info("Downloading price data", tickers=tickers, period=period)
    data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
            if df.empty:
                logger.warning("No data returned", ticker=ticker)
                continue
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            data[ticker] = df
            logger.debug(f"Downloaded {len(df)} rows for {ticker}")
        except Exception as exc:
            logger.error("Download failed", ticker=ticker, error=str(exc))
    return data


def build_combined_dataset(
    ticker_data: dict,
    seq_len: int,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Build train/val DataLoaders from all tickers combined."""
    all_X, all_y_dir, all_y_delta = [], [], []

    for ticker, df in ticker_data.items():
        try:
            features = compute_features(df)
            X, y_dir, y_delta = make_sequences(features, seq_len=seq_len)
            all_X.append(X)
            all_y_dir.append(y_dir)
            all_y_delta.append(y_delta)
            logger.debug(f"Sequences built for {ticker}: {len(X)}")
        except Exception as exc:
            logger.error("Feature engineering failed", ticker=ticker, error=str(exc))

    if not all_X:
        raise ValueError("No sequences built — check ticker data")

    X = torch.tensor(np.concatenate(all_X), dtype=torch.float32)
    y_dir = torch.tensor(np.concatenate(all_y_dir), dtype=torch.long)
    y_delta = torch.tensor(np.concatenate(all_y_delta), dtype=torch.float32).unsqueeze(-1)

    dataset = TensorDataset(X, y_dir, y_delta)
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    logger.info(f"Dataset: {train_size} train / {val_size} val sequences")
    return train_loader, val_loader


def evaluate(model: BiLSTMAttention, loader: DataLoader) -> dict:
    model.eval()
    total_loss = correct = total = 0
    mse_sum = 0.0
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    with torch.no_grad():
        for X_b, y_dir_b, y_delta_b in loader:
            X_b = X_b.to(DEVICE)
            y_dir_b = y_dir_b.to(DEVICE)
            y_delta_b = y_delta_b.to(DEVICE)

            dir_logits, pred_delta, _ = model(X_b)
            loss = (
                DIRECTION_WEIGHT * ce_loss(dir_logits, y_dir_b)
                + DELTA_WEIGHT * mse_loss(pred_delta, y_delta_b)
            )

            preds = dir_logits.argmax(dim=-1)
            correct += (preds == y_dir_b).sum().item()
            total += len(y_dir_b)
            total_loss += loss.item() * len(y_dir_b)
            mse_sum += mse_loss(pred_delta, y_delta_b).item() * len(y_dir_b)

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "mse": mse_sum / total,
    }


@app.command()
def train(
    epochs: int = typer.Option(50, help="Max training epochs"),
    seq_len: int = typer.Option(60, help="Lookback window (timesteps)"),
    hidden_size: int = typer.Option(256, help="LSTM hidden size"),
    num_layers: int = typer.Option(3, help="LSTM layers"),
    dropout: float = typer.Option(0.3, help="Dropout rate"),
    lr: float = typer.Option(1e-3, help="Initial learning rate"),
    patience: int = typer.Option(8, help="Early stopping patience"),
    period: str = typer.Option("2y", help="yfinance download period"),
    tickers: list[str] = typer.Option(None, help="Tickers to train on (default: config)"),
) -> None:
    tickers = tickers or settings.tickers
    logger.info("BiLSTM training starting", tickers=tickers, device=str(DEVICE))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    ticker_data = download_ticker_data(tickers, period=period)
    if not ticker_data:
        raise RuntimeError("No data downloaded")

    train_loader, val_loader = build_combined_dataset(ticker_data, seq_len=seq_len)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = BiLSTMAttention(
        n_features=N_FEATURES,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(DEVICE)
    logger.info(f"Model parameters: {model.count_parameters():,}")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for X_b, y_dir_b, y_delta_b in train_loader:
            X_b = X_b.to(DEVICE)
            y_dir_b = y_dir_b.to(DEVICE)
            y_delta_b = y_delta_b.to(DEVICE)

            optimizer.zero_grad()
            dir_logits, pred_delta, _ = model(X_b)

            loss = (
                DIRECTION_WEIGHT * ce_loss(dir_logits, y_dir_b)
                + DELTA_WEIGHT * mse_loss(pred_delta, y_delta_b)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        val_metrics = evaluate(model, val_loader)
        val_acc = val_metrics["accuracy"]
        lr_now = scheduler.get_last_lr()[0]

        logger.info(
            f"Epoch {epoch:3d}/{epochs}",
            train_loss=f"{train_loss/len(train_loader):.4f}",
            val_loss=f"{val_metrics['loss']:.4f}",
            val_acc=f"{val_acc:.4f}",
            val_mse=f"{val_metrics['mse']:.6f}",
            lr=f"{lr_now:.6f}",
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            ckpt_path = CHECKPOINT_DIR / "best_lstm.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_mse": val_metrics["mse"],
                "n_features": N_FEATURES,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "seq_len": seq_len,
            }, ckpt_path)
            logger.info(f"Checkpoint saved → {ckpt_path} (val_acc={val_acc:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    logger.info(f"Training complete. Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    app()
