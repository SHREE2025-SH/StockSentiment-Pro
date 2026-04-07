"""
Bidirectional LSTM with multi-head self-attention for price sequence modelling.

Architecture:
    Input  → [batch, seq_len, n_features]
    BiLSTM → [batch, seq_len, hidden*2]   (forward + backward hidden states)
    Attention → weighted sum over time steps → [batch, hidden*2]
    Dropout → FC layers → [batch, 3]
                          ↑
              (direction logits: bearish / neutral / bullish)
              + scalar predicted % price change

Why Bidirectional?
    Future context helps disambiguate noisy price moves.
    e.g. a sudden dip that recovers within 5 bars reads differently
    when the model sees both directions.

Why Self-Attention?
    Not all 60 time steps are equally informative.
    Attention learns which timesteps (earnings day, gap-up bar, etc.)
    to weight most heavily — and we expose those weights in the output
    for interpretability.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadTemporalAttention(nn.Module):
    """
    Multi-head scaled dot-product attention over the time dimension.
    Returns attended context vector + attention weights per head.
    """

    def __init__(self, hidden_size: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: [batch, seq_len, hidden]
        Returns:
            context: [batch, hidden]   — attended representation
            weights: [batch, seq_len]  — averaged attention across heads
        """
        B, T, H = x.shape
        nh, hd = self.num_heads, self.head_dim

        Q = self.q(x).view(B, T, nh, hd).transpose(1, 2)   # [B, nh, T, hd]
        K = self.k(x).view(B, T, nh, hd).transpose(1, 2)
        V = self.v(x).view(B, T, nh, hd).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, nh, T, T]
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Self-attention: each position attends to all others; take the last position's weights
        # as the "query" for sequence summarisation
        last_attn = attn[:, :, -1, :]   # [B, nh, T] — last timestep attending to all

        context = torch.matmul(attn, V)                    # [B, nh, T, hd]
        context = context.transpose(1, 2).contiguous().view(B, T, H)
        context = self.out_proj(context)                   # [B, T, H]

        # Weighted sum using last-timestep attention
        weights_avg = last_attn.mean(dim=1)                # [B, T]
        context_vec = (context * weights_avg.unsqueeze(-1)).sum(dim=1)  # [B, H]

        return context_vec, weights_avg


class BiLSTMSentimentModel(nn.Module):
    """
    Bidirectional LSTM + multi-head attention for stock price prediction.

    Outputs:
        direction_logits: [batch, 3]    — bearish / neutral / bullish
        price_delta:      [batch, 1]    — predicted % change (regression)
        attn_weights:     [batch, seq]  — interpretable attention over timesteps
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.3,
        num_attention_heads: int = 4,
        fc_dim: int = 128,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size

        # ── Feature projection ──────────────────────────────────────────────
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )

        # ── BiLSTM stack ────────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_size * 2   # bidirectional

        # ── Attention ────────────────────────────────────────────────────────
        self.attention = MultiHeadTemporalAttention(
            hidden_size=lstm_out_dim,
            num_heads=num_attention_heads,
            dropout=dropout,
        )

        # ── Output heads ─────────────────────────────────────────────────────
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(lstm_out_dim)

        # Direction classifier (bearish=0 / neutral=1 / bullish=2)
        self.direction_head = nn.Sequential(
            nn.Linear(lstm_out_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, 3),
        )

        # Price delta regressor — predicts % change from last close
        self.delta_head = nn.Sequential(
            nn.Linear(lstm_out_dim, fc_dim // 2),
            nn.GELU(),
            nn.Linear(fc_dim // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal LSTM init + Xavier for linear layers."""
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)
                # Set forget gate bias to 1 (helps with vanishing gradient)
                n = param.size(0)
                param.data[n // 4: n // 2].fill_(1)

        for module in [self.direction_head, self.delta_head, self.input_proj]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: [batch, seq_len, n_features]
        Returns:
            direction_logits: [batch, 3]
            price_delta:      [batch, 1]
            attn_weights:     [batch, seq_len]
        """
        # Project input features
        x = self.input_proj(x)                              # [B, T, H]

        # BiLSTM
        lstm_out, _ = self.lstm(x)                          # [B, T, H*2]
        lstm_out = self.layer_norm(lstm_out)

        # Attention
        context, attn_weights = self.attention(lstm_out)    # [B, H*2], [B, T]
        context = self.dropout(context)

        # Heads
        direction_logits = self.direction_head(context)     # [B, 3]
        price_delta = self.delta_head(context)              # [B, 1]

        return direction_logits, price_delta, attn_weights

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
# Alias for backward compatibility
BiLSTMAttention = BiLSTMSentimentModel
