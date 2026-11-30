"""LSTM model definition matching the published pretrained checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(slots=True)
class LSTMConfig:
    """Configuration used by the published three-layer LSTM checkpoint."""

    vocab_size: int = 4096
    d_model: int = 512
    hidden_size: int = 512
    num_layers: int = 3
    dropout: float = 0.2
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.tie_weights and self.hidden_size != self.d_model:
            raise ValueError(
                "Tied weights require hidden_size == d_model, "
                f"got {self.hidden_size} != {self.d_model}."
            )


class LSTMLanguageModel(nn.Module):
    """Autoregressive next-token language model over REMI music tokens.

    The module names and tensor layout match the upstream checkpoint:
    embedding, dropout, lstm and head.
    """

    def __init__(self, cfg: LSTMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.lstm = nn.LSTM(
            input_size=cfg.d_model,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size)
        if cfg.tie_weights:
            self.head.weight = self.embedding.weight

    def forward(
        self,
        tokens: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        embedded = self.dropout(self.embedding(tokens))
        hidden, state = self.lstm(embedded, state)
        logits = self.head(self.dropout(hidden))
        return logits, state


def build_lstm(config: LSTMConfig) -> LSTMLanguageModel:
    """Construct the architecture before loading the published weights."""
    return LSTMLanguageModel(config)
