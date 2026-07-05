"""Standard encoder-decoder Transformer for abstractive summarization."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from config import Config


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (batch-first)."""

    def __init__(self, d_model: int, dropout: float, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerSummarizer(nn.Module):
    """Seq2seq Transformer with shared embeddings and positional encoding."""

    def __init__(self, cfg: Config, vocab_size: int, pad_idx: int) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = cfg.d_model

        self.embedding = nn.Embedding(vocab_size, cfg.d_model, padding_idx=pad_idx)
        self.pos_encoder = PositionalEncoding(cfg.d_model, cfg.transformer_dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.transformer_dropout,
            batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.transformer_dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_encoder_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=cfg.num_decoder_layers)
        self.fc = nn.Linear(cfg.d_model, vocab_size)

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.pos_encoder(self.embedding(tokens) * math.sqrt(self.d_model))

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """Teacher-forced training step. Returns logits for tgt[:, 1:]."""
        tgt_input = tgt[:, :-1]
        src_pad_mask = src.eq(self.pad_idx)
        tgt_pad_mask = tgt_input.eq(self.pad_idx)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_input.size(1), device=src.device)

        memory = self.encoder(self._embed(src), src_key_padding_mask=src_pad_mask)
        decoded = self.decoder(
            self._embed(tgt_input),
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.fc(decoded)

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        sos_idx: int,
        eos_idx: int,
        max_len: int,
    ) -> torch.Tensor:
        """Greedy decode from a batch of source sequences."""
        src_pad_mask = src.eq(self.pad_idx)
        memory = self.encoder(self._embed(src), src_key_padding_mask=src_pad_mask)

        batch_size = src.size(0)
        device = src.device
        tokens = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len):
            tgt_len = tokens.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len, device=device)
            decoded = self.decoder(
                self._embed(tokens),
                memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_pad_mask,
            )
            next_token = self.fc(decoded[:, -1, :]).argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)
            finished |= next_token.squeeze(1).eq(eos_idx)
            if finished.all():
                break

        return tokens[:, 1:]
