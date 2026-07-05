"""Vanilla RNN encoder-decoder (no attention). Context = final encoder hidden state."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from config import Config


class RNNSummarizer(nn.Module):
    """Seq2seq summarizer: encoder RNN compresses source; decoder RNN generates summary."""

    def __init__(self, cfg: Config, vocab_size: int, pad_idx: int) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.eos_idx = 2  # matches src/vocab.py SPECIAL_TOKENS order

        self.embedding = nn.Embedding(vocab_size, cfg.rnn_embed_dim, padding_idx=pad_idx)
        self.encoder = nn.RNN(
            cfg.rnn_embed_dim,
            cfg.rnn_hidden_dim,
            num_layers=cfg.rnn_num_layers,
            batch_first=True,
            dropout=cfg.rnn_dropout if cfg.rnn_num_layers > 1 else 0.0,
        )
        self.decoder = nn.RNN(
            cfg.rnn_embed_dim,
            cfg.rnn_hidden_dim,
            num_layers=cfg.rnn_num_layers,
            batch_first=True,
            dropout=cfg.rnn_dropout if cfg.rnn_num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.rnn_dropout)
        self.fc = nn.Linear(cfg.rnn_hidden_dim, vocab_size)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """Teacher-forced training step. Returns logits for tgt[:, 1:]."""
        _, hidden = self._encode(src)
        tgt_input = tgt[:, :-1]
        embedded = self.dropout(self.embedding(tgt_input))
        outputs, _ = self.decoder(embedded, hidden)
        return self.fc(outputs)

    def _encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(src))
        return self.encoder(embedded)

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        sos_idx: int,
        eos_idx: int,
        max_len: int,
    ) -> torch.Tensor:
        """Greedy decode from a batch of source sequences."""
        _, hidden = self._encode(src)
        batch_size = src.size(0)
        device = src.device

        token = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=device)
        generated: list[torch.Tensor] = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len):
            embedded = self.dropout(self.embedding(token))
            output, hidden = self.decoder(embedded, hidden)
            next_token = self.fc(output[:, -1, :]).argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            finished |= next_token.squeeze(1).eq(eos_idx)
            if finished.all():
                break
            token = next_token

        return torch.cat(generated, dim=1)
