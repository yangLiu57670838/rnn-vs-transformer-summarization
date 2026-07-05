"""Load CNN/DailyMail from Hugging Face and build PyTorch DataLoaders."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.vocab import Vocab

if TYPE_CHECKING:
    from config import Config


class SummarizationDataset(Dataset):
    """PyTorch dataset of (source_ids, target_ids) integer pairs."""

    def __init__(
        self,
        rows: list[dict],
        vocab: Vocab,
        src_field: str,
        tgt_field: str,
        max_src_len: int,
        max_tgt_len: int,
    ) -> None:
        self.rows = rows
        self.vocab = vocab
        self.src_field = src_field
        self.tgt_field = tgt_field
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        row = self.rows[idx]
        src = self.vocab.encode(row[self.src_field], max_len=self.max_src_len)
        tgt = self.vocab.encode(row[self.tgt_field], max_len=self.max_tgt_len, add_sos_eos=True)
        return src, tgt


def collate_batch(batch: list[tuple[list[int], list[int]]], pad_idx: int) -> dict[str, torch.Tensor]:
    """Pad variable-length sequences into a batch tensor dict."""
    srcs, tgts = zip(*batch)
    src_tensor = pad_sequence([torch.tensor(s) for s in srcs], batch_first=True, padding_value=pad_idx)
    tgt_tensor = pad_sequence([torch.tensor(t) for t in tgts], batch_first=True, padding_value=pad_idx)
    return {"src": src_tensor, "tgt": tgt_tensor}

# hugging face split train/validate/test datasets separately
def load_cnn_dailymail(cfg: Config) -> tuple[list[dict], list[dict], list[dict]]:
    """Download and return train/val/test splits from Hugging Face."""
    train_data = load_dataset(cfg.dataset_name, cfg.dataset_version, split=cfg.train_split)
    val_data = load_dataset(cfg.dataset_name, cfg.dataset_version, split=cfg.val_split)
    test_data = load_dataset(cfg.dataset_name, cfg.dataset_version, split=cfg.test_split)
    return list(train_data), list(val_data), list(test_data)

def build_vocab(cfg: Config, train_rows: list[dict]) -> Vocab:
    """Build shared vocabulary from training articles and summaries."""
    vocab = Vocab(min_freq=cfg.min_freq, max_size=cfg.max_vocab_size)
    # both input and output labels need to be tokenized
    texts = [row[cfg.src_field] for row in train_rows] + [row[cfg.tgt_field] for row in train_rows]
    vocab.build(texts)
    return vocab

def make_dataloader(
    rows: list[dict],
    vocab: Vocab,
    cfg: Config,
    shuffle: bool = False,
) -> DataLoader:
    """Create a DataLoader for a split."""
    dataset = SummarizationDataset(
        rows=rows,
        vocab=vocab,
        src_field=cfg.src_field,
        tgt_field=cfg.tgt_field,
        max_src_len=cfg.max_src_len,
        max_tgt_len=cfg.max_tgt_len,
    )
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_batch(b, vocab.pad_idx), # add padding to make each batch of the same length
    )


def prepare_data(cfg: Config) -> tuple[Vocab, DataLoader, DataLoader, DataLoader]:
    """End-to-end: load splits, build vocab, return loaders."""
    train_rows, val_rows, test_rows = load_cnn_dailymail(cfg)
    # build tokenizer on training data only, to prevent data leakage
    vocab = build_vocab(cfg, train_rows)
    # create batch dataloader, only shuffle for training data
    train_loader = make_dataloader(train_rows, vocab, cfg, shuffle=True)
    val_loader = make_dataloader(val_rows, vocab, cfg, shuffle=False)
    test_loader = make_dataloader(test_rows, vocab, cfg, shuffle=False)
    return vocab, train_loader, val_loader, test_loader
