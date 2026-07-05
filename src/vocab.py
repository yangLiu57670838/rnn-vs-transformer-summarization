"""Word-level vocabulary for seq2seq summarization."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable


PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, SOS, EOS, UNK]

# TODO: consider clean data a bit more after training
def tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return re.findall(r"\w+|[.!?]", text.lower())

class Vocab:
    """Bidirectional word ↔ index mapping with frequency filtering."""

    def __init__(self, min_freq: int = 2, max_size: int = 30000) -> None:
        # only tokenize not rarely used words, rarely words will be replaced by <unk>
        self.min_freq = min_freq
        # limit the size of the vocabulary to avoid memory issues
        self.max_size = max_size
        # store two ways mapping between words and indices separately can keep both encode and decode O(1)
        self.itos: list[str] = list(SPECIAL_TOKENS)
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    @property
    def pad_idx(self) -> int:
        return 0

    @property
    def sos_idx(self) -> int:
        return 1

    @property
    def eos_idx(self) -> int:
        return 2

    @property
    def unk_idx(self) -> int:
        return 3

    def __len__(self) -> int:
        return len(self.itos)

    def build(self, texts: Iterable[str]) -> None:
        """Build vocabulary from an iterable of raw strings."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))

        for word, freq in counter.most_common():
            if freq < self.min_freq:
                break
            if len(self.itos) >= self.max_size:
                break
            if word not in self.stoi:
                self.stoi[word] = len(self.itos)
                self.itos.append(word)

    def encode(self, text: str, max_len: int | None = None, add_sos_eos: bool = False) -> list[int]:
        """Convert text to token indices, optionally truncated/padded."""
        ids = [self.stoi.get(w, self.unk_idx) for w in tokenize(text)]
        if add_sos_eos:
            ids = [self.sos_idx] + ids + [self.eos_idx]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """Convert token indices back to a space-separated string."""
        special = set(SPECIAL_TOKENS) if skip_special else set()
        tokens = [self.itos[i] for i in ids if i < len(self.itos) and self.itos[i] not in special]
        return " ".join(tokens)
