"""Model registry for seq2seq summarization."""

from src.models.rnn import RNNSummarizer
from src.models.transformer import TransformerSummarizer

__all__ = ["RNNSummarizer", "TransformerSummarizer"]
