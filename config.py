"""Central hyperparameters and dataset splits for fair RNN vs Transformer comparison."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # Dataset (Hugging Face cnn_dailymail v3.0.0)
    # Wrting: Why choose this summary dataset: 10% around 28,000 articles, balanced choice for traning purposes
    dataset_name: str = "abisee/cnn_dailymail"
    dataset_version: str = "3.0.0"
    train_split: str = "train[:1%]"  # TODO:local quick debug: 1%; final: train[:10%]
    val_split: str = "validation[:1%]"
    test_split: str = "test[:1%]"
    src_field: str = "article"
    tgt_field: str = "highlights"

    # Sequence limits
    max_src_len: int = 400
    max_tgt_len: int = 100
    min_freq: int = 2
    max_vocab_size: int = 30000

    # Training
    batch_size: int = 8 # TODO:local 8, Colab A100 will change to 32
    epochs: int = 5 # TODO:local quick debug: 5; final: 10 in Colab
    lr: float = 1e-3
    clip_grad: float = 1.0
    seed: int = 42

    # Vanilla RNN encoder-decoder (no attention; context = final encoder hidden state)
    rnn_embed_dim: int = 256
    rnn_hidden_dim: int = 256
    rnn_num_layers: int = 1
    rnn_dropout: float = 0.3

    # Transformer encoder-decoder
    d_model: int = 256
    nhead: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 512
    transformer_dropout: float = 0.1

    # Paths
    output_dir: Path = Path("outputs")
    device: str = "cuda"  # falls back to cpu in train.py if unavailable

    def checkpoint_path(self, model_type: str) -> Path:
        return self.output_dir / model_type / "best.pt"

    def comparison_path(self) -> Path:
        return self.output_dir / "comparison.json"
