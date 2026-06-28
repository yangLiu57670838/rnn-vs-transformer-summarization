# RNN vs Transformer Summarization

Compare seq2seq summarization on [CNN/DailyMail](https://huggingface.co/datasets/cnn_dailymail) (Hugging Face) to demonstrate that **Transformers outperform RNNs** on ROUGE metrics.

# Project Instructions
## Documentation
Always read:
- PRD.md

## Project goal

Train two models on the same data with matched capacity:

| Model | Architecture |
|-------|-------------|
| **RNN** | Vanilla RNN encoder + RNN decoder (no attention; final hidden state as context) |
| **Transformer** | Standard encoder-decoder Transformer with multi-head self-attention |

Evaluate with ROUGE-1, ROUGE-2, and ROUGE-L on held-out test articles.

## Current status

**Implemented:** data preparation only (`config.py`, `src/vocab.py`, `src/data.py`).

**Not yet implemented:** models, training loop, ROUGE evaluation, comparison CLI.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Commands (data prep)

```bash
# Load CNN/DailyMail, build vocab, print batch shapes (debug: 1% splits)
python main.py prepare-data

# Larger train slice for final runs
python main.py prepare-data --train-split "train[:10%]"
```

## Layout

```
config.py              # hyperparameters and dataset splits
main.py                # CLI entry point (prepare-data only for now)
requirements.txt       # torch, datasets
src/
  __init__.py
  data.py              # load cnn_dailymail, build DataLoaders  ✓
  vocab.py             # word-level vocabulary                 ✓
  metrics.py           # ROUGE scoring                         (stub)
  train.py             # training loop, checkpointing          (stub)
  evaluate.py          # generation + comparison table         (stub)
  models/
    __init__.py
    rnn.py             # vanilla RNN seq2seq (no attention)    (stub)
    transformer.py     # Transformer seq2seq                   (stub)
outputs/               # checkpoints and comparison.json (created at train time)
  rnn/best.pt
  transformer/best.pt
  comparison.json
```

## Dataset

- **Source**: `load_dataset("abisee/cnn_dailymail", "3.0.0")`
- **Input**: `article` (news paragraph)
- **Target**: `highlights` (abstractive summary)
- **Why CNN/DailyMail**: widely used summarization benchmark; article/summary pairs are clean and well-sized for seq2seq training (~300k train examples at full scale)

## Data pipeline

1. `load_cnn_dailymail(cfg)` — download train/val/test splits from Hugging Face
2. `build_vocab(cfg, train_rows)` — shared word vocab from articles + highlights
3. `make_dataloader(...)` — `SummarizationDataset` + padded batch collate
4. `prepare_data(cfg)` — returns `(vocab, train_loader, val_loader, test_loader)`

## Config defaults

| Setting | Debug | Final |
|---------|-------|-------|
| `train_split` | `train[:1%]` | `train[:10%]` |
| `val_split` | `validation[:1%]` | `validation[:10%]` |
| `test_split` | `test[:1%]` | `test` |
| `epochs` | 5 | 10 |
| `max_src_len` | 400 | 400 |
| `max_tgt_len` | 100 | 100 |

## Expected outcome

Transformer should achieve higher ROUGE scores because self-attention captures long-range dependencies in articles better than a vanilla RNN that compresses the source into a single fixed-size context vector, especially on longer CNN/DailyMail articles.

## Conventions

- Use `config.py` for all hyperparameters; avoid magic numbers in model code.
- RNN baseline: `nn.RNN` encoder-decoder only — no LSTM/GRU, no attention; decoder context is the encoder's final hidden state.
- Keep RNN and Transformer training loops shared in `src/train.py` for fair comparison.
- Save checkpoints to `outputs/<model_type>/best.pt`; evaluation reads from there.
- Do not commit `outputs/` or `.pt` files.

## Next steps (not implemented)

1. Implement `src/models/rnn.py` and `src/models/transformer.py`
2. Implement shared training in `src/train.py`
3. Add ROUGE in `src/metrics.py` and evaluation in `src/evaluate.py`
4. Extend `main.py` with `train`, `eval`, `compare`, `run-all`
