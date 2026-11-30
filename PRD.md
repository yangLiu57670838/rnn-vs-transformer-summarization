# Product Requirements Document — RNN vs Transformer Summarization

## 1. Overview

Build a **production-ready, reproducible** pipeline that trains two seq2seq summarizers on [CNN/DailyMail](https://huggingface.co/datasets/cnn_dailymail) (Hugging Face), compares them on standard metrics, and produces a **written article plus plots** that explain why the Transformer outperforms a vanilla RNN.

| Model | Architecture |
|-------|-------------|
| **RNN** | Vanilla `nn.RNN` encoder-decoder — **no attention**; decoder context = final encoder hidden state |
| **Transformer** | Standard encoder-decoder Transformer with multi-head self-attention |

**Task:** `article` → abstractive `highlights` (news summarization).

**Dataset:** `load_dataset("abisee/cnn_dailymail", "3.0.0")`

---

## 2. Goals

1. Ship incremental, testable code — each phase works end-to-end on a **small test split** before scaling up.
2. Train both models with **matched capacity** and **identical training conditions** (same vocab, splits, batch size, epochs, seed).
3. Evaluate and **compare every relevant metric** side by side.
4. Generate **publication-quality plots** that visualize the performance gap.
5. Publish an **article** (blog post / report) that uses the numbers and figures to argue why Transformers are better for this task.

---

## 3. Success criteria

| Criterion | Target |
|-----------|--------|
| Reproducibility | Fixed seed; all hyperparameters in `config.py`; one-command pipeline |
| Fair comparison | Same data, vocab, training budget, and evaluation set for both models |
| Metric coverage | ROUGE-1/2/L + training curves + inference stats (see §6) |
| Visual evidence | ≥ 6 plots saved under `outputs/plots/` |
| Written deliverable | Article draft in `docs/article.md` with embedded figure references |
| Primary hypothesis | Transformer beats vanilla RNN on ROUGE-L on held-out test set |

---

## 4. Phased delivery plan

### Phase 0 — Data preparation ✅ (done)

**Scope:** Load CNN/DailyMail, build shared vocabulary, create PyTorch DataLoaders.

| Item | File | Status |
|------|------|--------|
| Hyperparameters & splits | `config.py` | ✅ |
| Tokenization & vocab | `src/vocab.py` | ✅ |
| HF load + DataLoaders | `src/data.py` | ✅ |
| CLI smoke test | `main.py prepare-data` | ✅ |

**Exit criteria:**
- `python main.py prepare-data` prints vocab size and batch shapes without error.
- Debug split: `train[:1%]`, `validation[:1%]`, `test[:1%]`.

---

### Phase 1 — Test-data training pipeline (production skeleton)

**Goal:** End-to-end train → checkpoint → generate on **test split only** (fast iteration).

| Item | File | Status |
|------|------|--------|
| Vanilla RNN model | `src/models/rnn.py` | ✅ `RNNSummarizer`: encoder RNN → context vector → decoder RNN |
| Transformer model | `src/models/transformer.py` | ✅ `TransformerSummarizer`: encoder-decoder with positional encoding |
| Shared training loop | `src/train.py` | 🔲 `build_model()`, `train_model()`, checkpointing to `outputs/<model>/best.pt` |
| CLI commands | `main.py` | 🔲 `train --model rnn\|transformer`, `run-all` (train both) |

**Training rules:**
- Teacher forcing during training; greedy decoding at eval.
- Best checkpoint selected by **validation loss**.
- Log per-epoch `train_loss`, `val_loss` to `outputs/<model>/history.json`.

**Exit criteria:**
- `python main.py train --model rnn` completes on 1% data.
- `python main.py train --model transformer` completes on 1% data.
- Both checkpoints load and produce non-empty summaries on a test batch.

---

### Phase 2 — Full metrics & comparison

**Goal:** Measure and persist **all** performance metrics for both models on the test set.

| Item | File | Deliverable |
|------|------|-------------|
| ROUGE scoring | `src/metrics.py` | ROUGE-1, ROUGE-2, ROUGE-L (F1, mean over test set) |
| Generation + eval | `src/evaluate.py` | `evaluate_checkpoint()`, `compare_models()` |
| Extended metrics | `src/metrics.py` | BLEU, summary length stats, inference time per sample |
| Comparison output | `outputs/comparison.json` | Side-by-side metric table |
| Sample predictions | `outputs/samples.jsonl` | Article, reference, RNN pred, Transformer pred (N examples) |
| CLI | `main.py` | `eval`, `compare` |

**Metrics to compare (full list):**

| Category | Metric | Notes |
|----------|--------|-------|
| Quality | ROUGE-1 F1 | Unigram overlap |
| Quality | ROUGE-2 F1 | Bigram overlap |
| Quality | ROUGE-L F1 | Longest common subsequence |
| Quality | BLEU | Optional n-gram precision |
| Training | Final train / val loss | From `history.json` |
| Training | Epochs to best val loss | Convergence speed |
| Generation | Mean output length (tokens) | Detect truncation / repetition |
| Generation | `<unk>` rate | Vocabulary coverage |
| Efficiency | Inference time (ms / sample) | Same hardware, same batch size |
| Efficiency | Parameters | Model size fairness check |
| Qualitative | N example triplets | Human-readable in `samples.jsonl` |

**Exit criteria:**
- `python main.py compare` writes `outputs/comparison.json` with all metrics populated.
- Transformer ROUGE-L ≥ RNN ROUGE-L on 1% debug run (directionally correct; full run confirms).

---

### Phase 3 — Plots & visual analysis

**Goal:** Generate figures that make the Transformer advantage obvious at a glance.

| Plot | Filename | Purpose |
|------|----------|---------|
| ROUGE bar chart | `rouge_comparison.png` | Side-by-side RNN vs Transformer (1/2/L) |
| Training loss curves | `loss_curves.png` | Train + val loss per epoch, both models |
| ROUGE vs epoch | `rouge_vs_epoch.png` | Validation ROUGE over training (if logged) |
| Inference latency | `inference_time.png` | ms/sample bar chart |
| Summary length distribution | `summary_length.png` | Histogram of generated summary lengths |
| Example comparison | `qualitative_examples.png` | 2–3 article → pred vs reference panels |
| Metric radar (optional) | `metric_radar.png` | Normalized multi-metric overview |

**Implementation:**
- New module: `src/plotting.py` (matplotlib / seaborn).
- CLI: `python main.py plot` → writes all figures to `outputs/plots/`.
- Add `matplotlib`, `seaborn` to `requirements.txt`.

**Exit criteria:**
- All plots render from saved `comparison.json` + `history.json` without re-training.
- Figures are labeled, titled, and saved at ≥ 150 DPI.

---

### Phase 4 — Scale-up run (final experiment)

**Goal:** Re-run on the **final data slice** for publishable numbers.

| Setting | Debug (Phases 1–3) | Final |
|---------|-------------------|-------|
| `train_split` | `train[:1%]` | `train[:10%]` (~28k articles) |
| `val_split` | `validation[:1%]` | `validation[:10%]` |
| `test_split` | `test[:1%]` | `test` (full) |
| `epochs` | 5 | 10 |

**Command:**
```bash
python main.py run-all --train-split "train[:10%]" --epochs 10
python main.py compare
python main.py plot
```

**Exit criteria:**
- Full comparison JSON and plots reflect final-run metrics.
- Results are reproducible from a clean `outputs/` directory.

---

### Phase 5 — Article & narrative

**Goal:** Write a clear, evidence-backed article explaining **why** the Transformer wins.

**Deliverable:** `docs/article.md` (or `docs/article.ipynb`)

**Suggested outline:**

1. **Introduction** — summarization problem, CNN/DailyMail, why compare RNN vs Transformer
2. **Experimental setup** — fair comparison design, model sizes, hyperparameters (table from `config.py`)
3. **Results** — embed plots from `outputs/plots/`; reference `comparison.json` numbers
4. **Analysis — why Transformer is better**
   - Long-range dependencies: self-attention vs single context vector bottleneck
   - Parallelizable training vs sequential RNN encoding
   - ROUGE breakdown: where Transformer gains are largest (ROUGE-2 vs ROUGE-1)
   - Qualitative examples from `samples.jsonl`
5. **Limitations** — word-level vocab, greedy decoding, compute budget
6. **Conclusion** — recap metric wins + when an RNN might still suffice
7. **AI acknowledgment** — short disclosure of any generative-AI use (see rules below)

### AI acknowledgment rules (required for final report)

Include a short **AI use** statement in the article (or a dedicated subsection / appendix). Check application or venue instructions first — some require declaring any AI use in research proposals and writing samples.

#### 1. Spelling and grammar (optional but recommended)

Most journal policies do not require disclosing basic spelling or grammar checks. For a PhD application or similar materials, still add one short sentence: it shows integrity and reduces risk if an AI-text detector flags the writing.

**Example:**
> Generative AI (ChatGPT) was used only for spelling and grammar correction. All ideas, analysis, and text are the author's own.

#### 2. AI-generated images and figures — avoid

| Figure type | Recommendation |
|-------------|---------------|
| Results and data plots (charts, tables, metrics) | ❌ Never AI-generated. Must come from code and data (matplotlib / seaborn via `src/plotting.py`). Research integrity issue. |
| Architecture or method diagrams (pipeline, system design) | ✅ Draw yourself in draw.io, Excalidraw, TikZ, or Mermaid. AI help writing Mermaid/TikZ code is fine; you design the content. |
| Decorative or illustrative images | ❌ Skip. Unprofessional in academic writing. |

If an AI image is used anyway: label it clearly in the caption ("Generated with …") and mention it in the AI statement.

#### 3. AI-assisted coding (vibe coding) — disclose and present well

Using AI to write code is part of the research process — declare it. In AI/agents work, clear disclosure and verification are a strength:

- Say what was yours vs the AI: e.g. "I designed the architecture and evaluation; implementation was AI-assisted."
- Say how you checked it: tests, manual review, reproducible results.
- Share the code on GitHub with a README and `requirements.txt` so reviewers can verify it works.
- ⚠️ Understand every part — interviewers will ask why X was implemented a certain way, or what happens if…. Inability to explain your own code is the real risk, not the AI use.
- Reflecting on where AI coding helped and where it failed is itself useful research content.

**Example:**
> Code was developed with AI assistance (Claude Code / GitHub Copilot). The author designed the system architecture, experiments, and evaluation; all generated code was reviewed, tested, and validated by the author. Source code is available at [GitHub URL].

**Exit criteria:**
- Article references every plot in Phase 3.
- Every claim is backed by a number or figure from `outputs/`.
- Includes at least 2 side-by-side qualitative examples.
- Includes an AI acknowledgment covering spelling/grammar (if used), figures (none AI-generated for results), and any AI-assisted coding.

---

## 5. Repository layout (target state)

```
config.py
main.py                      # prepare-data | train | eval | compare | run-all | plot
requirements.txt
PRD.md                       # this document
CLAUDE.md
docs/
  article.md                 # Phase 5 deliverable
src/
  data.py                    # ✅
  vocab.py                   # ✅
  metrics.py                 # Phase 2
  train.py                   # Phase 1
  evaluate.py                # Phase 2
  plotting.py                # Phase 3
  models/
    rnn.py                   # ✅ vanilla RNN, no attention
    transformer.py           # ✅ encoder-decoder Transformer
outputs/                     # gitignored
  rnn/
    best.pt
    history.json
  transformer/
    best.pt
    history.json
  comparison.json
  samples.jsonl
  plots/
    rouge_comparison.png
    loss_curves.png
    ...
```

---

## 6. CLI reference (target)

```bash
# Phase 0
python main.py prepare-data

# Phase 1
python main.py train --model rnn
python main.py train --model transformer
python main.py run-all                              # train both

# Phase 2
python main.py eval --model rnn
python main.py eval --model transformer
python main.py compare

# Phase 3
python main.py plot

# Phase 4 — final experiment
python main.py run-all --train-split "train[:10%]" --epochs 10
python main.py compare && python main.py plot
```

---

## 7. Non-goals (out of scope)

- Pre-trained models (BART, T5, GPT) — from-scratch comparison only
- Beam search decoding — greedy decode for simplicity and speed
- Subword (BPE/SentencePiece) tokenization — word-level vocab for now
- LSTM, GRU, or attention-augmented RNN — vanilla RNN baseline by design
- Deployment / API serving
- Human evaluation study (ROUGE + qualitative examples only)

---

## 8. Risks & mitigations

| Risk | Mitigation |
|------|------------|
| RNN fails to learn on long articles | Expected — supports the article thesis; log loss curves |
| Training too slow on CPU | Use 1% debug splits for dev; document hardware used |
| Transformer doesn't win on tiny 1% run | Scale to 10% in Phase 4 before drawing conclusions |
| Unfair capacity mismatch | Document param counts; tune `d_model` / `rnn_hidden_dim` in `config.py` |
| OOM on long sequences | `max_src_len=400`, `max_tgt_len=100` caps already in config |

---

## 9. Current status

| Phase | Status |
|-------|--------|
| Phase 0 — Data prep | ✅ Complete |
| Phase 1 — Models & training | 🟡 In progress (models ✅; train loop & CLI pending) |
| Phase 2 — Metrics & comparison | 🔲 Not started |
| Phase 3 — Plots | 🔲 Not started |
| Phase 4 — Final scale-up run | 🔲 Not started |
| Phase 5 — Article | 🔲 Not started |

**Next action:** Wire `src/train.py` (`build_model()`, `train_model()`, checkpointing) and add `main.py train` / `run-all` CLI commands.
