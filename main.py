"""CLI entry point: data preparation (training/eval stubs come later)."""

from __future__ import annotations

import argparse

from config import Config
from src.data import prepare_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RNN vs Transformer summarization on CNN/DailyMail")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-data", help="Load CNN/DailyMail, build vocab, create DataLoaders")
    prep.add_argument("--train-split", default=None, help='HF split, e.g. train[:10%%]')
    prep.add_argument("--val-split", default=None, help='HF split, e.g. validation[:1%%]')
    prep.add_argument("--test-split", default=None, help='HF split, e.g. test[:1%%]')

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    if args.train_split:
        cfg.train_split = args.train_split
    if getattr(args, "val_split", None):
        cfg.val_split = args.val_split
    if getattr(args, "test_split", None):
        cfg.test_split = args.test_split
    return cfg


def main() -> None:
    args = parse_args()
    cfg = build_config(args)

    if args.command == "prepare-data":
        vocab, train_loader, val_loader, test_loader = prepare_data(cfg)
        batch = next(iter(train_loader))
        print(f"Vocab size: {len(vocab)}")
        print(f"Train batches: {len(train_loader)}  val: {len(val_loader)}  test: {len(test_loader)}")
        print(f"Sample batch — src: {batch['src'].shape}  tgt: {batch['tgt'].shape}")


if __name__ == "__main__":
    main()
