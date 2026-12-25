"""Command-line entry point:  python train.py --config configs/config.yaml [--set key=value ...]"""
from __future__ import annotations

import argparse
import ast

from src.training import load_config, train


def parse_overrides(items: list[str]) -> dict:
    """Turn ``["lr=3e-5", "freeze=embeddings"]`` into a dict with python-typed values."""
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune on English XNLI, evaluate zero-shot on other languages.")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config entries")
    args = ap.parse_args()
    train(load_config(args.config, parse_overrides(args.set)))


if __name__ == "__main__":
    main()
