"""Download XNLI (Conneau et al., 2018) from the Hugging Face Hub into data/raw/.

English training data is a stratified subsample (the full 393k pairs are not
needed for our compute budget); dev/test are downloaded in full for all 15 languages.

Usage:  python data/scripts/download_xnli.py [--train-size 100000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset

LANGS = ["en", "fr", "es", "de", "el", "bg", "ru", "tr", "ar", "vi", "th", "zh", "hi", "sw", "ur"]
RAW = Path(__file__).resolve().parents[1] / "raw"


def dump(rows: list[dict], path: Path) -> None:
    """Write a list of dicts as JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-size", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-langs", nargs="*", default=["de", "ru", "zh", "ar", "sw"],
                    help="languages whose machine-translated training pairs are also saved "
                         "(same example ids as the English subsample) for the source-language study")
    args = ap.parse_args()

    for lang in LANGS:
        ds = load_dataset("facebook/xnli", lang)
        for split in ("validation", "test"):
            rows = [{"id": i, **ex} for i, ex in enumerate(ds[split])]
            dump(rows, RAW / f"{lang}_{split}.jsonl")
        if lang == "en":
            train = ds["train"]
            rng = np.random.default_rng(args.seed)
            labels = np.array(train["label"])
            per_class = args.train_size // 3
            idx = np.concatenate([rng.choice(np.where(labels == c)[0], per_class, replace=False) for c in range(3)])
            rng.shuffle(idx)
            dump([{"id": int(i), **train[int(i)]} for i in idx], RAW / "en_train.jsonl")
        if lang in args.train_langs:
            ids = {json.loads(l)["id"] for l in (RAW / "en_train.jsonl").open(encoding="utf-8")}
            dump([{"id": i, **ex} for i, ex in enumerate(ds["train"]) if i in ids], RAW / f"{lang}_train.jsonl")
        print("done", lang)


if __name__ == "__main__":
    main()
