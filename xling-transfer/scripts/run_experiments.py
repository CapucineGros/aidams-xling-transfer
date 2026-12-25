"""Run the whole experiment suite sequentially; finished runs (metrics.json present) are skipped.

Groups (see the report, section 5):
  main      XLM-R and mBERT, 3 seeds each          (baseline comparison + significance)
  size      training-set size ablation (XLM-R)
  freeze    freezing embeddings / lower layers (XLM-R)
  source    train on another source language (translate-train data), test on all 15
  tune / tune-mbert  learning-rate grids on the English dev set (10k examples)

Usage: python scripts/run_experiments.py [group ...]      (default: everything)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training import ROOT, load_config, train  # noqa: E402

BASE = ROOT / "configs" / "config.yaml"
XLMR, MBERT = "xlm-roberta-base", "bert-base-multilingual-cased"


def best_lr(prefix: str, default: float) -> float:
    """Learning rate with the best English-dev accuracy in results/tuning/<prefix>-lr*/ (else ``default``)."""
    best = [(json.loads(p.read_text())["best_dev_en_acc"], json.loads((p.parent / "config.json").read_text())["lr"])
            for p in (ROOT / "results" / "tuning").glob(f"{prefix}-lr*/metrics.json")]
    return max(best)[1] if best else default


def runs(group: str) -> list[dict]:
    """Config overrides for each run of ``group``."""
    if group == "main":
        lr = best_lr("tune-mbert", 3e-5)
        return ([dict(name="xlmr-main", save_checkpoint=True)] + [dict(name=f"xlmr-seed{s}", seed=s) for s in (43, 44)] +
                [dict(name=f"mbert-seed{s}", seed=s, model_name=MBERT, lr=lr) for s in (42, 43, 44)])
    if group == "size":
        return [dict(name=f"xlmr-size{n}", train_size=n, save_checkpoint=False) for n in (2000, 5000, 50000)]
    if group == "freeze":
        return [dict(name="xlmr-freeze-emb", freeze="embeddings"), dict(name="xlmr-freeze-l6", freeze="layers:6")]
    if group == "source":
        return [dict(name=f"xlmr-src-{l}", train_lang=l) for l in ("de", "ru", "zh", "ar", "sw")]
    if group == "tune":
        return [dict(name=f"tune-lr{lr}", lr=lr, train_size=10000, eval_langs=["en"], eval_split="validation",
                     out_dir="results/tuning") for lr in (1e-5, 2e-5, 3e-5, 5e-5)]
    if group == "tune-mbert":
        return [dict(name=f"tune-mbert-lr{lr}", lr=lr, model_name=MBERT, train_size=10000, eval_langs=["en"],
                     eval_split="validation", out_dir="results/tuning") for lr in (2e-5, 3e-5, 5e-5)]
    raise SystemExit(f"unknown group {group}")


def main() -> None:
    groups = sys.argv[1:] or ["main", "size", "freeze", "source"]
    for g in groups:
        for over in runs(g):
            over.setdefault("save_checkpoint", False)
            cfg = load_config(BASE, over)
            if (ROOT / cfg["out_dir"] / cfg["name"] / "metrics.json").exists():
                print("skip", cfg["name"]); continue
            train(cfg)


if __name__ == "__main__":
    main()
