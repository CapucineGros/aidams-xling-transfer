"""Train the non-neural baselines on English and evaluate zero-shot on 15 languages.

Writes results/runs/baseline-<name>/{metrics.json,preds.npz}. Run: python scripts/run_baselines.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.baseline import MajorityBaseline, OverlapBaseline, TfidfBaseline  # noqa: E402
from src.evaluation import classification_metrics  # noqa: E402
from src.preprocessing import ALL_LANGS, load_split  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "runs"


def main(train_size: int = 20000, seed: int = 42) -> None:
    train = load_split("en", "train", n=train_size, seed=seed)
    models = {"majority": MajorityBaseline(), "overlap-lr": OverlapBaseline(seed=seed), "tfidf-lr": TfidfBaseline(seed=seed)}
    for name, m in models.items():
        m.fit(train)
        per, preds = {}, {}
        for lang in ALL_LANGS:
            ex = load_split(lang, "test")
            pred = np.asarray(m.predict(ex))
            gold = np.array([e.label for e in ex])
            per[lang] = classification_metrics(gold, pred)
            p = np.zeros((len(ex), 3), np.float16); p[np.arange(len(ex)), pred] = 1
            preds[lang] = p
        d = OUT / f"baseline-{name}"
        d.mkdir(parents=True, exist_ok=True)
        res = {"name": f"baseline-{name}", "per_language": per, "avg_acc": float(np.mean([v["acc"] for v in per.values()]))}
        (d / "metrics.json").write_text(json.dumps(res, indent=2))
        np.savez_compressed(d / "preds.npz", **preds)
        print(f"{name:10s} en={per['en']['acc']:.3f} avg={res['avg_acc']:.3f}")


if __name__ == "__main__":
    main()
