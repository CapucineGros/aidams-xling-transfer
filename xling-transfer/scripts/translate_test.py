"""Translate-test: machine-translate the target-language test set into English with
Marian (Helsinki-NLP/opus-mt-<lang>-en), then classify with the English-trained XLM-R.

Compared against direct zero-shot transfer in the report. Translations are cached in
data/processed/ so re-runs only redo the classification.

Usage: python scripts/translate_test.py [--langs de ru zh ar tr hi] [--checkpoint models/checkpoints/xlmr-main.pt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, MarianMTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.advanced import NLIEncoder  # noqa: E402
from models.utils import get_device  # noqa: E402
from src.evaluation import classification_metrics, predict_probs  # noqa: E402
from src.preprocessing import Example, load_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


# opus-mt repos only ship pytorch_model.bin on main; these open PRs by SFconvertbot add model.safetensors.
SAFETENSORS_PR = {"de": "refs/pr/6", "ru": "refs/pr/4", "zh": "refs/pr/12",
                  "ar": "refs/pr/8", "tr": "refs/pr/3", "hi": "refs/pr/2"}


@torch.no_grad()
def translate(texts: list[str], lang: str, device: torch.device, batch: int = 48) -> list[str]:
    """Greedy translation of ``texts`` to English, sorted by length for speed."""
    name = f"Helsinki-NLP/opus-mt-{lang}-en"
    rev = SAFETENSORS_PR.get(lang)  # official SFconvertbot PR; avoids unpickling legacy .bin weights
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    mt = MarianMTModel.from_pretrained(name, revision=rev, use_safetensors=True).to(device).eval()
    order = np.argsort([len(t) for t in texts])
    out = [""] * len(texts)
    for s in range(0, len(texts), batch):
        idx = order[s : s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        gen = mt.generate(**enc, num_beams=1, max_new_tokens=128)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = t
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="*", default=["de", "ru", "zh", "ar", "tr", "hi"])
    ap.add_argument("--checkpoint", default=str(ROOT / "models" / "checkpoints" / "xlmr-main.pt"))
    args = ap.parse_args()
    device = get_device()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(ck["model_name"])
    clf = NLIEncoder(ck["model_name"], pretrained=False)
    clf.load_state_dict(ck["state_dict"]); clf.to(device).eval()

    PROC.mkdir(exist_ok=True)
    per, preds = {}, {}
    for lang in args.langs:
        cache = PROC / f"{lang}_test_en.jsonl"
        ex = load_split(lang, "test")
        if cache.exists():
            tr = [json.loads(l) for l in cache.open(encoding="utf-8")]
        else:
            print("translating", lang, flush=True)
            prem = translate([e.premise for e in ex], lang, device)
            hyp = translate([e.hypothesis for e in ex], lang, device)
            tr = [{"id": e.id, "premise": p, "hypothesis": h, "label": e.label} for e, p, h in zip(ex, prem, hyp)]
            cache.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tr), encoding="utf-8")
        tex = [Example(t["id"], t["premise"], t["hypothesis"], t["label"]) for t in tr]
        p = predict_probs(clf, tok, tex, device, 128, ck.get("max_len", 128))
        gold = np.array([e.label for e in tex])
        per[lang] = classification_metrics(gold, p.argmax(1)); preds[lang] = p.astype(np.float16)
        print(lang, per[lang], flush=True)
    out = ROOT / "results" / "runs" / "translate-test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"name": "translate-test", "per_language": per,
                                                  "avg_acc": float(np.mean([v["acc"] for v in per.values()]))}, indent=2))
    np.savez_compressed(out / "preds.npz", **preds)


if __name__ == "__main__":
    main()
