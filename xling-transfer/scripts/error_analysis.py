"""Categorise every test error of a run (default: XLM-R main) over all 15 languages.

XNLI test sets are parallel, so linguistic cues are read from the *English* version of the
same example. Two orthogonal views:
  1. linguistic category (rule-based, first matching rule wins - see RULES);
  2. error origin: "shared" (also wrong on the English pair) vs "transfer"
     (right in English, wrong in the target language).

Outputs results/error_analysis.md and results/errors.csv.

Usage: python scripts/error_analysis.py [--run xlmr-main]
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import ALL_LANGS, LABELS, LANG_INFO, load_split, word_tokens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NEG = {"not", "no", "never", "nobody", "nothing", "none", "neither", "nor", "cannot", "nowhere", "without", "t"}  # "t" = n't
QUANT = {"all", "every", "everyone", "everything", "always", "only", "some", "most", "many", "few", "any", "each", "both", "more", "less", "than", "least"}
NUMWORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "hundred", "thousand", "million", "first", "second", "third", "half", "twice"}
ANT = {("good", "bad"), ("big", "small"), ("old", "new"), ("high", "low"), ("up", "down"), ("increase", "decrease"), ("more", "less")}


def numbers(text: str) -> set[str]:
    """Digits and spelled-out number words found in ``text``."""
    return set(re.findall(r"\d+", text)) | {w for w in word_tokens(text) if w in NUMWORDS}


def categorise(prem: str, hyp: str) -> str:
    """Rule-based category of an English pair (first matching rule wins)."""
    p, h = word_tokens(prem), word_tokens(hyp)
    hs, ps = set(h), set(p)
    overlap = len(hs & ps) / max(len(hs), 1)
    if hs & NEG:
        return "negation in hypothesis"
    if numbers(hyp) and numbers(hyp) != numbers(prem):
        return "number / quantity mismatch"
    if hs & QUANT:
        return "quantifier / comparison"
    if overlap >= 0.75:
        return "high lexical overlap"
    if overlap < 0.3:
        return "low overlap (paraphrase / world knowledge)"
    if len(p) > 35:
        return "long premise (>35 words)"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="xlmr-main")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    z = np.load(ROOT / "results" / "runs" / args.run / "preds.npz")
    en = load_split("en", "test")
    en_pred = z["en"].astype(np.float32).argmax(1)
    cat_en = [categorise(e.premise, e.hypothesis) for e in en]

    rows, per_lang, cat_counts = [], defaultdict(Counter), Counter()
    confusion = Counter()
    for lang in ALL_LANGS:
        ex = load_split(lang, "test")
        pred = z[lang].astype(np.float32).argmax(1)
        for i, e in enumerate(ex):
            if pred[i] == e.label:
                continue
            origin = "shared" if en_pred[i] != e.label or lang == "en" else "transfer"
            rows.append(dict(lang=lang, idx=i, gold=LABELS[e.label], pred=LABELS[pred[i]], category=cat_en[i], origin=origin,
                             premise=e.premise, hypothesis=e.hypothesis, en_premise=en[i].premise, en_hypothesis=en[i].hypothesis))
            per_lang[lang][origin] += 1
            cat_counts[cat_en[i]] += 1
            confusion[(LABELS[e.label], LABELS[pred[i]])] += 1

    with (ROOT / "results" / "errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # error *rate* per category: errors / number of (language, example) pairs in that category
    n_pairs = Counter()
    for c in cat_en:
        n_pairs[c] += len(ALL_LANGS)
    total = len(rows)
    out = [f"# Error analysis of `{args.run}` ({total} errors over {len(ALL_LANGS)} languages x {len(en)} test pairs)\n"]
    out.append("## Linguistic category (rules applied to the English pair)\n")
    out.append("| category | errors | share of errors | error rate in category |\n|---|---|---|---|")
    for c, n in cat_counts.most_common():
        out.append(f"| {c} | {n} | {100*n/total:.1f}% | {100*n/n_pairs[c]:.1f}% |")
    out.append("\n## Gold -> predicted confusion (all errors)\n")
    out.append("| gold \\ predicted | " + " | ".join(LABELS) + " |\n|---|---|---|---|")
    for g in LABELS:
        out.append(f"| {g} | " + " | ".join(str(confusion[(g, p)]) if g != p else "-" for p in LABELS) + " |")
    out.append("\n## Origin: shared with English vs transfer-induced\n")
    out.append("| lang | errors | shared (also wrong in English) | transfer (right in English) | transfer share |\n|---|---|---|---|---|")
    for lang in ALL_LANGS:
        s, t = per_lang[lang]["shared"], per_lang[lang]["transfer"]
        out.append(f"| {lang} | {s+t} | {s} | {t} | {100*t/max(s+t,1):.0f}% |")
    tot_t = sum(per_lang[l]["transfer"] for l in ALL_LANGS)
    out.append(f"\nOverall {100*tot_t/total:.1f}% of errors are transfer-induced.\n")

    out.append("## Category mix: transfer-induced errors, near vs far languages\n")
    near = {"fr", "es", "de", "bg", "ru", "el"}; far = {"th", "sw", "ur", "hi", "ar", "zh", "tr", "vi"}
    out.append("| category | near langs (fr es de bg ru el) | far langs (th sw ur hi ar zh tr vi) |\n|---|---|---|")
    for grp_name, grp in (("near", near), ("far", far)):
        pass
    cn = Counter(r["category"] for r in rows if r["origin"] == "transfer" and r["lang"] in near)
    cf = Counter(r["category"] for r in rows if r["origin"] == "transfer" and r["lang"] in far)
    for c, _ in cat_counts.most_common():
        out.append(f"| {c} | {100*cn[c]/max(sum(cn.values()),1):.1f}% | {100*cf[c]/max(sum(cf.values()),1):.1f}% |")

    out.append("\n## Qualitative examples (random, seed 0; target text with the English original)\n")
    rng = np.random.default_rng(0)
    for c, _ in cat_counts.most_common(5):
        pool = [r for r in rows if r["category"] == c and r["lang"] != "en"]
        out.append(f"### {c}\n")
        for r in rng.choice(pool, size=min(args.examples, len(pool)), replace=False):
            out.append(f"- **{r['lang']}** gold *{r['gold']}* / predicted *{r['pred']}* ({r['origin']})\n"
                       f"  - premise: {r['premise']}\n  - hypothesis: {r['hypothesis']}\n"
                       f"  - EN: {r['en_premise']} // {r['en_hypothesis']}")
    (ROOT / "results" / "error_analysis.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:60]))


if __name__ == "__main__":
    main()
