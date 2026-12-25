"""Aggregate every run into tables (results/tables.md), figures (results/figures/) and
results/summary.json. Missing runs are skipped, so it can be run at any time.

Usage: python scripts/analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import (bootstrap_ci, correlate_gap_with_distance, gap_from_english, mcnemar, mean_std,  # noqa: E402
                             paired_bootstrap, typological_distance)
from src.preprocessing import ALL_LANGS, LANG_INFO, load_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ORDER = ["en", "fr", "es", "de", "el", "bg", "ru", "tr", "ar", "vi", "th", "zh", "hi", "sw", "ur"]
GOLD = {l: np.array([e.label for e in load_split(l, "test")]) for l in ORDER}


def metrics(name: str) -> dict | None:
    p = RUNS / name / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def correct(name: str, lang: str) -> np.ndarray | None:
    """0/1 correctness vector of run ``name`` on the test set of ``lang``."""
    p = RUNS / name / "preds.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return None if lang not in z.files else (z[lang].astype(np.float32).argmax(1) == GOLD[lang]).astype(int)


def acc_vec(name: str) -> dict[str, float]:
    m = metrics(name)
    return {l: 100 * v["acc"] for l, v in m["per_language"].items()} if m else {}


def avg_non_en(a: dict[str, float]) -> float:
    return float(np.mean([v for l, v in a.items() if l != "en"])) if a else float("nan")


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def seeds(prefix: str, first: str) -> list[str]:
    return [n for n in [first] + [f"{prefix}-seed{s}" for s in (43, 44)] if metrics(n)]


def main() -> None:
    tables, summary = [], {}

    # ------------------------------------------------------------ T1 main results
    xl, mb = seeds("xlmr", "xlmr-main"), [n for n in ("mbert-seed42", "mbert-seed43", "mbert-seed44") if metrics(n)]
    rows_spec = [("Majority", ["baseline-majority"]), ("Overlap-LR", ["baseline-overlap-lr"]),
                 ("TF-IDF-LR", ["baseline-tfidf-lr"]), (f"mBERT (n={len(mb)} seeds)", mb), (f"XLM-R (n={len(xl)} seeds)", xl)]
    rows, means = [], {}
    for label, names in rows_spec:
        if not names:
            continue
        vecs = [acc_vec(n) for n in names]
        cells, per_lang = [], {}
        for l in ORDER:
            m, s = mean_std([v[l] for v in vecs])
            per_lang[l] = m
            cells.append(f"{m:.1f}" + (f"±{s:.1f}" if len(vecs) > 1 else ""))
        avg_m, avg_s = mean_std([float(np.mean(list(v.values()))) for v in vecs])
        means[label] = per_lang
        rows.append([label] + cells + [f"{avg_m:.1f}" + (f"±{avg_s:.1f}" if len(vecs) > 1 else ""),
                                       f"{avg_non_en(per_lang):.1f}"])
    tables.append("## T1 - Test accuracy (%) per language, trained on English only\n\n" +
                  md_table(["Model"] + ORDER + ["Avg", "Avg non-en"], rows))
    summary["t1"] = means

    # ------------------------------------------------------------ T2 significance: XLM-R vs mBERT (seed 42)
    if metrics("xlmr-main") and metrics("mbert-seed42"):
        rows = []
        for l in ORDER:
            a, b = correct("xlmr-main", l), correct("mbert-seed42", l)
            pb, mc = paired_bootstrap(a, b), mcnemar(a, b)
            lo, hi = bootstrap_ci(a)
            rows.append([l, f"{100*a.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}]", f"{100*b.mean():.1f}",
                         f"{100*pb['diff']:+.1f} [{100*pb['ci_low']:+.1f}, {100*pb['ci_high']:+.1f}]",
                         f"{pb['p']:.4f}", f"{mc['p']:.4f}"])
        tables.append("## T2 - XLM-R vs mBERT (seed 42): paired bootstrap (5000 resamples) and exact McNemar, test set n=5010\n\n" +
                      md_table(["lang", "XLM-R acc [95% CI]", "mBERT acc", "diff [95% CI]", "p (bootstrap)", "p (McNemar)"], rows))
        if len(xl) > 1 and len(mb) > 1:
            xa = [float(np.mean(list(acc_vec(n).values()))) for n in xl]
            ma = [float(np.mean(list(acc_vec(n).values()))) for n in mb]
            t = stats.ttest_ind(xa, ma, equal_var=False)
            summary["seed_ttest"] = {"xlmr": xa, "mbert": ma, "t": float(t.statistic), "p": float(t.pvalue)}
            tables.append(f"Welch t-test on the {len(xa)}+{len(ma)} per-seed 15-language average accuracies: "
                          f"XLM-R {np.mean(xa):.2f} vs mBERT {np.mean(ma):.2f}, t={t.statistic:.2f}, p={t.pvalue:.4f}.\n")

    # ------------------------------------------------------------ T3 gap and typology
    main_acc = means.get(f"XLM-R (n={len(xl)} seeds)") or {}
    mb_acc = means.get(f"mBERT (n={len(mb)} seeds)") or {}
    if main_acc:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
        fert = {}
        for l in ORDER:  # subword tokens per character: how finely the script is fragmented
            ex = load_split(l, "test")[:500]
            fert[l] = float(np.mean([len(tok.tokenize(e.premise)) / max(len(e.premise), 1) for e in ex]))
        dist = {l: typological_distance(l) for l in ORDER if l != "en"}
        rows, an = [], {}
        for name, acc in (("XLM-R", main_acc), ("mBERT", mb_acc)):
            if not acc:
                continue
            gaps = gap_from_english(acc)
            an[name] = {"typology": correlate_gap_with_distance(gaps, dist),
                        "fertility": correlate_gap_with_distance(gaps, {l: fert[l] for l in gaps})}
            for what, key in (("typological distance", "typology"), ("subword fertility", "fertility")):
                r = an[name][key]
                rows.append([name, what, f"{r['pearson_r']:.2f} (p={r['pearson_p']:.3f})",
                             f"{r['spearman_rho']:.2f} (p={r['spearman_p']:.3f})", r["n_languages"]])
        summary["correlations"] = an
        tables.append("## T3 - Correlation of the zero-shot gap (points below English) with language properties\n\n" +
                      md_table(["model", "predictor", "Pearson r", "Spearman rho", "n langs"], rows))
        rows = [[l, LANG_INFO[l]["name"], LANG_INFO[l]["family"], LANG_INFO[l]["script"], LANG_INFO[l]["order"],
                 LANG_INFO[l]["morph"], f"{typological_distance(l):.2f}", f"{fert[l]:.3f}",
                 f"{main_acc[l]:.1f}", f"{main_acc['en']-main_acc[l]:.1f}" if l != "en" else "-"] for l in ORDER]
        tables.append("## T3b - Language properties and XLM-R accuracy\n\n" +
                      md_table(["lang", "name", "family", "script", "order", "morph", "typ. dist.", "tok/char", "acc", "gap"], rows))
        grp = {}
        for l in ORDER[1:]:
            grp.setdefault(("script", "Latin" if LANG_INFO[l]["script"] == "Latin" else "non-Latin"), []).append(main_acc["en"] - main_acc[l])
            grp.setdefault(("order", LANG_INFO[l]["order"]), []).append(main_acc["en"] - main_acc[l])
            grp.setdefault(("morph", LANG_INFO[l]["morph"]), []).append(main_acc["en"] - main_acc[l])
        tables.append("Mean XLM-R gap by group:\n\n" + md_table(["feature", "value", "mean gap (pts)", "n"],
                      [[k[0], k[1], f"{np.mean(v):.1f}", len(v)] for k, v in sorted(grp.items())]))
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for l in ORDER[1:]:
            ax.scatter(dist[l] + np.random.default_rng(0).normal(0, .01), main_acc["en"] - main_acc[l], c="C0")
            ax.annotate(l, (dist[l], main_acc["en"] - main_acc[l]), textcoords="offset points", xytext=(4, 3), fontsize=8)
        ax.set_xlabel("coarse typological distance to English"); ax.set_ylabel("gap to English (accuracy points)")
        ax.set_title("XLM-R zero-shot gap vs typological distance"); fig.tight_layout(); fig.savefig(FIG / "gap_vs_distance.png", dpi=160)
        plt.close(fig)

    # ------------------------------------------------------------ T4 translate-test
    tt = metrics("translate-test")
    if tt and metrics("xlmr-main"):
        rows = []
        for l in tt["per_language"]:
            a, b = correct("translate-test", l), correct("xlmr-main", l)
            pb = paired_bootstrap(a, b)
            rows.append([l, f"{100*b.mean():.1f}", f"{100*a.mean():.1f}", f"{100*pb['diff']:+.1f} [{100*pb['ci_low']:+.1f}, {100*pb['ci_high']:+.1f}]", f"{pb['p']:.4f}"])
        tables.append("## T4 - Translate-test (Marian opus-mt -> English, then English XLM-R) vs direct zero-shot\n\n" +
                      md_table(["lang", "zero-shot", "translate-test", "diff [95% CI]", "p"], rows))

    # ------------------------------------------------------------ T5 training-size ablation
    sizes = [(2000, "xlmr-size2000"), (5000, "xlmr-size5000"), (20000, "xlmr-main"), (50000, "xlmr-size50000")]
    sizes = [(n, r) for n, r in sizes if metrics(r)]
    if len(sizes) > 1:
        rows = []
        for n, r in sizes:
            a = acc_vec(r)
            rows.append([n, f"{a['en']:.1f}", f"{avg_non_en(a):.1f}", f"{a['en']-avg_non_en(a):.1f}"])
        tables.append("## T5 - Ablation: number of English training pairs (XLM-R, seed 42, 2 epochs)\n\n" +
                      md_table(["train pairs", "en", "avg non-en", "gap (en - avg)"], rows))
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.plot([n for n, _ in sizes], [acc_vec(r)["en"] for _, r in sizes], "o-", label="English")
        ax.plot([n for n, _ in sizes], [avg_non_en(acc_vec(r)) for _, r in sizes], "s-", label="mean of 14 other languages")
        ax.set_xscale("log"); ax.set_xlabel("English training pairs"); ax.set_ylabel("test accuracy (%)"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(FIG / "size_ablation.png", dpi=160); plt.close(fig)

    # ------------------------------------------------------------ T6 freezing + model ablations
    abl = [("none (full fine-tuning)", "xlmr-main"), ("freeze embeddings", "xlmr-freeze-emb"), ("freeze embeddings + 6 lower layers", "xlmr-freeze-l6"),
           ("mBERT, full fine-tuning", "mbert-seed42")]
    rows = []
    for label, r in abl:
        m = metrics(r)
        if m:
            a = acc_vec(r)
            rows.append([label, f"{a['en']:.1f}", f"{avg_non_en(a):.1f}", f"{m['n_trainable']/1e6:.0f}M", f"{m['train_seconds']/60:.1f}"])
    if len(rows) > 1:
        tables.append("## T6 - Ablation: freezing and encoder choice (seed 42)\n\n" +
                      md_table(["setting", "en", "avg non-en", "trainable params", "train min"], rows))
        if metrics("xlmr-freeze-emb"):
            rows = []
            for r in ("xlmr-freeze-emb", "xlmr-freeze-l6"):
                if metrics(r):
                    d = [paired_bootstrap(correct(r, l), correct("xlmr-main", l)) for l in ORDER[1:]]
                    pooled = paired_bootstrap(np.concatenate([correct(r, l) for l in ORDER[1:]]),
                                              np.concatenate([correct("xlmr-main", l) for l in ORDER[1:]]))
                    rows.append([r, f"{100*pooled['diff']:+.2f} [{100*pooled['ci_low']:+.2f}, {100*pooled['ci_high']:+.2f}]", f"{pooled['p']:.4f}"])
            tables.append("Paired bootstrap vs full fine-tuning, pooled over the 14 non-English test sets:\n\n" +
                          md_table(["run", "diff (acc points) [95% CI]", "p"], rows))

    # ------------------------------------------------------------ T7 source-language matrix
    srcs = [("en", "xlmr-main")] + [(l, "xlmr-src-zh-lr2e-5" if l == "zh" else f"xlmr-src-{l}") for l in ("de", "ru", "zh", "ar", "sw")]
    srcs = [(l, r) for l, r in srcs if metrics(r)]
    if len(srcs) > 1:
        mat = np.array([[acc_vec(r)[t] for t in ORDER] for _, r in srcs])
        rows = []
        for (l, r), row in zip(srcs, mat):
            others = [row[i] for i, t in enumerate(ORDER) if t != l]
            rows.append([l] + [f"{v:.1f}" for v in row] + [f"{np.mean(others):.1f}"])
        tables.append("## T7 - Source-language study: train on language X (machine-translated XNLI train), test on all (accuracy %)\n\n" +
                      md_table(["train \\ test"] + ORDER + ["avg others"], rows) +
                      "\n\nAll rows use lr 3e-5 except zh (lr 2e-5): zh at 3e-5 failed to converge twice "
                      "(seeds 42 and 43: loss stayed ~1.10, English dev acc 41% / 33%, test avg 38.2% / 33.3%; runs `xlmr-src-zh`, "
                      "`xlmr-src-zh-seed43`). The data was checked (balanced, non-empty), so this is an optimisation failure, "
                      "not a property of Chinese. The sw row is also degraded (English dev acc 55.6% after 2 epochs), "
                      "likely because of noisier machine-translated Swahili training data; the lr mismatch for zh is a confound.")
        fig, ax = plt.subplots(figsize=(9, 3.6))
        im = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(ORDER); ax.set_yticks(range(len(srcs))); ax.set_yticklabels([l for l, _ in srcs])
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i,j]:.0f}", ha="center", va="center", color="w", fontsize=7)
        ax.set_xlabel("test language"); ax.set_ylabel("training language"); fig.colorbar(im, label="accuracy (%)")
        fig.tight_layout(); fig.savefig(FIG / "source_matrix.png", dpi=160); plt.close(fig)

    # ------------------------------------------------------------ T8 tuning
    rows = []
    for lr in (1e-5, 2e-5, 3e-5, 5e-5):
        r = [f"{lr:g}"]
        for pre in ("tune", "tune-mbert"):
            p = ROOT / "results" / "tuning" / f"{pre}-lr{lr}" / "metrics.json"
            r.append(f"{100*json.loads(p.read_text())['best_dev_en_acc']:.2f}" if p.exists() else "-")
        rows.append(r)
    tables.append("## T8 - Learning-rate grid (10k English pairs, 2 epochs, English dev accuracy %)\n\n" +
                  md_table(["lr", "XLM-R", "mBERT"], rows))
    if metrics("xlmr-lr2e-5") and metrics("xlmr-main"):
        a, b = correct("xlmr-lr2e-5", "en"), correct("xlmr-main", "en")
        a_all = np.concatenate([correct("xlmr-lr2e-5", l) for l in ORDER]); b_all = np.concatenate([correct("xlmr-main", l) for l in ORDER])
        pb = paired_bootstrap(b_all, a_all)
        tables.append(f"Full 20k-pair runs: lr 2e-5 -> avg {np.mean(list(acc_vec('xlmr-lr2e-5').values())):.1f}%, "
                      f"lr 3e-5 -> avg {np.mean(list(acc_vec('xlmr-main').values())):.1f}% (pooled paired bootstrap diff "
                      f"{100*pb['diff']:+.2f} pts, 95% CI [{100*pb['ci_low']:+.2f}, {100*pb['ci_high']:+.2f}], p={pb['p']:.4f}).\n")

    # ------------------------------------------------------------ figure 1: per-language bars
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / max(len(means), 1)
    for i, (label, per) in enumerate(means.items()):
        ax.bar(np.arange(len(ORDER)) + i * w, [per[l] for l in ORDER], w, label=label)
    ax.axhline(100 / 3, color="k", ls=":", lw=1); ax.set_xticks(np.arange(len(ORDER)) + 0.4 - w / 2); ax.set_xticklabels(ORDER)
    ax.set_ylabel("test accuracy (%)"); ax.legend(fontsize=7, ncol=3); ax.set_ylim(30, 85); fig.tight_layout()
    fig.savefig(FIG / "per_language.png", dpi=160); plt.close(fig)

    (ROOT / "results" / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n".join(tables))


if __name__ == "__main__":
    main()
