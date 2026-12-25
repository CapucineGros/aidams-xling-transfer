"""Metrics, per-language evaluation, significance tests and typology analysis."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.preprocessing import ALL_LANGS, LANG_INFO, Example, load_split, make_collate, NLIDataset


# --------------------------------------------------------------------------- prediction
@torch.no_grad()
def predict_probs(model: torch.nn.Module, tokenizer, examples: Sequence[Example], device: torch.device,
                  batch_size: int = 64, max_len: int = 128) -> np.ndarray:
    """Softmax probabilities ``(n, 3)`` in the *original* example order.

    Examples are processed in length-sorted batches (much less padding) and then
    re-ordered back.
    """
    model.eval()
    order = np.argsort([len(e.premise) + len(e.hypothesis) for e in examples])
    ds = NLIDataset([examples[i] for i in order], tokenizer, max_len)
    collate = make_collate(tokenizer)
    out = np.zeros((len(examples), 3), dtype=np.float32)
    for start in range(0, len(ds), batch_size):
        batch = collate([ds[i] for i in range(start, min(start + batch_size, len(ds)))])
        batch.pop("labels")
        logits = model(**{k: v.to(device) for k, v in batch.items()})
        out[order[start : start + len(batch["input_ids"])]] = torch.softmax(logits.float(), -1).cpu().numpy()
    return out


def evaluate_languages(model, tokenizer, langs: Sequence[str], device: torch.device, split: str = "test",
                       batch_size: int = 64, max_len: int = 128, limit: int | None = None
                       ) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Evaluate on each language; returns (metrics per language, probabilities per language)."""
    metrics, probs = {}, {}
    for lang in langs:
        ex = load_split(lang, split)
        if limit:
            ex = ex[:limit]
        t0 = time.time()
        p = predict_probs(model, tokenizer, ex, device, batch_size, max_len)
        gold = np.array([e.label for e in ex])
        metrics[lang] = {**classification_metrics(gold, p.argmax(1)), "seconds": time.time() - t0}
        probs[lang] = p
    return metrics, probs


# --------------------------------------------------------------------------- metrics
def classification_metrics(gold: np.ndarray, pred: np.ndarray) -> dict:
    """Accuracy and macro-F1 (classes are balanced in XNLI so they agree closely)."""
    return {"acc": float(accuracy_score(gold, pred)),
            "macro_f1": float(f1_score(gold, pred, average="macro")),
            "n": int(len(gold))}


def gap_from_english(acc: dict[str, float]) -> dict[str, float]:
    """Accuracy drop (in points) of each language w.r.t. English."""
    return {l: 100 * (acc["en"] - a) for l, a in acc.items() if l != "en"}


def bootstrap_ci(correct: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for accuracy from a 0/1 correctness vector."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(1)
    return float(np.quantile(accs, alpha / 2)), float(np.quantile(accs, 1 - alpha / 2))


def paired_bootstrap(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 5000, seed: int = 0
                     ) -> dict[str, float]:
    """Paired bootstrap test of ``acc(A) - acc(B)`` on the same examples.

    Returns the observed difference, its 95% CI and a two-sided p-value (share of
    resamples where the sign of the difference flips, doubled).
    """
    rng = np.random.default_rng(seed)
    d = correct_a.astype(float) - correct_b.astype(float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    diffs = d[idx].mean(1)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(d.mean()), "ci_low": float(np.quantile(diffs, 0.025)),
            "ci_high": float(np.quantile(diffs, 0.975)), "p": float(min(p, 1.0))}


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact (binomial) McNemar test on discordant pairs."""
    b = int(((correct_a == 1) & (correct_b == 0)).sum())
    c = int(((correct_a == 0) & (correct_b == 1)).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"a_only": b, "b_only": c, "p": p}


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value)."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def confusion(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """3x3 confusion matrix (rows = gold)."""
    return confusion_matrix(gold, pred, labels=[0, 1, 2])


# --------------------------------------------------------------------------- typology
def typological_distance(a: str, b: str = "en") -> float:
    """Coarse typological distance in [0, 1]: share of disagreeing features among
    family, script, basic word order and morphological type (equal weights).

    This is intentionally simple and transparent; it is *not* a replacement for
    WALS/URIEL distances (see the report's limitations).
    """
    A, B = LANG_INFO[a], LANG_INFO[b]
    feats = ["family", "script", "order", "morph"]
    return sum(A[f] != B[f] for f in feats) / len(feats)


def correlate_gap_with_distance(gaps: dict[str, float], distances: dict[str, float]) -> dict[str, float]:
    """Pearson and Spearman correlation between transfer gap and a distance measure."""
    langs = [l for l in gaps if l in distances]
    g, d = np.array([gaps[l] for l in langs]), np.array([distances[l] for l in langs])
    pr, pp = stats.pearsonr(d, g)
    sr, sp = stats.spearmanr(d, g)
    return {"pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp),
            "n_languages": len(langs)}
