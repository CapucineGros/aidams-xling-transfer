"""Unit tests: preprocessing, baselines, model forward pass, metrics, statistics.

Run with ``pytest -q``. The forward-pass test builds a tiny randomly-initialised
BERT from a local config so it needs no network and no weights download.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.advanced import NLIEncoder  # noqa: E402
from models.baseline import MajorityBaseline, OverlapBaseline, TfidfBaseline, overlap_features  # noqa: E402
from models.utils import count_params, freeze, set_seed  # noqa: E402
from src.evaluation import (bootstrap_ci, classification_metrics, correlate_gap_with_distance, gap_from_english,  # noqa: E402
                             mcnemar, paired_bootstrap, typological_distance)
from src.preprocessing import Example, batch_iter, clean_text, validate_pair, word_tokens  # noqa: E402


# ----------------------------------------------------------------- preprocessing
def test_clean_text_normalises_whitespace_and_unicode():
    assert clean_text("  a \t b\n c\u00a0d ") == "a b c d"
    assert clean_text("ｆｕｌｌ") == "full"          # NFKC folds full-width letters
    assert clean_text("x\x00y") == "xy"             # control characters removed


@pytest.mark.parametrize("p,h", [("", "x"), ("x", "   "), (None, "x")])
def test_validate_pair_rejects_bad_input(p, h):
    with pytest.raises(ValueError):
        validate_pair(p, h)


def test_validate_pair_rejects_too_long():
    with pytest.raises(ValueError):
        validate_pair("a" * 3000, "b")
    validate_pair("fine", "also fine")


def test_word_tokens_handles_scripts():
    assert word_tokens("Hello, World 42!") == ["hello", "world", "42"]
    assert word_tokens("我爱你") == ["我", "爱", "你"]   # one token per Han character


def test_batch_iter_chunks():
    assert [len(c) for c in batch_iter(list(range(10)), 4)] == [4, 4, 2]


# ----------------------------------------------------------------- baselines
def _toy(n: int = 90) -> list[Example]:
    rng = np.random.default_rng(0)
    ex = []
    for i in range(n):
        lab = i % 3
        p = "the cat sat on the mat today"
        h = {0: "the cat sat", 1: "a dog was happy in the garden yesterday", 2: "the cat did not sit"}[lab]
        ex.append(Example(i, p + " " * int(rng.integers(0, 2)), h, lab))
    return ex


def test_majority_baseline():
    ex = [Example(0, "a", "b", 1), Example(1, "a", "b", 1), Example(2, "a", "b", 0)]
    assert set(MajorityBaseline().fit(ex).predict(ex)) == {1}


def test_overlap_features_values():
    f = overlap_features(Example(0, "the cat sat", "the cat", 0))
    assert f[0] == 1.0 and f[1] == pytest.approx(2 / 3)    # all hypothesis words occur in the premise


@pytest.mark.parametrize("cls", [OverlapBaseline, TfidfBaseline])
def test_trainable_baselines_learn_toy_data(cls):
    ex = _toy()
    kwargs = {"max_features": 100} if cls is TfidfBaseline else {}
    pred = cls(**kwargs).fit(ex).predict(ex)
    assert (pred == np.array([e.label for e in ex])).mean() > 0.6


# ----------------------------------------------------------------- model
@pytest.fixture()
def tiny_model(monkeypatch):
    """NLIEncoder around a 2-layer random BERT (no downloads)."""
    cfg = BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)
    from transformers import AutoConfig, AutoModel
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **k: cfg)
    set_seed(0)
    return NLIEncoder("tiny", pretrained=False)


def test_forward_shape_and_finite(tiny_model):
    ids = torch.randint(1, 100, (4, 12))
    out = tiny_model(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=torch.zeros_like(ids))
    assert out.shape == (4, 3) and torch.isfinite(out).all()


def test_padding_does_not_change_logits(tiny_model):
    tiny_model.eval()
    ids = torch.randint(1, 100, (1, 8))
    a = tiny_model(input_ids=ids, attention_mask=torch.ones_like(ids))
    padded = torch.cat([ids, torch.zeros(1, 4, dtype=torch.long)], 1)
    mask = torch.cat([torch.ones_like(ids), torch.zeros(1, 4, dtype=torch.long)], 1)
    b = tiny_model(input_ids=padded, attention_mask=mask)
    assert torch.allclose(a, b, atol=1e-4)


def test_one_gradient_step_reduces_loss(tiny_model):
    ids = torch.randint(1, 100, (8, 10))
    y = torch.randint(0, 3, (8,))
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-2)
    losses = []
    for _ in range(15):
        loss = torch.nn.functional.cross_entropy(tiny_model(input_ids=ids, attention_mask=torch.ones_like(ids)), y)
        loss.backward(); opt.step(); opt.zero_grad()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_freeze_embeddings_and_layers(tiny_model):
    total = count_params(tiny_model)
    freeze(tiny_model, "embeddings")
    assert all(not p.requires_grad for p in tiny_model.encoder.embeddings.parameters())
    n_emb = count_params(tiny_model, trainable_only=True)
    freeze(tiny_model, "layers:1")
    assert count_params(tiny_model, trainable_only=True) < n_emb < total
    with pytest.raises(ValueError):
        freeze(tiny_model, "bogus")


# ----------------------------------------------------------------- metrics and statistics
def test_classification_metrics_perfect_and_chance():
    g = np.array([0, 1, 2, 0, 1, 2])
    assert classification_metrics(g, g)["acc"] == 1.0
    assert classification_metrics(g, np.zeros(6, int))["acc"] == pytest.approx(1 / 3)


def test_gap_from_english():
    assert gap_from_english({"en": 0.8, "fr": 0.7}) == {"fr": pytest.approx(10.0)}


def test_bootstrap_ci_contains_mean_and_is_ordered():
    c = (np.random.default_rng(0).random(500) < 0.7).astype(int)
    lo, hi = bootstrap_ci(c)
    assert lo < c.mean() < hi


def test_paired_bootstrap_detects_difference_and_null():
    rng = np.random.default_rng(1)
    a = (rng.random(2000) < 0.8).astype(int)
    b = (rng.random(2000) < 0.6).astype(int)
    assert paired_bootstrap(a, b)["p"] < 0.01
    assert paired_bootstrap(a, a)["p"] == 1.0


def test_mcnemar_counts():
    a = np.array([1, 1, 1, 0, 0]); b = np.array([1, 0, 0, 1, 0])
    r = mcnemar(a, b)
    assert (r["a_only"], r["b_only"]) == (2, 1)


def test_typological_distance_bounds_and_correlation():
    assert typological_distance("en", "en") == 0.0
    assert 0 < typological_distance("zh") <= 1
    r = correlate_gap_with_distance({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 0.1, "b": 0.2, "c": 0.3})
    assert r["pearson_r"] == pytest.approx(1.0)
