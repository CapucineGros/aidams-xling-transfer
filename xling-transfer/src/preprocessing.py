"""Data loading, cleaning and tokenisation for XNLI.

All languages share the same example ids: example ``i`` of ``fr_test`` is the
translation of example ``i`` of ``en_test``. We rely on this in the error analysis
(categories are computed on the English side of each pair).
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

LABELS = ["entailment", "neutral", "contradiction"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

# Language metadata used by the analysis (family, script, basic word order,
# morphological type). Coarse on purpose: values are the dominant, textbook ones.
LANG_INFO: dict[str, dict[str, str]] = {
    "en": dict(name="English", family="Germanic", script="Latin", order="SVO", morph="analytic"),
    "fr": dict(name="French", family="Romance", script="Latin", order="SVO", morph="fusional"),
    "es": dict(name="Spanish", family="Romance", script="Latin", order="SVO", morph="fusional"),
    "de": dict(name="German", family="Germanic", script="Latin", order="V2", morph="fusional"),
    "el": dict(name="Greek", family="Hellenic", script="Greek", order="SVO", morph="fusional"),
    "bg": dict(name="Bulgarian", family="Slavic", script="Cyrillic", order="SVO", morph="fusional"),
    "ru": dict(name="Russian", family="Slavic", script="Cyrillic", order="SVO", morph="fusional"),
    "tr": dict(name="Turkish", family="Turkic", script="Latin", order="SOV", morph="agglutinative"),
    "ar": dict(name="Arabic", family="Semitic", script="Arabic", order="VSO", morph="fusional"),
    "vi": dict(name="Vietnamese", family="Austroasiatic", script="Latin", order="SVO", morph="analytic"),
    "th": dict(name="Thai", family="Kra-Dai", script="Thai", order="SVO", morph="analytic"),
    "zh": dict(name="Chinese", family="Sino-Tibetan", script="Han", order="SVO", morph="analytic"),
    "hi": dict(name="Hindi", family="Indo-Aryan", script="Devanagari", order="SOV", morph="fusional"),
    "sw": dict(name="Swahili", family="Bantu", script="Latin", order="SVO", morph="agglutinative"),
    "ur": dict(name="Urdu", family="Indo-Aryan", script="Arabic", order="SOV", morph="fusional"),
}
ALL_LANGS = list(LANG_INFO)


@dataclass
class Example:
    """One premise/hypothesis pair with its gold label (``-1`` if unknown)."""

    id: int
    premise: str
    hypothesis: str
    label: int = -1


def clean_text(text: str) -> str:
    """Normalise unicode (NFKC), drop control characters and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch == " " or unicodedata.category(ch)[0] != "C")
    return re.sub(r"\s+", " ", text).strip()


def validate_pair(premise: str, hypothesis: str, max_chars: int = 2000) -> None:
    """Raise ``ValueError`` with a user-friendly message for unusable inputs."""
    if not isinstance(premise, str) or not isinstance(hypothesis, str):
        raise ValueError("Premise and hypothesis must be text.")
    if not clean_text(premise) or not clean_text(hypothesis):
        raise ValueError("Premise and hypothesis must both be non-empty.")
    if len(premise) > max_chars or len(hypothesis) > max_chars:
        raise ValueError(f"Inputs are limited to {max_chars} characters each.")


def load_split(lang: str, split: str, n: int | None = None, seed: int = 0, raw_dir: Path = RAW) -> list[Example]:
    """Load ``<lang>_<split>.jsonl``; optionally keep a random subset of ``n`` examples.

    The subset is class-stratified so small training sets keep the 1/3-1/3-1/3 balance.
    """
    path = raw_dir / f"{lang}_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python data/scripts/download_xnli.py` first.")
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    ex = [Example(r["id"], clean_text(r["premise"]), clean_text(r["hypothesis"]), int(r["label"])) for r in rows]
    if n is not None and n < len(ex):
        rng = np.random.default_rng(seed)
        labels = np.array([e.label for e in ex])
        per = n // 3
        idx = np.concatenate([rng.choice(np.where(labels == c)[0], per, replace=False) for c in range(3)])
        rng.shuffle(idx)
        ex = [ex[i] for i in idx]
    return ex


def load_train(lang: str, n: int, seed: int) -> list[Example]:
    """Training pairs in ``lang``: the *same* ``n`` examples as the English subsample,
    machine-translated (XNLI ships translated MNLI training sets). For ``lang='en'``
    this is just :func:`load_split`."""
    en = load_split("en", "train", n=n, seed=seed)
    if lang == "en":
        return en
    tr = {e.id: e for e in load_split(lang, "train")}
    return [tr[e.id] for e in en if e.id in tr]


class NLIDataset(Dataset):
    """Tokenises lazily; returns dicts consumed by :func:`make_collate`."""

    def __init__(self, examples: Sequence[Example], tokenizer, max_len: int = 128):
        self.examples, self.tok, self.max_len = list(examples), tokenizer, max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict:
        e = self.examples[i]
        enc = self.tok(e.premise, e.hypothesis, truncation=True, max_length=self.max_len)
        enc["labels"] = e.label
        return dict(enc)


def make_collate(tokenizer):
    """Dynamic-padding collate function (pads to the longest item in the batch)."""

    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        labels = torch.tensor([b.pop("labels") for b in batch])
        out = tokenizer.pad(batch, return_tensors="pt")
        out["labels"] = labels
        return dict(out)

    return collate


def make_loader(examples: Sequence[Example], tokenizer, batch_size: int, max_len: int = 128,
                shuffle: bool = False, sort_by_length: bool = False) -> DataLoader:
    """Build a DataLoader. ``sort_by_length`` speeds up evaluation (less padding)
    but the original order is *not* restored - use :func:`predict` which does."""
    ds = NLIDataset(examples, tokenizer, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=make_collate(tokenizer))


def word_tokens(text: str) -> list[str]:
    """Cheap language-agnostic tokeniser: lower-cased runs of letters/digits, plus single CJK/Thai chars."""
    # the CJK/Thai alternative must come first *and* be excluded from the word run,
    # otherwise the greedy run swallows whole unspaced sentences
    return re.findall(r"[\u4e00-\u9fff\u0e00-\u0e7f]|[^\W_\u4e00-\u9fff\u0e00-\u0e7f]+", text.lower())


def batch_iter(items: Sequence, size: int) -> Iterable[Sequence]:
    """Yield consecutive chunks of ``items`` with at most ``size`` elements."""
    for i in range(0, len(items), size):
        yield items[i : i + size]
