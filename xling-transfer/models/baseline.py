"""Non-neural baselines for zero-shot NLI.

* :class:`MajorityBaseline` - always predicts the most frequent training class.
* :class:`OverlapBaseline`  - logistic regression on *language-agnostic* surface features
  (lexical overlap, length ratio, digit/punctuation counts). Because the features do not
  depend on a vocabulary it can be applied to any language zero-shot.
* :class:`TfidfBaseline`    - logistic regression on word TF-IDF of the hypothesis +
  overlap features. The vocabulary is English, so it is expected to collapse on
  languages that do not share it - which is the point of the comparison.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.preprocessing import Example, word_tokens


class MajorityBaseline:
    """Predict the most common label seen in training."""

    def fit(self, examples: Sequence[Example]) -> "MajorityBaseline":
        self.label_ = Counter(e.label for e in examples).most_common(1)[0][0]
        return self

    def predict(self, examples: Sequence[Example]) -> np.ndarray:
        return np.full(len(examples), self.label_, dtype=int)


def overlap_features(e: Example) -> list[float]:
    """Language-agnostic features of a pair (all computed on word/char counts)."""
    p, h = word_tokens(e.premise), word_tokens(e.hypothesis)
    ps, hs = set(p), set(h)
    inter = len(ps & hs)
    return [
        inter / max(len(hs), 1),                       # share of hypothesis words found in premise
        inter / max(len(ps), 1),                       # share of premise words found in hypothesis
        len(h) / max(len(p), 1),                       # length ratio
        float(len(h)),
        float(len(p)),
        float(sum(c.isdigit() for c in e.hypothesis) > 0),
        float(sum(c.isdigit() for c in e.premise) > 0),
        float(e.hypothesis.count(",")),
        float(len(e.hypothesis) / max(len(e.premise), 1)),  # char length ratio (script independent)
    ]


class OverlapBaseline:
    """Logistic regression on :func:`overlap_features`."""

    def __init__(self, C: float = 1.0, seed: int = 0):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)

    def fit(self, examples: Sequence[Example]) -> "OverlapBaseline":
        X = self.scaler.fit_transform(np.array([overlap_features(e) for e in examples]))
        self.clf.fit(X, [e.label for e in examples])
        return self

    def predict(self, examples: Sequence[Example]) -> np.ndarray:
        X = self.scaler.transform(np.array([overlap_features(e) for e in examples]))
        return self.clf.predict(X)


class TfidfBaseline:
    """Logistic regression on hypothesis TF-IDF (English vocabulary) + overlap features."""

    def __init__(self, C: float = 1.0, max_features: int = 20000, seed: int = 0):
        self.tfidf = TfidfVectorizer(tokenizer=word_tokens, token_pattern=None, lowercase=False,
                                     max_features=max_features, ngram_range=(1, 2), min_df=2)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)

    def _x(self, examples: Sequence[Example], fit: bool) -> csr_matrix:
        text = [e.hypothesis for e in examples]
        dense = np.array([overlap_features(e) for e in examples])
        t = self.tfidf.fit_transform(text) if fit else self.tfidf.transform(text)
        d = self.scaler.fit_transform(dense) if fit else self.scaler.transform(dense)
        return hstack([t, csr_matrix(d)]).tocsr()

    def fit(self, examples: Sequence[Example]) -> "TfidfBaseline":
        self.clf.fit(self._x(examples, True), [e.label for e in examples])
        return self

    def predict(self, examples: Sequence[Example]) -> np.ndarray:
        return self.clf.predict(self._x(examples, False))
