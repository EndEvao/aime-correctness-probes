"""The two pilot methods, each as a list of candidate settings for nested CV to choose from.

Pilot scope (claude.md): one text baseline (TF-IDF + logistic regression) and one linear probe.
The other text baselines are added after the pilot runs end to end.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyse.evaluate import Candidate

TEXT_C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
PROBE_C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def tfidf_candidates(texts: list[str], c_grid: list[float] = TEXT_C_GRID) -> list[Candidate]:
    """TF-IDF over word 1-2 grams; the vocabulary is fitted inside each training fold only."""
    X = np.asarray(texts, dtype=object)

    def make(c: float):
        return lambda: make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(C=c, max_iter=5000),
        )

    return [Candidate(name=f"C={c:g}", params={"C": c}, X=X, make=make(c)) for c in c_grid]


def probe_candidates(acts: np.ndarray, layers: list[int], c_grid: list[float] = PROBE_C_GRID) -> list[Candidate]:
    """L2 logistic regression on standardised activations; one candidate per (layer, C).

    acts: [n_layers, n_attempts, hidden], aligned with `layers`.
    """

    def make(c: float):
        return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))

    return [
        Candidate(name=f"layer={layer},C={c:g}", params={"layer": layer, "C": c}, X=acts[i], make=make(c))
        for i, layer in enumerate(layers)
        for c in c_grid
    ]
