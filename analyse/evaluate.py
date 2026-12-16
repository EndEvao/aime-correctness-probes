"""Nested cross-validation and metrics.

Selection (layer, C) happens on inner validation folds only (rule 2); the outer test fold is scored once
by the refitted winner. Every attempt gets exactly one out-of-fold score per method.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from analyse.splits import inner_folds, level_balanced_group_folds


@dataclass
class Candidate:
    name: str
    params: dict[str, Any]
    X: np.ndarray  # features for all attempts (rows aligned with y); object array for text
    make: Callable[[], Any]  # returns a fresh, unfitted sklearn estimator with predict_proba


@dataclass
class CVResult:
    scores: np.ndarray  # out-of-fold P(correct), one per attempt
    fold: np.ndarray  # outer fold of each attempt
    chosen: list[dict[str, Any]]  # winning params per outer fold
    val_auroc: list[dict[str, float]] = field(default_factory=list)  # per outer fold: candidate name -> mean inner AUROC


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def fold_mean_auroc(y: np.ndarray, s: np.ndarray, fold: np.ndarray) -> float:
    """Mean of per-outer-fold AUROCs. Headline metric.

    Pooling out-of-fold scores across folds mixes models whose intercepts track their training base
    rate, which is anti-correlated with the test fold's base rate; on null data that biases pooled
    AUROC below 0.5 (tests/test_analysis.py::test_problem_identity_does_not_leak). Each per-fold AUROC
    uses a single model, so it has no such offset.
    """
    y, s, fold = map(np.asarray, (y, s, fold))
    per_fold = [auroc(y[fold == k], s[fold == k]) for k in np.unique(fold)]
    per_fold = [a for a in per_fold if not np.isnan(a)]
    return float(np.mean(per_fold)) if per_fold else float("nan")


def within_problem_auroc(y: np.ndarray, s: np.ndarray, problem_ids: np.ndarray) -> tuple[float, int]:
    """Mean over problems that have both correct and incorrect attempts of the within-problem AUROC,
    i.e. how often a correct attempt is ranked above an incorrect attempt of the same problem (ties = 1/2).
    Each eligible problem counts equally. Returns (mean, number of eligible problems)."""
    y, s, problem_ids = map(np.asarray, (y, s, problem_ids))
    per_problem = []
    for pid in np.unique(problem_ids):
        m = problem_ids == pid
        if 0 < y[m].sum() < m.sum():
            per_problem.append(roc_auc_score(y[m], s[m]))
    return (float(np.mean(per_problem)) if per_problem else float("nan")), len(per_problem)


def _fit_score(c: Candidate, y: np.ndarray, tr: np.ndarray, va: np.ndarray) -> float:
    if not 0 < y[tr].sum() < len(tr):
        return float("nan")
    model = c.make().fit(c.X[tr], y[tr])
    return auroc(y[va], model.predict_proba(c.X[va])[:, 1])


def nested_cv(
    candidates: list[Candidate],
    y: np.ndarray,
    problem_ids: np.ndarray,
    levels: np.ndarray,
    n_outer: int = 5,
    n_inner: int = 4,
    seed: int = 0,
    n_jobs: int = -1,
) -> CVResult:
    y = np.asarray(y).astype(int)
    problem_ids, levels = np.asarray(problem_ids), np.asarray(levels)
    scores = np.full(len(y), np.nan)
    fold = np.full(len(y), -1)
    chosen, val_auroc = [], []

    for k, (train, test) in enumerate(level_balanced_group_folds(problem_ids, levels, n_outer, seed)):
        inner = inner_folds(train, problem_ids, levels, n_inner, seed + 1 + k)
        jobs = [(ci, tr, va) for ci in range(len(candidates)) for tr, va in inner]
        results = Parallel(n_jobs=n_jobs)(delayed(_fit_score)(candidates[ci], y, tr, va) for ci, tr, va in jobs)
        per_cand = np.array(results).reshape(len(candidates), len(inner))
        with warnings.catch_warnings():  # all-NaN rows (single-class inner folds) are handled below
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_val = np.nanmean(per_cand, axis=1)
        best = int(np.nanargmax(mean_val)) if np.isfinite(mean_val).any() else 0

        model = candidates[best].make().fit(candidates[best].X[train], y[train])
        scores[test] = model.predict_proba(candidates[best].X[test])[:, 1]
        fold[test] = k
        chosen.append({"fold": k, "name": candidates[best].name, **candidates[best].params,
                       "val_auroc": float(mean_val[best])})
        val_auroc.append({c.name: float(v) for c, v in zip(candidates, mean_val)})

    return CVResult(scores=scores, fold=fold, chosen=chosen, val_auroc=val_auroc)


def summarise(y: np.ndarray, s: np.ndarray, problem_ids: np.ndarray, fold: np.ndarray) -> dict[str, Any]:
    wp, n_wp = within_problem_auroc(y, s, problem_ids)
    return {
        "auroc": fold_mean_auroc(y, s, fold),
        "auroc_pooled": auroc(y, s),
        "within_problem_auroc": wp,
        "n_attempts": int(len(y)),
        "n_problems": int(len(np.unique(problem_ids))),
        "n_mixed_problems": n_wp,
        "accuracy": float(np.mean(y)),
    }


def bootstrap_ci(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    problem_ids: np.ndarray,
    fold: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, dict[str, list[float]]]:
    """Percentile CIs from a bootstrap over problems (claude.md: Confidence intervals).

    Each resample redraws problems with replacement within each outer fold, keeping all attempts of a
    problem together; a problem drawn k times gets weight k. All methods are evaluated on the same draws,
    so the CI for a difference is paired. No refitting: intervals reflect which test problems we drew.

    scores: method name -> out-of-fold scores. Returns {name: {"auroc": [lo, hi], "within_problem_auroc": [lo, hi]}}
    plus "<b> - <a>" entries for every ordered pair of methods (later minus earlier).
    """
    y, problem_ids, fold = np.asarray(y).astype(int), np.asarray(problem_ids), np.asarray(fold)
    names = list(scores)
    problems, attempt_problem = np.unique(problem_ids, return_inverse=True)
    problem_fold = np.zeros(len(problems), dtype=int)
    problem_fold[attempt_problem] = fold

    # Per-problem within-problem AUROC never changes under resampling, only its weight does
    per_problem = {m: np.full(len(problems), np.nan) for m in names}
    for j in range(len(problems)):
        m_ = attempt_problem == j
        if 0 < y[m_].sum() < m_.sum():
            for m in names:
                per_problem[m][j] = roc_auc_score(y[m_], scores[m][m_])
    eligible = ~np.isnan(per_problem[names[0]])

    rng = np.random.default_rng(seed)
    draws = {m: {"auroc": [], "within_problem_auroc": []} for m in names}
    folds = np.unique(fold)
    for _ in range(n_boot):
        weight = np.zeros(len(problems))
        for k in folds:
            in_fold = np.flatnonzero(problem_fold == k)
            weight[in_fold] = np.bincount(rng.integers(0, len(in_fold), len(in_fold)), minlength=len(in_fold))
        w_attempt = weight[attempt_problem]
        w_elig = weight * eligible
        for m in names:
            per_fold = []
            for k in folds:
                sel = (fold == k) & (w_attempt > 0)
                if 0 < y[sel].sum() < sel.sum():
                    per_fold.append(roc_auc_score(y[sel], scores[m][sel], sample_weight=w_attempt[sel]))
            draws[m]["auroc"].append(np.mean(per_fold) if per_fold else np.nan)
            draws[m]["within_problem_auroc"].append(
                np.nansum(per_problem[m] * w_elig) / w_elig.sum() if w_elig.sum() else np.nan
            )

    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2

    def interval(values) -> list[float]:
        return [float(v) for v in np.nanpercentile(values, [lo, hi])]

    out = {m: {metric: interval(v) for metric, v in d.items()} for m, d in draws.items()}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            out[f"{b} - {a}"] = {
                metric: interval(np.array(draws[b][metric]) - np.array(draws[a][metric])) for metric in draws[a]
            }
    return out
