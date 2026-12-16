"""Follow-up analyses of one report variant (agreed with the author 2026-11-29):

    python -m analyse.followups --config configs/aime_v1.yaml --position pre_answer

1. Added value: do the probe's activations add anything to the text (and to self-consistency)? Methods are
   combined by a logistic regression whose weights are learned inside each outer training fold only, from
   inner out-of-fold scores (nested stacking); the outer test fold is scored once.
2. Answer leakage in the text arm: TF-IDF retrained on the same text with every number and every \\boxed{}
   masked.
3. What the probe learned: how much its score tracks reasoning length; a probe trained after regressing length
   out of the activations (inside each training fold); and how well a linear map from activations predicts
   length (out-of-fold R^2 per layer, descriptive).

Run after analyse.report and analyse.baselines for the same variant. Uses their out-of-fold scores, folds and
chosen settings, recomputes the folds and refuses to run if they differ. Writes followups.{json,md} and
followup_scores.parquet next to them.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyse.data import load_attempts, load_position, n_layers
from analyse.evaluate import Candidate, bootstrap_ci, nested_cv, summarise
from analyse.methods import PROBE_C_GRID, tfidf_candidates
from analyse.splits import inner_folds, level_balanced_group_folds
from collect.grade import _boxed_spans
from common import REPO_ROOT, load_config, run_metadata

N_OUTER, N_INNER = 5, 4  # as in analyse.evaluate.nested_cv


# ---------------------------------------------------------------------------
# Building blocks (pure, tested)
# ---------------------------------------------------------------------------

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def mask_answers(text: str) -> str:
    """Replace the contents of every \\boxed{...} with BOXED, then every number with NUM."""
    for start, end, _ in reversed(_boxed_spans(text)):
        text = text[:start] + " BOXED " + text[end:]
    return _NUMBER.sub(" NUM ", text)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x - x.mean()


class ResidualiseLast(BaseEstimator, TransformerMixin):
    """Treat the last column as a nuisance variable: regress every other column on it (with intercept) using
    the training rows only, return the residuals and drop the nuisance column."""

    def fit(self, X, y=None):
        A = np.c_[np.ones(len(X)), X[:, -1]]
        self.coef_ = np.linalg.lstsq(A, X[:, :-1], rcond=None)[0]
        return self

    def transform(self, X):
        return X[:, :-1] - np.c_[np.ones(len(X)), X[:, -1]] @ self.coef_


def within_problem_spearman(a: np.ndarray, b: np.ndarray, problem_ids: np.ndarray) -> float:
    """Mean over problems of the Spearman correlation between a and b across that problem's attempts."""
    rs = []
    for pid in np.unique(problem_ids):
        m = problem_ids == pid
        if m.sum() >= 3 and np.ptp(a[m]) > 0 and np.ptp(b[m]) > 0:
            rs.append(spearmanr(a[m], b[m]).statistic)
    return float(np.mean(rs)) if rs else float("nan")


# ---------------------------------------------------------------------------
# Nested stacking
# ---------------------------------------------------------------------------

def nested_stack(
    components: dict[str, dict],
    y: np.ndarray,
    problem_ids: np.ndarray,
    levels: np.ndarray,
    fold: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Out-of-fold scores of a logistic-regression combination of several components.

    Each component is either
        {"oof": scores}                   a method already scored out of fold (the outer test-fold scores), plus
        {"fit": f}                        f(k, train_idx, score_idx) -> scores for score_idx from a model fitted
                                          on train_idx with outer fold k's chosen settings; or
        {"signal": x}                     a fixed per-attempt value (no model), e.g. length.
    For outer fold k the combiner is fitted on inner out-of-fold scores of the training set (inner folds as in
    nested_cv), and applied to the outer test fold. Every component is z-scored within each inner fold and
    within the test fold, so models fitted on different data are on one scale. No test label is used.
    """
    y = np.asarray(y).astype(int)
    out = np.full(len(y), np.nan)
    outer = level_balanced_group_folds(problem_ids, levels, N_OUTER, seed)
    for k, (train, test) in enumerate(outer):
        if not np.array_equal(np.sort(test), np.flatnonzero(fold == k)):
            raise AssertionError("outer folds differ from the report's folds")
        Z_train, y_train = [], []
        for tr, va in inner_folds(train, problem_ids, levels, N_INNER, seed + 1 + k):
            cols = []
            for c in components.values():
                v = c["fit"](k, tr, va) if "fit" in c else c["signal"][va]
                cols.append(zscore(logit(v) if "fit" in c else v))
            Z_train.append(np.column_stack(cols))
            y_train.append(y[va])
        comb = LogisticRegression(max_iter=1000).fit(np.vstack(Z_train), np.concatenate(y_train))
        cols = []
        for c in components.values():
            v = c["oof"][test] if "fit" in c else c["signal"][test]
            cols.append(zscore(logit(v) if "fit" in c else v))
        out[test] = comb.predict_proba(np.column_stack(cols))[:, 1]
    return out


def text_fitter(texts: np.ndarray, y: np.ndarray, chosen: list[dict]):
    def fit(k: int, tr: np.ndarray, sc: np.ndarray) -> np.ndarray:
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(C=chosen[k]["C"], max_iter=5000))
        return m.fit(texts[tr], y[tr]).predict_proba(texts[sc])[:, 1]
    return fit


def probe_fitter(acts: np.ndarray, layers: list[int], y: np.ndarray, chosen: list[dict]):
    def fit(k: int, tr: np.ndarray, sc: np.ndarray) -> np.ndarray:
        X = acts[layers.index(chosen[k]["layer"])]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=chosen[k]["C"], max_iter=5000))
        return m.fit(X[tr], y[tr]).predict_proba(X[sc])[:, 1]
    return fit


def residualised_probe_candidates(acts: np.ndarray, layers: list[int], nuisance: np.ndarray,
                                  c_grid: list[float] = PROBE_C_GRID) -> list[Candidate]:
    def make(c: float):
        return lambda: make_pipeline(ResidualiseLast(), StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    z = np.asarray(nuisance, dtype=np.float32).reshape(-1, 1)
    return [Candidate(name=f"layer={l},C={c:g}", params={"layer": l, "C": c}, X=np.hstack([acts[i], z]), make=make(c))
            for i, l in enumerate(layers) for c in c_grid]


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(config_path: Path, root: Path = REPO_ROOT, position: str = "pre_answer", n_boot: int | None = None,
        n_jobs: int = -1) -> Path:
    config = load_config(config_path)
    run_name = config["run_name"]
    variant = f"replay_{position}"
    out_dir = root / "results" / run_name / variant
    seed = int(config.get("analysis_seed", 0))
    n_boot = int(config.get("bootstrap_resamples", 2000)) if n_boot is None else n_boot

    attempts = load_attempts(root / "data" / run_name)
    act_dir = root / "activations" / run_name / "replay"
    layers = list(range(n_layers(act_dir)))
    acts, available = load_position(act_dir, position, attempts, layers)
    attempts = attempts[available].reset_index(drop=True)

    key = ["problem_id", "attempt_id"]
    preds = attempts[key].merge(pd.read_parquet(out_dir / "predictions.parquet"), on=key, how="left", validate="one_to_one")
    sig = attempts[key].merge(pd.read_parquet(out_dir / "baseline_signals.parquet").drop(columns=["correct", "fold"]),
                              on=key, how="left", validate="one_to_one")
    if preds["text_score"].isna().any() or sig["length"].isna().any():
        raise ValueError("run analyse.report and analyse.baselines for this variant first")
    chosen = json.loads((out_dir / "metrics.json").read_text())["chosen"]

    y = attempts["correct"].to_numpy().astype(int)
    pids = attempts["problem_id"].to_numpy()
    levels = attempts["level"].to_numpy()
    fold = preds["fold"].to_numpy()
    text_col = {"pre_answer": "text_pre_answer", "last_reasoning": "text_reasoning"}[position]
    texts = attempts[text_col].fillna("").to_numpy(dtype=object)
    loglen = np.log(sig["length"].to_numpy(dtype=float))

    text = {"fit": text_fitter(texts, y, chosen["text"]), "oof": preds["text_score"].to_numpy()}
    probe = {"fit": probe_fitter(acts, layers, y, chosen["probe"]), "oof": preds["probe_score"].to_numpy()}
    length = {"signal": loglen}
    sc = {"signal": sig["self_consistency"].to_numpy(dtype=float)}

    scores = {"text": text["oof"], "probe": probe["oof"], "length": None, "self_consistency": None}
    # single signals through the same stacker, so every method is scored the same way
    scores["length"] = nested_stack({"length": length}, y, pids, levels, fold, seed)
    scores["self_consistency"] = nested_stack({"sc": sc}, y, pids, levels, fold, seed)

    # 1. Added value
    combos = {
        "text+probe": {"text": text, "probe": probe},
        "text+length": {"text": text, "length": length},
        "probe+length": {"probe": probe, "length": length},
        "sc+text": {"sc": sc, "text": text},
        "sc+probe": {"sc": sc, "probe": probe},
        "sc+text+probe": {"sc": sc, "text": text, "probe": probe},
    }
    for name, comps in combos.items():
        scores[name] = nested_stack(comps, y, pids, levels, fold, seed)

    # 2. Masked text arm
    masked = np.array([mask_answers(t) for t in texts], dtype=object)
    tm = nested_cv(tfidf_candidates(list(masked)), y, pids, levels, seed=seed, n_jobs=n_jobs)
    assert np.array_equal(tm.fold, fold)
    scores["text_masked"] = tm.scores

    # 3. What the probe learned
    pr = nested_cv(residualised_probe_candidates(acts, layers, loglen), y, pids, levels, seed=seed, n_jobs=n_jobs)
    assert np.array_equal(pr.fold, fold)
    scores["probe_minus_length"] = pr.scores
    r2 = []
    for i, l in enumerate(layers):
        pred = np.full(len(y), np.nan)
        for k in range(N_OUTER):
            tr, te = fold != k, fold == k
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13))).fit(acts[i][tr], loglen[tr])
            pred[te] = m.predict(acts[i][te])
        r2.append({"layer": l, "r2_oof": float(1 - np.sum((loglen - pred) ** 2) / np.sum((loglen - loglen.mean()) ** 2))})

    probe_vs_length = {
        "spearman_all": float(spearmanr(preds["probe_score"], loglen).statistic),
        "spearman_within_problem": within_problem_spearman(preds["probe_score"].to_numpy(), loglen, pids),
        "text_spearman_all": float(spearmanr(preds["text_score"], loglen).statistic),
        "text_spearman_within_problem": within_problem_spearman(preds["text_score"].to_numpy(), loglen, pids),
    }

    order = ["length", "self_consistency", "text", "text_masked", "probe", "probe_minus_length", *combos]
    scores = {m: scores[m] for m in order}
    metrics = {
        "variant": variant,
        "meta": run_metadata(config, analysis={"script": "analyse.followups", "position": position, "seed": seed,
                                               "n_boot": n_boot}),
        "all": {m: summarise(y, s, pids, fold) for m, s in scores.items()},
        "chosen": {"text_masked": tm.chosen, "probe_minus_length": pr.chosen},
        "probe_vs_length": probe_vs_length,
        "length_from_activations_r2": r2,
        "ci": bootstrap_ci(y, scores, pids, fold, n_boot=n_boot, seed=seed),
    }
    pd.DataFrame({"problem_id": pids, "attempt_id": attempts["attempt_id"], "correct": y, "fold": fold,
                  **{m: s for m, s in scores.items()}}).to_parquet(out_dir / "followup_scores.parquet", index=False)
    (out_dir / "followups.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "followups.md").write_text(markdown(metrics))
    return out_dir


def markdown(m: dict) -> str:
    ci = m["ci"]

    def diff(b: str, a: str, metric: str) -> str:
        if f"{b} - {a}" in ci:
            lo, hi = ci[f"{b} - {a}"][metric]
        else:
            lo, hi = (-v for v in reversed(ci[f"{a} - {b}"][metric]))
        return f"[{lo:+.3f}, {hi:+.3f}]"

    s0 = next(iter(m["all"].values()))
    out = [f"# Follow-ups, {m['variant']}", "",
           f"{s0['n_attempts']} attempts, {s0['n_problems']} problems, {s0['n_mixed_problems']} with both correct "
           "and incorrect attempts. Brackets: 95% bootstrap CI over problems within folds.", "",
           "| method | AUROC (mean over folds) | within-problem AUROC |", "|---|---|---|"]
    for name, s in m["all"].items():
        c = ci[name]
        out.append(f"| {name} | {s['auroc']:.3f} [{c['auroc'][0]:.3f}, {c['auroc'][1]:.3f}] | "
                   f"{s['within_problem_auroc']:.3f} [{c['within_problem_auroc'][0]:.3f}, {c['within_problem_auroc'][1]:.3f}] |")
    out += ["", "## Key differences (paired)", "", "| comparison | fold mean | within-problem |", "|---|---|---|"]
    for b, a in [("text+probe", "text"), ("text+probe", "probe"), ("probe+length", "length"), ("text+length", "length"),
                 ("sc+probe", "self_consistency"), ("sc+text", "self_consistency"), ("sc+text+probe", "sc+text"),
                 ("text_masked", "text"), ("probe_minus_length", "probe"), ("probe_minus_length", "text_masked")]:
        out.append(f"| {b} − {a} | {diff(b, a, 'auroc')} | {diff(b, a, 'within_problem_auroc')} |")
    p = m["probe_vs_length"]
    best = max(m["length_from_activations_r2"], key=lambda r: r["r2_oof"])
    out += ["", "## Probe and length", "",
            f"- Spearman(probe score, log length): {p['spearman_all']:.3f} overall, {p['spearman_within_problem']:.3f} "
            "within problems (mean over problems).",
            f"- Spearman(text score, log length): {p['text_spearman_all']:.3f} overall, "
            f"{p['text_spearman_within_problem']:.3f} within problems.",
            f"- Log length from activations, out-of-fold R²: best layer {best['layer']} ({best['r2_oof']:.3f}); "
            "all layers in followups.json (descriptive; no choice depends on it).",
            "", "Combinations are logistic regressions fitted inside each outer training fold on inner out-of-fold "
            "scores. text_masked: numbers and \\boxed{} contents masked. probe_minus_length: log length regressed "
            "out of the activations inside each training fold.", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--position", default="pre_answer", choices=["pre_answer", "last_reasoning"])
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args(argv)
    out = run(args.config, args.root, args.position, n_jobs=args.n_jobs)
    print((out / "followups.md").read_text())


if __name__ == "__main__":
    main()
