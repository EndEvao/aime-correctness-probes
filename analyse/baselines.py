"""Single-signal text baselines (claude.md: Text baselines), scored like the pilot methods.

    python -m analyse.baselines --config configs/aime_v1.yaml --position pre_answer [--exclude-capped]

Run after analyse.report for the same variant: it reads that variant's predictions.parquet (TF-IDF and probe
scores), recomputes the same outer folds, and scores every method on the same attempts and bootstrap draws.

Signals, each computed only from what the model had generated up to the probe position (rule 5), except
self-consistency, which by definition compares final answers across the 8 attempts:
    length          reasoning tokens up to and including the position
    hedging         hedge-lexicon matches per 1,000 words of that text (fixed list below, not tuned)
    mean_logprob    mean raw (untempered) log-probability of those tokens, from replay
    self_consistency share of the problem's other attempts whose final answer is equivalent (grader's rule)

Each signal is one feature; a logistic regression on it is fitted on the training folds, so only its direction
is learned from data, never from the test fold (rule 2).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyse.data import load_attempts, load_position
from analyse.evaluate import Candidate, bootstrap_ci, nested_cv, summarise
from collect.grade import is_equivalent
from common import REPO_ROOT, load_config, read_jsonl, run_metadata

# Fixed before scoring (2026-11-29), from common uncertainty markers in reasoning traces; not tuned on any run.
HEDGES = [
    r"wait", r"hmm+", r"maybe", r"perhaps", r"possibly", r"probably", r"might", r"not sure", r"unsure",
    r"i think", r"i guess", r"seems?", r"apparently", r"confus\w*", r"mistake\w*", r"double-check\w*",
    r"let me (?:re)?check", r"alternatively", r"actually", r"or maybe", r"unclear", r"doubt\w*",
]
_HEDGE_RE = re.compile(r"\b(?:" + "|".join(HEDGES) + r")\b", re.IGNORECASE)
SIGNALS = ["length", "hedging", "mean_logprob", "self_consistency"]


def position_end(attempts: pd.DataFrame, position: str) -> np.ndarray:
    """Number of generated tokens up to and including the position token."""
    if position == "pre_answer":
        return attempts["pre_answer_gen_idx"].to_numpy(dtype=float) + 1
    if position == "last_reasoning":
        return attempts["n_reasoning_tokens"].to_numpy(dtype=float)
    raise ValueError(position)


def hedge_rate(text: str) -> float:
    words = len(text.split())
    return 1000 * len(_HEDGE_RE.findall(text)) / words if words else 0.0


def mean_logprob(logprobs: list[float], n: float) -> float:
    k = int(n)
    return float(np.mean(logprobs[:k])) if k > 0 else float("nan")


def self_consistency(problem_ids: np.ndarray, answers: list[str | None]) -> np.ndarray:
    """For each attempt, the share of the other attempts of its problem whose answer is equivalent to its own,
    judged by the grader's own comparison (collect.grade.is_equivalent). An attempt without an answer agrees
    with nobody and scores 0."""
    out = np.zeros(len(answers))
    for pid in np.unique(problem_ids):
        idx = np.flatnonzero(problem_ids == pid)
        for i in idx:
            others = [j for j in idx if j != i]
            if answers[i] is None or not others:
                continue
            out[i] = np.mean([answers[j] is not None and is_equivalent(answers[i], answers[j]) for j in others])
    return out


def signals(attempts: pd.DataFrame, labels: pd.DataFrame, position: str) -> pd.DataFrame:
    """One column per signal, aligned with `attempts`. Self-consistency uses every attempt of a problem in
    `labels` (all 8), not only the ones scored."""
    text_col = {"pre_answer": "text_pre_answer", "last_reasoning": "text_reasoning"}[position]
    n = position_end(attempts, position)
    lab = labels.copy()
    lab["sc"] = self_consistency(lab["problem_id"].to_numpy(), [x if isinstance(x, str) else None for x in lab["extracted"]])
    sc = attempts[["problem_id", "attempt_id"]].merge(lab[["problem_id", "attempt_id", "sc"]], how="left",
                                                      on=["problem_id", "attempt_id"], validate="one_to_one")["sc"]
    return pd.DataFrame({
        "length": n,
        "hedging": attempts[text_col].fillna("").map(hedge_rate).to_numpy(),
        "mean_logprob": [mean_logprob(lp, k) for lp, k in zip(attempts["token_logprobs"], n)],
        "self_consistency": sc.to_numpy(),
    })


def signal_candidate(x: np.ndarray, name: str) -> list[Candidate]:
    return [Candidate(name=name, params={}, X=np.asarray(x, dtype=float).reshape(-1, 1),
                      make=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))]


def run(config_path: Path, root: Path = REPO_ROOT, position: str = "pre_answer", exclude_capped: bool = False,
        n_boot: int | None = None) -> Path:
    config = load_config(config_path)
    run_name = config["run_name"]
    variant = f"replay_{position}" + ("_nocap" if exclude_capped else "")
    out_dir = root / "results" / run_name / variant
    seed = int(config.get("analysis_seed", 0))
    n_boot = int(config.get("bootstrap_resamples", 2000)) if n_boot is None else n_boot

    # Same attempts as analyse.report: optional cap exclusion, then attempts that have the position
    attempts = load_attempts(root / "data" / run_name)
    if exclude_capped:
        attempts = attempts[~attempts["hit_cap"].astype(bool)].reset_index(drop=True)
    _, available = load_position(root / "activations" / run_name / "replay", position, attempts, layers=[0])
    attempts = attempts[available].reset_index(drop=True)

    preds = pd.read_parquet(out_dir / "predictions.parquet")
    merged = attempts[["problem_id", "attempt_id"]].merge(preds, on=["problem_id", "attempt_id"], how="left",
                                                          validate="one_to_one")
    if len(preds) != len(attempts) or merged["text_score"].isna().any():
        raise ValueError(f"{variant}: predictions.parquet does not cover the same attempts; rerun analyse.report")

    y = attempts["correct"].to_numpy().astype(int)
    pids = attempts["problem_id"].to_numpy()
    levels = attempts["level"].to_numpy()
    feats = signals(attempts, read_jsonl(root / "data" / run_name / "labels.jsonl"), position)

    scores = {}
    for s in SIGNALS:
        r = nested_cv(signal_candidate(feats[s].to_numpy(), s), y, pids, levels, seed=seed, n_jobs=1)
        if not np.array_equal(r.fold, merged["fold"].to_numpy()):
            raise AssertionError("baseline folds differ from the report's folds")
        scores[s] = r.scores
    scores["text"] = merged["text_score"].to_numpy()
    scores["probe"] = merged["probe_score"].to_numpy()
    fold = merged["fold"].to_numpy()

    strict = attempts["strict"].to_numpy()
    metrics = {
        "variant": variant,
        "meta": run_metadata(config, analysis={"script": "analyse.baselines", "position": position,
                                               "exclude_capped": exclude_capped, "seed": seed, "n_boot": n_boot}),
        "n_attempts": len(attempts),
        "hedges": HEDGES,
        "all": {m: summarise(y, s, pids, fold) for m, s in scores.items()},
        "strict_same_as_all": bool(strict.all()),
        "correlation_with_correct (descriptive, all data)": {s: float(np.corrcoef(feats[s], y)[0, 1]) for s in SIGNALS},
        "ci": bootstrap_ci(y, scores, pids, fold, n_boot=n_boot, seed=seed),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    feats.assign(problem_id=pids, attempt_id=attempts["attempt_id"].to_numpy(), correct=y, fold=fold) \
         .to_parquet(out_dir / "baseline_signals.parquet", index=False)
    (out_dir / "baselines.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "baselines.md").write_text(markdown(metrics))
    return out_dir


def markdown(m: dict) -> str:
    ci = m["ci"]
    a = m["all"][next(iter(m["all"]))]
    lines = [f"# Baselines, {m['variant']}", "",
             f"{a['n_attempts']} attempts, {a['n_problems']} problems; within-problem AUROC over "
             f"{a['n_mixed_problems']} problems with both correct and incorrect attempts. "
             "Brackets: 95% bootstrap CI over problems within folds.", "",
             "| method | AUROC (mean over folds) | within-problem AUROC | probe − method, fold mean | probe − method, within-problem |",
             "|---|---|---|---|---|"]
    fmt = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
    dfmt = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    for name, s in m["all"].items():
        d = ci.get(f"probe - {name}")
        lines.append(f"| {name} | {fmt(s['auroc'], ci[name]['auroc'])} | "
                     f"{fmt(s['within_problem_auroc'], ci[name]['within_problem_auroc'])} | "
                     f"{dfmt(d['auroc']) if d else '—'} | {dfmt(d['within_problem_auroc']) if d else '—'} |")
    lines += ["", "Self-consistency compares final answers across attempts; every other method sees only the "
              "reasoning up to the probe position.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--position", default="pre_answer", choices=["pre_answer", "last_reasoning"])
    ap.add_argument("--exclude-capped", action="store_true")
    args = ap.parse_args(argv)
    out = run(args.config, args.root, args.position, args.exclude_capped)
    print((out / "baselines.md").read_text())


if __name__ == "__main__":
    main()
