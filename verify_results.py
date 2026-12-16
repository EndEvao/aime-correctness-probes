"""Rebuild the README comparisons from released out-of-fold predictions on CPU."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyse.evaluate import bootstrap_ci, summarise

ROOT = Path(__file__).resolve().parent / "results" / "aime_v1"
KEY = ["problem_id", "attempt_id"]


def verify(position, predictions, reference, intervals, methods, audit):
    rows = predictions.set_index(KEY)
    if not rows.index.is_unique:
        raise ValueError("Duplicate prediction identifiers")
    labels = audit.loc[rows.index]
    np.testing.assert_array_equal(rows.correct, labels.correct)
    if rows.groupby(level="problem_id").fold.nunique().max() != 1:
        raise ValueError("A problem spans multiple test folds")
    y = rows.correct.to_numpy(dtype=int)
    problems = rows.index.get_level_values("problem_id").to_numpy()
    folds = rows.fold.to_numpy()
    scores = {method: rows[method].to_numpy() for method in methods}
    ci = bootstrap_ci(y, scores, problems, folds)
    point = {m: summarise(y, s, problems, folds) for m, s in scores.items()}
    for metric in ("auroc", "within_problem_auroc"):
        for name, values in ci.items():
            np.testing.assert_allclose(values[metric], intervals[name][metric])
        for m in methods:
            np.testing.assert_allclose(point[m][metric], reference[m][metric])
        if len(methods) == 2:
            a, b = methods
            diff = point[b][metric] - point[a][metric]
            lo, hi = ci[f"{b} - {a}"][metric]
            print(f"{position:12} {metric:21} text {point[a][metric]:.3f}  probe {point[b][metric]:.3f}"
                  f"  difference {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        else:
            m = methods[0]
            lo, hi = ci[m][metric]
            print(f"{position:12} {metric:21} {m} {point[m][metric]:.3f} [{lo:.3f}, {hi:.3f}]")


def main():
    audit = pd.read_csv(ROOT / "attempt_audit.csv").set_index(KEY)
    if not audit.index.is_unique:
        raise ValueError("Duplicate audit identifiers")
    print(f"{len(audit)} attempts, {audit.correct.sum()} correct, {audit.hit_cap.sum()} capped")
    print(f"{audit.has_pre_answer.sum()} late prefixes, {audit.earlier_box_marker.sum()} with earlier boxes,"
          f" {audit.earlier_box_matches_final.sum()} with a matching earlier answer", flush=True)
    early = ROOT / "checkpoints" / "t02000"
    late = ROOT / "replay_pre_answer"
    metrics = json.loads(early.with_suffix(".json").read_text())
    verify("2k", pd.read_parquet(early.with_suffix(".parquet")), metrics["all"], metrics["ci"],
           ["text", "probe"], audit)
    metrics = json.loads((late / "metrics.json").read_text())
    rows = pd.read_parquet(late / "predictions.parquet")
    verify("Late", rows.rename(columns={"text_score": "text", "probe_score": "probe"}),
           metrics["all"], metrics["ci"]["all"], ["text", "probe"], audit)
    follow = json.loads((late / "followups.json").read_text())
    verify("Completed", pd.read_parquet(late / "followup_scores.parquet"), follow["all"],
           follow["ci"], ["self_consistency"], audit)


if __name__ == "__main__":
    main()
