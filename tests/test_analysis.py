"""Analysis-stage tests on synthetic data: metrics, leakage guards, data loading, end-to-end report."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from analyse.data import aime_band, bits_to_float32, load_attempts, load_position
from analyse.evaluate import Candidate, bootstrap_ci, fold_mean_auroc, nested_cv, within_problem_auroc
from analyse.methods import probe_candidates
from collect.capture import save_activations


def lr_candidates(X):
    from sklearn.linear_model import LogisticRegression

    return [Candidate(name=f"C={c}", params={"C": c}, X=X, make=lambda c=c: LogisticRegression(C=c, max_iter=2000))
            for c in (0.01, 1.0)]


def synthetic(n_problems=40, attempts=8, hidden=16, signal=0.0, seed=0):
    rng = np.random.default_rng(seed)
    pids = np.repeat([f"p{i}" for i in range(n_problems)], attempts)
    levels = np.repeat(np.arange(n_problems) % 5 + 1, attempts)
    y = rng.integers(0, 2, len(pids))
    X = rng.normal(size=(len(pids), hidden))
    X[:, 0] += signal * (2 * y - 1)
    return X, y, pids, levels


# --- metrics ---------------------------------------------------------------

def test_within_problem_auroc_by_hand():
    y = np.array([1, 0, 1, 0, 1, 1, 0, 0])
    s = np.array([0.9, 0.1, 0.2, 0.8, 0.5, 0.5, 0.5, 0.5])
    pids = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    # a: correct above incorrect -> 1.0 ; b: inverted -> 0.0 ; c, d: not mixed -> excluded
    assert within_problem_auroc(y, s, pids) == (0.5, 2)


def test_within_problem_ties_count_half():
    assert within_problem_auroc(np.array([1, 0]), np.array([0.3, 0.3]), np.array(["a", "a"])) == (0.5, 1)


# --- bootstrap ---------------------------------------------------------------

def scored_data(n_problems=50, attempts=8, seed=0):
    rng = np.random.default_rng(seed)
    pids = np.repeat([f"p{i}" for i in range(n_problems)], attempts)
    fold = np.repeat(np.arange(n_problems) % 5, attempts)
    y = rng.integers(0, 2, len(pids))
    strong = y + rng.normal(scale=0.5, size=len(y))
    weak = y + rng.normal(scale=3.0, size=len(y))
    return y, {"weak": weak, "strong": strong}, pids, fold


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    y, scores, pids, fold = scored_data()
    ci = bootstrap_ci(y, scores, pids, fold, n_boot=300, seed=0)
    for m in ("weak", "strong"):
        lo, hi = ci[m]["auroc"]
        assert lo < fold_mean_auroc(y, scores[m], fold) < hi
        lo, hi = ci[m]["within_problem_auroc"]
        assert lo < within_problem_auroc(y, scores[m], pids)[0] < hi
    assert ci == bootstrap_ci(y, scores, pids, fold, n_boot=300, seed=0)


def test_bootstrap_paired_difference_detects_a_real_gap():
    y, scores, pids, fold = scored_data()
    ci = bootstrap_ci(y, scores, pids, fold, n_boot=300, seed=0)
    assert ci["strong - weak"]["auroc"][0] > 0  # whole interval above zero


def test_bootstrap_difference_of_identical_methods_is_zero():
    y, scores, pids, fold = scored_data()
    ci = bootstrap_ci(y, {"a": scores["weak"], "b": scores["weak"]}, pids, fold, n_boot=100, seed=0)
    assert ci["b - a"]["auroc"] == [0.0, 0.0]


def test_bootstrap_wider_with_fewer_problems():
    small = bootstrap_ci(*scored_data(n_problems=15), n_boot=300, seed=0)["weak"]["auroc"]
    large = bootstrap_ci(*scored_data(n_problems=150), n_boot=300, seed=0)["weak"]["auroc"]
    assert (small[1] - small[0]) > (large[1] - large[0])


# --- leakage guards ----------------------------------------------------------

def test_no_signal_gives_chance():
    from analyse.evaluate import fold_mean_auroc

    X, y, pids, levels = synthetic(n_problems=60, signal=0.0)
    r = nested_cv(lr_candidates(X), y, pids, levels, n_jobs=1)
    assert abs(fold_mean_auroc(y, r.scores, r.fold) - 0.5) < 0.08


def test_planted_signal_is_found():
    from analyse.evaluate import fold_mean_auroc

    X, y, pids, levels = synthetic(signal=1.5)
    r = nested_cv(lr_candidates(X), y, pids, levels, n_jobs=1)
    assert fold_mean_auroc(y, r.scores, r.fold) > 0.8
    assert not np.isnan(r.scores).any()


def test_problem_identity_does_not_leak():
    """Labels depend only on the problem; features identify the problem. An attempt-level split would
    score near 1.0 by memorising problems. Grouped splits must stay near chance."""
    from analyse.evaluate import fold_mean_auroc

    rng = np.random.default_rng(0)
    n_problems, attempts = 60, 8
    pids = np.repeat([f"p{i}" for i in range(n_problems)], attempts)
    levels = np.repeat(np.arange(n_problems) % 5 + 1, attempts)
    problem_label = rng.integers(0, 2, n_problems)
    y = np.repeat(problem_label, attempts)
    X = np.repeat(np.eye(n_problems), attempts, axis=0) + rng.normal(scale=0.01, size=(len(y), n_problems))
    r = nested_cv(lr_candidates(X), y, pids, levels, n_jobs=1)
    assert abs(fold_mean_auroc(y, r.scores, r.fold) - 0.5) < 0.15


def test_layer_selection_uses_validation_only():
    """Signal only in layer 2: selection should find it from inner folds alone."""
    X, y, pids, levels = synthetic(signal=0.0)
    acts = np.stack([np.random.default_rng(l).normal(size=X.shape) for l in range(3)])
    acts[2, :, 0] += 1.5 * (2 * y - 1)
    r = nested_cv(probe_candidates(acts, [0, 1, 2], c_grid=[0.1]), y, pids, levels, n_jobs=1)
    assert all(c["layer"] == 2 for c in r.chosen)


# --- data loading ------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bits_to_float32_matches_torch(dtype):
    t = (torch.randn(100) * 500).to(dtype)
    bits = t.view(torch.int16).numpy()
    np.testing.assert_array_equal(bits_to_float32(bits, str(dtype)), t.float().numpy())


def write_run(root, n_problems=20, attempts=4, hidden=8, n_layer=3, signal=2.0, seed=0):
    """A tiny collected run on disk, in the collection-stage format."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for i in range(n_problems):
        for a in range(attempts):
            correct = bool(rng.integers(0, 2))
            word = "therefore" if correct else "wait"
            rows.append({"problem_id": f"p{i:02d}", "attempt_id": a, "level": i % 5 + 1,
                         "text_pre_answer": f"so {word} we get {rng.integers(100)}",
                         "text_reasoning": f"so {word} we get it boxed", "hit_cap": a == 3 and i % 7 == 0})
            labels.append({"problem_id": f"p{i:02d}", "attempt_id": a, "correct": correct, "strict": i % 2 == 0})
    data = root / "data" / "tiny"
    data.mkdir(parents=True)
    pd.DataFrame(rows).to_json(data / "attempts.jsonl", orient="records", lines=True)
    pd.DataFrame(labels).to_json(data / "labels.jsonl", orient="records", lines=True)

    # activation rows deliberately shuffled, and one attempt missing its pre_answer
    index = []
    for r in rows:
        for ptype in ("pre_answer", "last_reasoning"):
            if ptype == "pre_answer" and r["problem_id"] == "p05" and r["attempt_id"] == 0:
                continue
            index.append({"problem_id": r["problem_id"], "attempt_id": r["attempt_id"], "position_type": ptype})
    index = pd.DataFrame(index).sample(frac=1, random_state=1).reset_index(drop=True)
    index.insert(0, "row", range(len(index)))
    y_of = {(l["problem_id"], l["attempt_id"]): l["correct"] for l in labels}
    acts = torch.randn(n_layer, len(index), hidden)
    for j, rec in index.iterrows():
        acts[1, j, 0] += signal * (2 * y_of[(rec.problem_id, rec.attempt_id)] - 1)
    save_activations(root / "activations" / "tiny" / "replay", acts.to(torch.bfloat16), index, {"source": "replay"})

    cfg = root / "tiny.yaml"
    cfg.write_text(yaml.safe_dump({"run_name": "tiny", "analysis_seed": 0}))
    return cfg, rows


def test_load_position_aligns_by_key(tmp_path):
    write_run(tmp_path)
    attempts = load_attempts(tmp_path / "data" / "tiny")
    acts, available = load_position(tmp_path / "activations" / "tiny" / "replay", "pre_answer", attempts)
    assert available.sum() == len(attempts) - 1
    missing = attempts[~available].iloc[0]
    assert (missing.problem_id, missing.attempt_id) == ("p05", 0)
    # the planted feature (layer 1, dim 0) must line up with each attempt's own label
    sign = np.sign(acts[1, :, 0])
    agree = (sign > 0) == attempts.loc[available, "correct"].to_numpy()
    assert agree.mean() > 0.9


def test_report_end_to_end(tmp_path):
    from analyse.report import run

    cfg, _ = write_run(tmp_path)
    out = run(cfg, root=tmp_path, n_jobs=1, n_boot=200)
    for name in ("predictions.parquet", "metrics.json", "table.md", "auroc.png", "meta.json"):
        assert (out / name).exists(), name
    m = json.loads((out / "metrics.json").read_text())
    assert m["counts"]["attempts_scored"] == 79 and m["counts"]["excluded_no_position"] == 1
    assert m["all"]["probe"]["auroc"] > 0.8  # planted signal in layer 1
    assert m["all"]["text"]["auroc"] > 0.8  # "therefore" vs "wait"
    preds = pd.read_parquet(out / "predictions.parquet")
    assert not preds[["text_score", "probe_score"]].isna().any().any()

    out2 = run(cfg, root=tmp_path, exclude_capped=True, n_jobs=1, n_boot=200)
    assert json.loads((out2 / "metrics.json").read_text())["counts"]["excluded_capped"] == 3


@pytest.mark.parametrize("pid, band", [
    ("aime/2022-I-1", 1), ("aime/2022-I-3", 1), ("aime/2022-I-4", 2), ("aime/2025-II-9", 3),
    ("aime/2023-II-10", 4), ("aime/2024-I-12", 4), ("aime/2024-I-13", 5), ("aime/2025-II-15", 5),
    ("aime/2025-II-16", None), ("omni_math/111", None), ("test/algebra/1.json", None),
])
def test_aime_band(pid, band):
    assert aime_band(pid) == band


def test_load_attempts_fills_aime_level_and_refuses_missing(tmp_path):
    def write(rows, labels):
        pd.DataFrame(rows).to_json(tmp_path / "attempts.jsonl", orient="records", lines=True)
        pd.DataFrame(labels).to_json(tmp_path / "labels.jsonl", orient="records", lines=True)
    lab = lambda pid: {"problem_id": pid, "attempt_id": 0, "correct": True, "strict": True}
    write([{"problem_id": "aime/2022-I-14", "attempt_id": 0, "level": None},
           {"problem_id": "test/a.json", "attempt_id": 0, "level": 3}], [lab("aime/2022-I-14"), lab("test/a.json")])
    assert dict(zip(*load_attempts(tmp_path)[["problem_id", "level"]].T.values)) == {"aime/2022-I-14": 5, "test/a.json": 3}
    write([{"problem_id": "omni_math/1", "attempt_id": 0, "level": None}], [lab("omni_math/1")])
    with pytest.raises(ValueError, match="no difficulty level"):
        load_attempts(tmp_path)


def test_baseline_signals_by_hand():
    from analyse.baselines import hedge_rate, mean_logprob, self_consistency
    assert hedge_rate("Wait, maybe this is wrong. Hmm.") == 1000 * 3 / 6
    assert hedge_rate("") == 0.0
    assert hedge_rate("awaiting a mightier proof") == 0.0          # whole words only
    assert mean_logprob([-1.0, -3.0, -100.0], 2) == -2.0               # only tokens up to the position
    pids = np.array(["a"] * 4 + ["b"] * 2)
    sc = self_consistency(pids, ["5", "5", r"\frac{10}{2}", None, "7", "8"])
    # "5", "5" and \frac{10}{2} are equivalent under the grader; None agrees with nobody
    assert sc[0] == sc[1] == sc[2] == pytest.approx(2 / 3)
    assert sc[3] == 0.0 and sc.tolist()[4:] == [0.0, 0.0]


def test_mask_answers():
    from analyse.followups import mask_answers
    t = r"so 29 + 96 = 125, the answer is \boxed{125}. Also \boxed{29 + 96 = \boxed{125}} and 3.5 and 1,000"
    m = mask_answers(t)
    assert not any(ch.isdigit() for ch in m)
    assert m.count("BOXED") == 2 and "NUM" in m and "answer is" in m


def test_residualise_last_removes_the_nuisance_on_training_rows():
    from analyse.followups import ResidualiseLast
    rng = np.random.default_rng(0)
    z = rng.normal(size=200)
    X = np.c_[3 * z[:, None] + rng.normal(size=(200, 4)), z]
    R = ResidualiseLast().fit(X).transform(X)
    assert R.shape == (200, 4)
    assert np.abs([np.corrcoef(R[:, j], z)[0, 1] for j in range(4)]).max() < 1e-8


def test_nested_stack_never_uses_test_labels():
    from analyse.followups import nested_stack
    from analyse.splits import level_balanced_group_folds
    rng = np.random.default_rng(1)
    pids = np.repeat([f"p{i}" for i in range(30)], 6)
    levels = np.repeat(np.arange(30) % 3, 6)
    y = rng.integers(0, 2, len(pids))
    x = y + rng.normal(size=len(y))
    fold = np.full(len(y), -1)
    for k, (_, te) in enumerate(level_balanced_group_folds(pids, levels, 5, 0)):
        fold[te] = k
    fit = lambda k, tr, sc: 1 / (1 + np.exp(-x[sc]))       # a "model" that ignores labels
    comps = lambda: {"m": {"fit": fit, "oof": 1 / (1 + np.exp(-x))}, "s": {"signal": -x}}
    a = nested_stack(comps(), y, pids, levels, fold, seed=0)
    y2 = y.copy(); y2[fold == 0] = 1 - y2[fold == 0]          # flip only the test fold's labels
    b = nested_stack(comps(), y2, pids, levels, fold, seed=0)
    assert np.allclose(a[fold == 0], b[fold == 0])
    assert not np.isnan(a).any()


def test_within_problem_spearman():
    from analyse.followups import within_problem_spearman
    pids = np.array(["a"] * 4 + ["b"] * 4)
    a = np.array([1, 2, 3, 4, 1, 2, 3, 4.0])
    assert within_problem_spearman(a, a, pids) == pytest.approx(1.0)
    assert within_problem_spearman(a, np.r_[a[:4], -a[4:]], pids) == pytest.approx(0.0)
