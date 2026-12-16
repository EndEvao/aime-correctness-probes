"""The statement must be extracted exactly, and the new arms must use it without seeing held-out problems."""

import numpy as np
import pandas as pd
import pytest

from analyse.evaluate import fold_mean_auroc, nested_cv
from analyse.problem_text import block_candidates, evaluate, problem_statement
from analyse.splits import level_balanced_group_folds

INSTR = "Please reason step by step, and put your final answer within \\boxed{}."


def test_statement_is_everything_between_the_template_and_the_instruction():
    prompt = f"<|im_start|>user\nFind $x$.\n\nGiven $x=1$.\n\n{INSTR}<|im_end|>\n<|im_start|>assistant\n"
    assert problem_statement(prompt, INSTR) == "Find $x$.\n\nGiven $x=1$."
    with pytest.raises(ValueError):
        problem_statement(prompt + "<think>", INSTR)
    with pytest.raises(ValueError):
        problem_statement("Find x.", INSTR)


def toy(seed=0, n=40):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        hard = p % 2
        for k in range(4):
            rows.append({"problem_id": f"p{p:02d}", "attempt_id": k, "level": p % 3,
                         "correct": bool(rng.random() < (0.2 if hard else 0.8)),
                         "problem_text": f"unique{p} " + ("geometry circle" if hard else "algebra polynomial")})
    return pd.DataFrame(rows), rng


def test_min_df_drops_words_that_identify_one_problem():
    a, _ = toy()
    model = block_candidates(list(a["problem_text"]), None, problem_min_df=5)[0].make()
    X = block_candidates(list(a["problem_text"]), None, problem_min_df=5)[0].X
    model.fit(X, a["correct"].astype(int))
    vocab = model[0].named_transformers_["problem"].vocabulary_
    assert "geometry" in vocab and not any(w.startswith("unique") for w in vocab)


def test_problem_arm_finds_difficulty_but_is_exactly_half_within_problems():
    a, rng = toy()
    y, pids, lv = a["correct"].to_numpy().astype(int), a["problem_id"].to_numpy(), a["level"].to_numpy()
    fold = np.empty(len(a), dtype=int)
    for k, (_, test) in enumerate(level_balanced_group_folds(pids, lv, 5, 0)):
        fold[test] = k
    texts = [" ".join(f"w{i}" for i in rng.integers(0, 9, 15)) for _ in range(len(a))]
    old = {m: rng.random(len(a)) for m in ("text", "mean_logprob", "probe")}
    m, preds = evaluate(a, list(a["problem_text"]), texts, old, fold, seed=0, n_boot=20, n_jobs=1)
    assert m["all"]["problem"]["auroc"] > 0.7
    assert m["all"]["problem"]["within_problem_auroc"] == 0.5
    assert m["all"]["problem+text"]["auroc"] > 0.65
    assert np.array_equal(preds["probe"], old["probe"])         # existing scores are passed through untouched
    assert m["problem_min_df"] == 5
    with pytest.raises(AssertionError):
        evaluate(a, list(a["problem_text"]), texts, old, (fold + 1) % 5, seed=0, n_boot=5, n_jobs=1)


def test_text_block_is_used():
    a, _ = toy()
    y = a["correct"].to_numpy().astype(int)
    texts = ["good path here" if c else "bad path here" for c in y]
    r = nested_cv(block_candidates(["same words"] * len(a), texts, 5), y, a["problem_id"].to_numpy(),
                  a["level"].to_numpy(), seed=0, n_jobs=1)
    # ranking, not a 0.5 cutoff: ties between C values go to the smallest C, whose scores are not calibrated
    assert fold_mean_auroc(y, r.scores, r.fold) == 1.0
