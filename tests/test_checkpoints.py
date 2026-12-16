"""Checkpoint selection decides what each method is allowed to see, so the cases are explicit."""

import json

import numpy as np
import pandas as pd
import pytest

from analyse.checkpoints import FIRST_STEP, load_rows, run_checkpoint, select_rows


def make(steps: list[int], pre_answer: float, n_reasoning: int, aid: int = 0, first_row: int = 0):
    index = pd.DataFrame({"row": range(first_row, first_row + len(steps)), "problem_id": "p", "attempt_id": aid,
                          "position_type": "step_end", "step_idx": range(len(steps)), "gen_idx": steps})
    return index, {"problem_id": "p", "attempt_id": aid, "pre_answer_gen_idx": pre_answer, "n_reasoning_tokens": n_reasoning}


def test_takes_last_step_end_at_or_before_t():
    index, a = make([9, 99, 199, 300], pre_answer=500, n_reasoning=520)
    at = lambda t: select_rows(index, pd.DataFrame([a]), t)["gen_idx"].tolist()
    assert at(100) == [99]          # exactly 100 tokens generated
    assert at(99) == [9]            # the step ending at token 100 is not visible yet
    assert at(250) == [199]
    assert at(FIRST_STEP) == [9]
    assert at(5) == []              # no step has ended yet


def test_finished_attempts_drop_out_and_capped_ones_stay():
    i1, done = make([9, 99], pre_answer=150, n_reasoning=160, aid=0)
    i2, capped = make([9, 120, 900], pre_answer=np.nan, n_reasoning=1000, aid=1, first_row=2)
    attempts, index = pd.DataFrame([done, capped]), pd.concat([i1, i2])
    assert select_rows(index, attempts, 150)["attempt_id"].tolist() == [0, 1]
    assert select_rows(index, attempts, 151)["attempt_id"].tolist() == [1]   # pre_answer is token 151: reached
    assert select_rows(index, attempts, 950)["gen_idx"].tolist() == [900]


def test_never_selects_a_position_at_or_after_the_answer():
    index, a = make([9, 99, 150], pre_answer=150, n_reasoning=400)
    for t in (10, 100, 151, 300):
        assert (select_rows(index, pd.DataFrame([a]), t)["gen_idx"] < 150).all()


def test_subset_rows_round_trip(tmp_path):
    from collect.merge import subset_rows
    src, bits = tmp_path / "src", np.arange(40, dtype=np.int16).reshape(10, 4)
    src.mkdir()
    np.save(src / "layer_00.npy", bits)
    pd.DataFrame({"row": range(10), "problem_id": "p", "attempt_id": 0}).to_parquet(src / "index.parquet")
    (src / "meta.json").write_text(json.dumps({"dtype": "torch.float16"}))
    assert subset_rows(src, tmp_path / "d", np.array([1, 4, 8])) == 3
    got = load_rows(tmp_path / "d", np.array([8, 1]), [0])           # order follows the request
    assert np.array_equal(got[0], bits[[8, 1]].view(np.float16).astype(np.float32))
    with pytest.raises(KeyError):
        load_rows(tmp_path / "d", np.array([2]), [0])


def test_methods_see_only_tokens_up_to_the_checkpoint():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(30):
        for k in range(4):
            rows.append({"problem_id": f"p{p:02d}", "attempt_id": k, "level": p % 3, "correct": bool(rng.integers(0, 2)),
                         "hit_cap": False, "gen_ids": list(range(50)), "token_logprobs": list(-rng.random(50))})
    attempts = pd.DataFrame(rows)
    sel = attempts[["problem_id", "attempt_id"]].assign(gen_idx=19, checkpoint=20)
    seen = []
    def decode(ids):
        seen.append(list(ids))
        return "wait maybe token words here " + " ".join(f"w{i}" for i in rng.integers(0, 9, 20))
    acts = rng.normal(size=(1, len(attempts), 6)).astype(np.float32)
    m, preds = run_checkpoint(attempts, sel, acts, [0], decode, seed=0, n_boot=20, n_jobs=1)
    assert len(seen) == len(attempts) and all(s == list(range(20)) for s in seen)
    # changing everything after the checkpoint changes no score of the non-text signals or the probe
    later = attempts.assign(token_logprobs=[lp[:20] + [-99.0] * 30 for lp in attempts["token_logprobs"]])
    _, preds2 = run_checkpoint(later, sel, acts, [0], lambda ids: "same words for all of them", seed=0, n_boot=20, n_jobs=1)
    for c in ("length", "mean_logprob", "probe"):
        assert np.allclose(preds[c], preds2[c])
    assert m["n_attempts"] == 120
