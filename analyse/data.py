"""Load a collected run for analysis. CPU only: reads files, never loads the model.

Contract with the collection stage (collect/generate.py, collect/grade.py, collect/merge.py):

data/<run>/attempts.jsonl
    one row per attempt, at least: problem_id, attempt_id, level, text_pre_answer, text_reasoning, hit_cap
    text_pre_answer = reasoning text up to and including the pre_answer token (rule 5: no answer block)
    text_reasoning  = reasoning text up to and including the last_reasoning token (the token before </think>)
data/<run>/labels.jsonl
    one row per attempt: problem_id, attempt_id, correct (bool), strict (bool)
activations/<run>/<source>/          source = "replay" or "generation"
    layer_00.npy ... layer_NN.npy    int16 bit patterns, [n_rows, hidden]
    index.parquet                    row, problem_id, attempt_id, position_type, step_idx, gen_idx, token_idx, ...
    meta.json                        includes "dtype" ("torch.bfloat16" or "torch.float16")
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import read_jsonl

KEY = ["problem_id", "attempt_id"]


def load_attempts(data_dir: Path) -> pd.DataFrame:
    """Attempts joined with labels, one row per attempt, sorted by (problem_id, attempt_id)."""
    attempts = read_jsonl(data_dir / "attempts.jsonl")
    labels = read_jsonl(data_dir / "labels.jsonl")
    for name, df in (("attempts", attempts), ("labels", labels)):
        if df.duplicated(KEY).any():
            raise ValueError(f"duplicate (problem_id, attempt_id) in {name}")
    merged = attempts.merge(labels[KEY + ["correct", "strict"]], on=KEY, how="left", validate="one_to_one")
    if merged["correct"].isna().any():
        raise ValueError(f"{merged['correct'].isna().sum()} attempts have no label")
    merged["correct"] = merged["correct"].astype(bool)
    merged["strict"] = merged["strict"].astype(bool)
    if "level" not in merged:
        merged["level"] = np.nan
    if merged["level"].isna().any():
        merged["level"] = merged["level"].where(merged["level"].notna(), merged["problem_id"].map(aime_band))
    if merged["level"].isna().any():
        raise ValueError(f"no difficulty level for {merged.loc[merged['level'].isna(), 'problem_id'].iloc[0]}")
    return merged.sort_values(KEY).reset_index(drop=True)


def aime_band(problem_id: str) -> int | None:
    """Difficulty band used as the fold-balancing level for AIME (author's choice, 2026-11-29). AIME has no
    levels, but problems 1-15 of each contest run roughly from easiest to hardest, an external label that
    does not use the model's results: 1-3 -> 1, 4-6 -> 2, 7-9 -> 3, 10-12 -> 4, 13-15 -> 5.
    None for anything that is not an AIME problem id."""
    m = re.fullmatch(r"aime/\d{4}-(?:I|II)-(\d+)", problem_id)
    if not m or not 1 <= int(m.group(1)) <= 15:
        return None
    return (int(m.group(1)) - 1) // 3 + 1


def bits_to_float32(bits: np.ndarray, dtype: str) -> np.ndarray:
    """int16 bit patterns (as saved by collect.capture.save_activations) -> float32, without torch."""
    dtype = dtype.removeprefix("torch.")
    if dtype == "bfloat16":  # bf16 is the top 16 bits of a float32
        return (bits.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if dtype == "float16":
        return bits.view(np.float16).astype(np.float32)
    raise ValueError(f"unsupported dtype {dtype}")


def n_layers(act_dir: Path) -> int:
    return len(sorted(act_dir.glob("layer_*.npy")))


def load_position(
    act_dir: Path, position_type: str, attempts: pd.DataFrame, layers: list[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Activations at one position type, aligned to the rows of `attempts`.

    Returns (acts [n_layers, n_available, hidden] float32, available [len(attempts)] bool).
    Attempts without that position (e.g. no answer marker -> no pre_answer) are marked unavailable.
    """
    index = pd.read_parquet(act_dir / "index.parquet")
    sel = index[index["position_type"] == position_type]
    if sel.duplicated(KEY).any():
        raise ValueError(f"more than one {position_type} row for some attempts")
    merged = attempts[KEY].merge(sel[KEY + ["row"]], on=KEY, how="left", validate="one_to_one")
    available = merged["row"].notna().to_numpy()
    rows = merged.loc[available, "row"].astype(int).to_numpy()

    dtype = json.loads((act_dir / "meta.json").read_text())["dtype"]
    layers = list(range(n_layers(act_dir))) if layers is None else layers
    acts = np.stack(
        [bits_to_float32(np.load(act_dir / f"layer_{l:02d}.npy", mmap_mode="r")[rows], dtype) for l in layers]
    )
    return acts, available
