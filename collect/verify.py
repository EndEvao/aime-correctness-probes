"""Re-replay a finished shard on the current machine and compare with the stored replay, bit for bit.

Replay is deterministic for the same tokens, software and hardware. Running this on a different GPU board
than the one that wrote the shard (e.g. A100 PCIe vs SXM4) tests whether the boards are interchangeable
for our data (claude.md: Compute). Run via `modal run collect/modal_app.py ... ` (verification step).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from collect.capture import LayerCapture
from collect.replay import replay_attempt
from common import read_jsonl


def verify_shard(model, shard_dir: Path, current_gpu: str, max_attempts: int | None = None) -> dict:
    attempts = read_jsonl(shard_dir / "attempts.jsonl")
    index = pd.read_parquet(shard_dir / "replay_index.parquet")
    stored = np.load(shard_dir / "replay.npy")  # [n_layers, n_rows, hidden] int16 bits
    index["row"] = np.arange(len(index))

    n_rows = n_equal = 0
    max_abs, lp_equal = 0.0, True
    cap = LayerCapture(model.model.layers)
    try:
        for a in attempts.head(max_attempts).itertuples():
            rows = index[index["attempt_id"] == a.attempt_id]
            acts, logprobs = replay_attempt(model, cap, list(a.prompt_ids), list(a.gen_ids), rows["gen_idx"].tolist())
            new = acts.contiguous().view(torch.int16).numpy()
            old = stored[:, rows["row"].to_numpy()]
            n_rows += new.shape[1]
            n_equal += int((new == old).all(axis=(0, 2)).sum())
            if new.size:
                dtype = getattr(torch, a.env["dtype"].removeprefix("torch."))
                diff = (torch.from_numpy(new).view(dtype).float() - torch.from_numpy(np.ascontiguousarray(old)).view(dtype).float())
                max_abs = max(max_abs, float(diff.abs().max()))
            # Stored as JSON text with 15 decimal places (10 in shards written before that fix): rounding
            # error <= 5e-11. A real hardware difference in bf16 shows up around 1e-3, so 1e-9 separates them.
            lp_equal &= len(logprobs) == len(a.token_logprobs) and bool(
                np.allclose(logprobs, a.token_logprobs, rtol=0, atol=1e-9))
    finally:
        cap.remove()

    return {
        "problem_id": attempts["problem_id"].iloc[0],
        "stored_gpu": attempts["env"].iloc[0]["gpu"],
        "current_gpu": current_gpu,
        "same_board": attempts["env"].iloc[0]["gpu"] == current_gpu,
        "n_rows": n_rows,
        "bit_identical_rows": n_equal,
        "bit_identical": n_equal == n_rows,
        "max_abs_diff": max_abs,
        "logprobs_identical": bool(lp_equal),
    }
