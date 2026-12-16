"""Activation capture: which positions, how to hook the layers, how to store the result.

Shared by generation-time capture and replay so both use exactly the same position rules.
Rules follow claude.md (Fixed decisions: activation positions, step definition, activation storage).
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

END_THINK = "</think>"
STEP_MARKER = "\n\n"
FINAL_ANSWER_MARKER = "**Final Answer**"
BOXED_MARKER = "\\boxed"


def find_positions(gen_ids: list[int], tok) -> tuple[list[dict], dict]:
    """Capture positions, as indices into gen_ids (generated tokens only, prompt excluded).

    step_end        every token inside <think> whose text contains a blank line
    pre_answer      last token before the final-answer block inside <think>: before the last
                    "**Final Answer**" that precedes the last "\\boxed", else before the last "\\boxed"
    last_reasoning  the token just before </think>

    `tok` needs `decode(list[int]) -> str` and `convert_tokens_to_ids(str) -> int`.
    """
    end_id = tok.convert_tokens_to_ids(END_THINK)
    finished = end_id in gen_ids
    n_reason = gen_ids.index(end_id) if finished else len(gen_ids)

    # Decode token by token and keep each token's char offset, so a char position maps back to a token
    # exactly. (A multi-byte character split across tokens decodes to replacement chars; the markers we
    # search for are ASCII, so they are never affected.)
    pieces = [tok.decode([t]) for t in gen_ids[:n_reason]]
    starts = np.cumsum([0] + [len(p) for p in pieces[:-1]]).tolist() if pieces else []
    text = "".join(pieces)

    rows = []
    n_steps = 0
    for i, piece in enumerate(pieces):
        if STEP_MARKER in piece:
            rows.append({"position_type": "step_end", "step_idx": n_steps, "gen_idx": i})
            n_steps += 1

    pre_answer = None
    b = text.rfind(BOXED_MARKER)
    if b >= 0:
        f = text.rfind(FINAL_ANSWER_MARKER, 0, b)
        cut_char = f if f >= 0 else b
        token_with_cut = bisect.bisect_right(starts, cut_char) - 1
        if token_with_cut >= 1:
            pre_answer = token_with_cut - 1
            rows.append({"position_type": "pre_answer", "step_idx": -1, "gen_idx": pre_answer})
    if finished and n_reason > 0:
        rows.append({"position_type": "last_reasoning", "step_idx": -1, "gen_idx": n_reason - 1})

    for r in rows:
        r["before_answer"] = pre_answer is None or r["gen_idx"] <= pre_answer
    info = {
        "finished_thinking": finished,
        "n_reasoning_tokens": n_reason,
        "n_steps": n_steps,
        "pre_answer_gen_idx": pre_answer,
    }
    return rows, info


class LayerCapture:
    """Forward hooks on every decoder layer, recording the residual stream after that layer.

    mode "generate": during model.generate with a KV cache, each decode step feeds exactly one token, so the
                     k-th captured vector is the activation for generated token k. The prompt pass is skipped.
                     Single sequence only (batch size 1).
    mode "replay":   one forward pass over the whole sequence; keeps only rows at `positions`.
    """

    def __init__(self, layers):
        self.mode: str | None = None
        self.positions: torch.Tensor | None = None
        self.buf: list[list[torch.Tensor]] = [[] for _ in layers]
        self.handles = [layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(layers)]

    def _hook(self, i: int):
        def fn(module, args, output):
            h = output[0] if isinstance(output, tuple) else output  # [batch, seq, hidden]
            if self.mode == "generate" and h.shape[1] == 1:
                self.buf[i].append(h[0, -1].detach().clone())
            elif self.mode == "replay":
                self.buf[i].append(h[0, self.positions].detach().clone())

        return fn

    def start(self, mode: str, positions: torch.Tensor | None = None) -> None:
        if mode not in ("generate", "replay"):
            raise ValueError(mode)
        if mode == "replay" and positions is None:
            raise ValueError("replay needs positions")
        self.mode, self.positions = mode, positions
        self.buf = [[] for _ in self.buf]

    def stop(self) -> torch.Tensor:
        """Returns [n_layers, n_rows, hidden]."""
        join = torch.stack if self.mode == "generate" else torch.cat
        out = torch.stack([join(b) for b in self.buf])
        self.mode, self.positions, self.buf = None, None, [[] for _ in self.buf]
        return out

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def step_token_table(tok, vocab_size: int) -> torch.Tensor:
    """Boolean [vocab_size]: True where the token's own text contains a blank line (the step rule).
    Uses the same per-token decode as find_positions, so online and offline step detection agree."""
    table = torch.zeros(vocab_size, dtype=torch.bool)
    for i in range(min(vocab_size, len(tok))):
        if STEP_MARKER in tok.decode([i]):
            table[i] = True
    return table


class OnlineCapture:
    """Generation-time capture for a batch, keeping only positions identifiable as tokens arrive
    (claude.md: Batched capture memory):

    step_end        the fed token is a step token and its sequence has not reached </think>
    last_reasoning  the token fed one step before </think> (kept from a one-step buffer)

    A pre-hook on the embedding layer sees each step's input ids; layer hooks then keep the matching rows.
    During a decode step every sequence feeds one token, so decode step k feeds generated token k.
    """

    def __init__(self, model, is_step: torch.Tensor, end_think_id: int):
        self.is_step, self.end_id = is_step, end_think_id
        inner = model.model
        self.n_layers = len(inner.layers)
        self.active = False
        self.handles = [inner.embed_tokens.register_forward_pre_hook(self._on_embed)]
        self.handles += [layer.register_forward_hook(self._on_layer(i)) for i, layer in enumerate(inner.layers)]

    def start(self, batch_size: int) -> None:
        self.active, self.k = True, -1
        self.done = torch.zeros(batch_size, dtype=torch.bool, device=self.is_step.device)
        self.n_steps = [0] * batch_size
        self.rows: list[dict] = []
        self.vecs: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        self.prev: list[torch.Tensor | None] = [None] * self.n_layers
        self.decode_step, self.step_idx, self.last_idx = False, None, None

    def _on_embed(self, module, args):
        if not self.active:
            return
        ids = args[0]
        self.decode_step = ids.shape[1] == 1
        if not self.decode_step:  # prompt pass
            return
        self.k += 1
        tok = ids[:, 0]
        is_end = (tok == self.end_id) & ~self.done
        is_step = self.is_step[tok] & ~self.done & ~is_end
        steps = torch.nonzero(is_step).flatten()
        lasts = torch.nonzero(is_end).flatten() if self.k >= 1 else steps[:0]
        self.done |= is_end
        self.step_idx = steps if len(steps) else None
        self.last_idx = lasts if len(lasts) else None
        for b in steps.tolist():
            self.rows.append({"attempt_id": b, "position_type": "step_end", "step_idx": self.n_steps[b], "gen_idx": self.k})
            self.n_steps[b] += 1
        for b in lasts.tolist():
            self.rows.append({"attempt_id": b, "position_type": "last_reasoning", "step_idx": -1, "gen_idx": self.k - 1})

    def _on_layer(self, i: int):
        def fn(module, args, output):
            if not (self.active and self.decode_step):
                return
            h = (output[0] if isinstance(output, tuple) else output)[:, -1]  # [batch, hidden]
            if self.step_idx is not None:
                self.vecs[i].append(h[self.step_idx].detach().clone())
            if self.last_idx is not None:
                self.vecs[i].append(self.prev[i][self.last_idx].detach().clone())
            self.prev[i] = h

        return fn

    def stop(self) -> tuple[torch.Tensor | None, list[dict]]:
        """Returns ([n_layers, n_rows, hidden] or None if nothing captured, rows in matching order)."""
        acts = torch.stack([torch.cat(v) for v in self.vecs]) if self.rows else None
        rows = self.rows
        self.active, self.vecs, self.prev = False, [], []
        return acts, rows

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def save_activations(out_dir: Path, acts: torch.Tensor, index: pd.DataFrame, meta: dict) -> None:
    """acts [n_layers, n_rows, hidden] in a 16-bit dtype. Saves the exact bit pattern as int16, one file per layer,
    plus index.parquet (one row per activation row) and meta.json (must include "dtype")."""
    if acts.element_size() != 2:
        raise ValueError(f"expected a 16-bit dtype (bf16/fp16), got {acts.dtype}")
    if len(index) != acts.shape[1]:
        raise ValueError(f"index has {len(index)} rows, activations have {acts.shape[1]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    bits = acts.contiguous().view(torch.int16).cpu().numpy()
    for layer in range(bits.shape[0]):
        np.save(out_dir / f"layer_{layer:02d}.npy", bits[layer])
    index.to_parquet(out_dir / "index.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps({**meta, "dtype": str(acts.dtype)}, indent=2))


def load_layer(out_dir: Path, layer: int) -> torch.Tensor:
    """Inverse of save_activations for one layer: [n_rows, hidden] in the original dtype."""
    dtype_name = json.loads((out_dir / "meta.json").read_text())["dtype"].removeprefix("torch.")
    return torch.from_numpy(np.load(out_dir / f"layer_{layer:02d}.npy")).view(getattr(torch, dtype_name))
