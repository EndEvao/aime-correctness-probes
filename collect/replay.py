"""Replay: one forward pass over an attempt's saved token ids (never re-tokenised text).

Captures the residual stream at the given positions and the raw (untempered) log-probability of every
generated token. Deterministic for the same tokens, machine and library versions.
"""

from __future__ import annotations

import torch

from collect.capture import LayerCapture


@torch.no_grad()
def replay_attempt(
    model, cap: LayerCapture, prompt_ids: list[int], gen_ids: list[int], gen_positions: list[int], chunk: int = 1024
) -> tuple[torch.Tensor, list[float]]:
    """Returns (acts [n_layers, len(gen_positions), hidden] on CPU, log-probs of each generated token)."""
    device = next(model.parameters()).device
    seq = torch.tensor([prompt_ids + gen_ids], device=device)
    p = len(prompt_ids)
    cap.start("replay", torch.tensor([p + g for g in gen_positions], dtype=torch.long, device=device))
    hidden = model.model(input_ids=seq, use_cache=False).last_hidden_state[0]
    acts = cap.stop().cpu()

    logprobs: list[float] = []
    for s in range(p - 1, seq.shape[1] - 1, chunk):  # position s predicts token s + 1
        e = min(s + chunk, seq.shape[1] - 1)
        lp = torch.log_softmax(model.lm_head(hidden[s:e]).float(), dim=-1)
        logprobs += lp.gather(-1, seq[0, s + 1 : e + 1, None]).squeeze(-1).tolist()
    return acts, logprobs
