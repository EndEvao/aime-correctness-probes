"""Capture tests. Offline: a fake tokenizer for positions, a tiny random Qwen3 for hook alignment."""

import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from collect.capture import LayerCapture, find_positions, load_layer, save_activations


class FakeTokenizer:
    """Each token id maps to a fixed string; </think> has its own id."""

    def __init__(self, pieces: list[str]):
        self.vocab = {p: i for i, p in enumerate(dict.fromkeys(pieces + ["</think>"]))}
        self.inv = {i: p for p, i in self.vocab.items()}

    def encode(self, pieces: list[str]) -> list[int]:
        return [self.vocab[p] for p in pieces]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.inv[i] for i in ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab[token]


TRACE = [
    "<think>", "\n", "So", " r", " =", " 3", ".\n\n",          # 0-6   step_end[0] at 6
    "θ", " is", " π/2", ".\n\n",                              # 7-10  step_end[1] at 10
    "**", "Final", " Answer", "**", "\n", "\\", "boxed",       # 11-17 marker starts at 11 -> pre_answer 10
    "{3}", ".\n",                                              # 18-19 last_reasoning 19
    "</think>", "\n\n", "Answer", " \\boxed", "{3}",           # 20-   after </think>: ignored
]


def positions(pieces):
    tok = FakeTokenizer(pieces)
    rows, info = find_positions(tok.encode(pieces), tok)
    return {(r["position_type"], r["step_idx"]): r["gen_idx"] for r in rows}, rows, info


def test_positions_on_typical_trace():
    pos, rows, info = positions(TRACE)
    assert pos == {("step_end", 0): 6, ("step_end", 1): 10, ("pre_answer", -1): 10, ("last_reasoning", -1): 19}
    assert info == {"finished_thinking": True, "n_reasoning_tokens": 20, "n_steps": 2, "pre_answer_gen_idx": 10}
    assert [r["before_answer"] for r in rows] == [True, True, True, False]


def test_nothing_captured_at_or_after_end_think():
    _, rows, info = positions(TRACE)
    assert max(r["gen_idx"] for r in rows) < info["n_reasoning_tokens"]


def test_boxed_without_final_answer_heading():
    pieces = ["<think>", "x", ".\n\n", "so", " \\", "boxed", "{1}", "\n", "</think>"]
    pos, _, _ = positions(pieces)
    assert pos[("pre_answer", -1)] == 3  # token before the one where "\boxed" starts
    assert pos[("last_reasoning", -1)] == 7


def test_marker_split_across_tokens_and_mid_token():
    pieces = ["<think>", "a", " so\\bo", "xed", "{1}", "\n", "</think>"]  # "\boxed" starts inside token 2
    pos, _, _ = positions(pieces)
    assert pos[("pre_answer", -1)] == 1


def test_uses_last_boxed_and_final_answer_before_it():
    pieces = ["<think>", "\\boxed", "{2}", " wait", ".\n\n", "**Final Answer**", " \\boxed", "{3}", "</think>"]
    pos, _, _ = positions(pieces)
    assert pos[("pre_answer", -1)] == 4


def test_unfinished_trace_has_no_last_reasoning():
    pieces = ["<think>", "a", ".\n\n", "b", " c"]
    pos, _, info = positions(pieces)
    assert info["finished_thinking"] is False
    assert pos == {("step_end", 0): 2}


def test_no_answer_marker_means_no_pre_answer():
    pieces = ["<think>", "a", ".\n\n", "b", "\n", "</think>"]
    pos, rows, _ = positions(pieces)
    assert ("pre_answer", -1) not in pos
    assert all(r["before_answer"] for r in rows)


@pytest.fixture(scope="module")
def tiny_model():
    cfg = Qwen3Config(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 0
    return model


def test_generation_capture_aligns_with_replay(tiny_model):
    """The k-th vector captured during generation must be the activation of generated token k."""
    prompt = torch.tensor([[5, 6, 7, 8]])
    cap = LayerCapture(tiny_model.model.layers)
    try:
        cap.start("generate")
        with torch.no_grad():
            seq = tiny_model.generate(prompt, max_new_tokens=12, do_sample=True, top_k=50)
        gen = cap.stop()
        n_gen = seq.shape[1] - prompt.shape[1]
        assert gen.shape == (3, n_gen - 1, 64)  # last sampled token is never fed back

        pos = torch.arange(prompt.shape[1], seq.shape[1] - 1)
        cap.start("replay", pos)
        with torch.no_grad():
            tiny_model.model(input_ids=seq, use_cache=False)
        rep = cap.stop()
    finally:
        cap.remove()
    cos = torch.nn.functional.cosine_similarity(gen, rep, dim=-1)
    assert cos.min() > 0.9999
    # an off-by-one would pair each token with its neighbour, which is far less similar
    shifted = torch.nn.functional.cosine_similarity(gen[:, 1:], rep[:, :-1], dim=-1)
    assert shifted.mean() < 0.99


def test_replay_is_deterministic(tiny_model):
    seq = torch.randint(0, 500, (1, 30))
    pos = torch.tensor([3, 10, 29])
    cap = LayerCapture(tiny_model.model.layers)
    try:
        outs = []
        for _ in range(2):
            cap.start("replay", pos)
            with torch.no_grad():
                tiny_model.model(input_ids=seq, use_cache=False)
            outs.append(cap.stop())
    finally:
        cap.remove()
    assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_save_load_roundtrip_is_bit_exact(tmp_path, dtype):
    acts = (torch.randn(3, 5, 64) * 300).to(dtype)
    index = pd.DataFrame({"row": range(5)})
    save_activations(tmp_path, acts, index, {"source": "test"})
    for layer in range(3):
        assert torch.equal(load_layer(tmp_path, layer), acts[layer])


def test_save_rejects_32bit(tmp_path):
    with pytest.raises(ValueError):
        save_activations(tmp_path, torch.randn(1, 2, 4), pd.DataFrame({"row": range(2)}), {})
