"""Collection stage end to end on CPU: tiny random Qwen3 + a small fake vocabulary in which step tokens,
</think> and \\boxed are common, so every capture path is exercised. Then merge, grade, and load for analysis."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from analyse.data import load_attempts, load_position
from collect.generate import Collector, shard_done
from collect.grade import grade_attempts
from collect.merge import merge
from common import read_jsonl

VOCAB = ["<|endoftext|>", "<|im_end|>", "<think>", "</think>", ".\n\n", "\n\n", " so", " x", " y", " =", " 3",
         "**Final Answer**", " \\boxed", "{3}", "{4}", "\n", " wait", " then", " a", " b", " c", " d", " e", " f"]


class FakeTokenizer:
    def __init__(self):
        self.ids = {t: i for i, t in enumerate(VOCAB)}

    def __len__(self):
        return len(VOCAB)

    def convert_tokens_to_ids(self, t):
        return self.ids[t]

    def decode(self, ids, skip_special_tokens=False):
        special = {0, 1, 2, 3}
        return "".join(VOCAB[i] for i in ids if not (skip_special_tokens and i in special))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return messages[0]["content"]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [6, 7, 8, 9, 2]}  # fixed prompt ending in <think>


CONFIG = {
    "run_name": "tiny", "model": {"id": "tiny", "revision": "none", "dtype": "bfloat16", "enable_thinking": True},
    "prompt_instruction": "box it", "attempts_per_problem": 4, "base_seed": 0,
    "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 60},
    "problems": ["test/a/1.json", "test/a/2.json", "test/a/3.json"],
}
PROBLEMS = [{"unique_id": p, "problem": "q", "answer": "3", "level": i + 1, "subject": "a"}
            for i, p in enumerate(CONFIG["problems"])]


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    root = tmp_path_factory.mktemp("collect")
    cfg = Qwen3Config(vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model.generation_config.eos_token_id = [1]
    model.generation_config.pad_token_id = 0
    collector = Collector(CONFIG, device="cpu", model=model, tokenizer=FakeTokenizer())
    for p in PROBLEMS:
        collector.process(p, root)
    return root, merge(CONFIG, root)


def test_shards_written_and_marked_done(collected):
    root, _ = collected
    assert all(shard_done(root, "tiny", p) for p in CONFIG["problems"])


def test_online_capture_matches_offline_positions(collected):
    root, check = collected
    assert check["capture_consistent_fraction"] == 1.0


def test_generation_activations_match_replay(collected):
    _, check = collected
    assert check["n_matched_rows"] > 20
    assert check["n_matched_rows"] == check["n_generation_rows"]  # every generation row has a replay twin
    assert check["cos_min_overall"] > 0.99


def test_attempt_records(collected):
    root, _ = collected
    a = read_jsonl(root / "data" / "tiny" / "attempts.jsonl")
    assert len(a) == 12 and set(a["batch_size"]) == {4}
    assert a.groupby("problem_id")["problem_seed"].nunique().eq(1).all()
    for r in a.itertuples():
        assert len(r.token_logprobs) == len(r.gen_ids)
        assert all(lp <= 0 for lp in r.token_logprobs)
        assert r.hit_cap == (not r.hit_eos)
        if isinstance(r.text_pre_answer, str):  # rule 5: the final answer block is not in the text arm's input
            assert r.reasoning.startswith(r.text_pre_answer)
            assert r.reasoning.rfind("\\boxed") >= len(r.text_pre_answer)


def test_nothing_captured_at_or_after_end_think(collected):
    root, _ = collected
    a = read_jsonl(root / "data" / "tiny" / "attempts.jsonl").set_index(["problem_id", "attempt_id"])
    for source in ("generation", "replay"):
        idx = pd.read_parquet(root / "activations" / "tiny" / source / "index.parquet")
        n_reason = a.loc[list(zip(idx.problem_id, idx.attempt_id)), "n_reasoning_tokens"].to_numpy()
        assert (idx["gen_idx"].to_numpy() < n_reason).all()


def test_seeded_rerun_is_identical(collected, tmp_path):
    root, _ = collected
    cfg = Qwen3Config(vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model.generation_config.eos_token_id = [1]
    model.generation_config.pad_token_id = 0
    Collector(CONFIG, device="cpu", model=model, tokenizer=FakeTokenizer()).process(PROBLEMS[0], tmp_path)
    first = read_jsonl(root / "shards" / "tiny" / "test__a__1.json" / "attempts.jsonl")
    again = read_jsonl(tmp_path / "shards" / "tiny" / "test__a__1.json" / "attempts.jsonl")
    assert first["gen_ids"].tolist() == again["gen_ids"].tolist()


def test_merged_run_feeds_grading_and_analysis(collected):
    root, _ = collected
    data = root / "data" / "tiny"
    a = read_jsonl(data / "attempts.jsonl")
    grade_attempts(a).to_json(data / "labels.jsonl", orient="records", lines=True)
    attempts = load_attempts(data)
    for position in ("pre_answer", "last_reasoning", "step_end"):
        if position == "step_end":
            continue  # many rows per attempt; not a single-position load
        acts, available = load_position(root / "activations" / "tiny" / "replay", position, attempts)
        assert acts.shape == (3, available.sum(), 32)
        assert np.isfinite(acts).all()
    meta = json.loads((root / "activations" / "tiny" / "replay" / "meta.json").read_text())
    assert meta["dtype"] == "torch.bfloat16" and meta["n_problems"] == 3


def test_merge_rejects_mixed_environments(collected, tmp_path):
    import shutil

    root, _ = collected
    shutil.copytree(root / "shards", tmp_path / "shards")
    f = tmp_path / "shards" / "tiny" / "test__a__2.json" / "attempts.jsonl"
    a = read_jsonl(f)
    a["env"] = [{**e, "gpu": "other-gpu"} for e in a["env"]]
    a.to_json(f, orient="records", lines=True)
    with pytest.raises(ValueError, match="more than one environment"):
        merge(CONFIG, tmp_path)


def test_subset_positions_keeps_exact_rows(collected, tmp_path):
    from collect.merge import subset_positions

    root, _ = collected
    src = root / "activations" / "tiny" / "replay"
    n = subset_positions(src, tmp_path / "sub", ["pre_answer", "last_reasoning"])
    full, sub = pd.read_parquet(src / "index.parquet"), pd.read_parquet(tmp_path / "sub" / "index.parquet")
    assert n == len(sub) == full["position_type"].isin(["pre_answer", "last_reasoning"]).sum()
    assert sub["row"].tolist() == list(range(n))
    for l in (0, 2):
        a = np.load(src / f"layer_{l:02d}.npy")[sub["source_row"].to_numpy()]
        assert np.array_equal(a, np.load(tmp_path / "sub" / f"layer_{l:02d}.npy"))
    meta = json.loads((tmp_path / "sub" / "meta.json").read_text())
    assert meta["n_rows"] == n and meta["subset_of_n_rows"] == len(full)


def test_merge_refuses_unfinished_run_unless_partial_allowed(collected, tmp_path):
    import shutil

    root, _ = collected
    shutil.copytree(root / "shards", tmp_path / "shards")
    (tmp_path / "shards" / "tiny" / "test__a__3.json" / "DONE").unlink()
    with pytest.raises(ValueError, match="1 of 3 problems have no finished shard"):
        merge(CONFIG, tmp_path)
    check = merge(CONFIG, tmp_path, allow_partial=True)
    assert check["missing_problems"] == ["test/a/3.json"] and check["n_problems"] == 2


@pytest.mark.parametrize("name, model", [
    ("NVIDIA A100 80GB PCIe", "A100-80GB"),
    ("NVIDIA A100-SXM4-80GB", "A100-80GB"),
    ("NVIDIA A100-SXM4-40GB", "A100-40GB"),
    ("NVIDIA H100 80GB HBM3", "H100-80GB-HBM3"),
    ("cpu", "cpu"),
])
def test_gpu_model_ignores_only_vendor_and_form_factor(name, model):
    from collect.merge import gpu_model

    assert gpu_model(name) == model


def test_merge_accepts_pcie_and_sxm4_boards_and_counts_them(collected, tmp_path):
    import shutil

    root, _ = collected
    shutil.copytree(root / "shards", tmp_path / "shards")
    for i, board in enumerate(["NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB", "NVIDIA A100-SXM4-80GB"], 1):
        f = tmp_path / "shards" / "tiny" / f"test__a__{i}.json" / "attempts.jsonl"
        a = read_jsonl(f)
        a["env"] = [{**e, "gpu": board} for e in a["env"]]
        a.to_json(f, orient="records", lines=True)
    check = merge(CONFIG, tmp_path)
    assert check["env"]["gpu_model"] == "A100-80GB"
    assert check["env"]["gpu_variants"] == {"NVIDIA A100-SXM4-80GB": 8, "NVIDIA A100 80GB PCIe": 4}


def test_merge_still_rejects_different_memory_size(collected, tmp_path):
    import shutil

    root, _ = collected
    shutil.copytree(root / "shards", tmp_path / "shards")
    for i, board in enumerate(["NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-40GB", "NVIDIA A100 80GB PCIe"], 1):
        f = tmp_path / "shards" / "tiny" / f"test__a__{i}.json" / "attempts.jsonl"
        a = read_jsonl(f)
        a["env"] = [{**e, "gpu": board} for e in a["env"]]
        a.to_json(f, orient="records", lines=True)
    with pytest.raises(ValueError, match="more than one environment"):
        merge(CONFIG, tmp_path)


def test_verify_shard_reproduces_stored_replay_bit_for_bit(collected):
    from collect.verify import verify_shard

    root, _ = collected
    cfg = Qwen3Config(vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
    torch.manual_seed(0)  # same weights as the fixture's model
    model = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).eval()
    r = verify_shard(model, root / "shards" / "tiny" / "test__a__1.json", current_gpu="cpu")
    assert r["n_rows"] > 0 and r["bit_identical"] and r["logprobs_identical"] and r["max_abs_diff"] == 0.0


def test_git_state_from_config_is_recorded(tmp_path):
    cfg = Qwen3Config(vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model.generation_config.eos_token_id = [1]
    model.generation_config.pad_token_id = 0
    git = {"commit": "abc123", "dirty": False}
    c = Collector({**CONFIG, "git": git}, device="cpu", model=model, tokenizer=FakeTokenizer())
    a = read_jsonl(c.process(PROBLEMS[0], tmp_path) / "attempts.jsonl")
    assert all(g == git for g in a["git"])


def test_write_layer_matches_plain_concatenation(tmp_path):
    from collect.merge import write_layer
    rng = np.random.default_rng(0)
    blocks = [rng.integers(-2**15, 2**15, size=(3, n, 5), dtype=np.int16) for n in (4, 1, 7)]
    files = []
    for i, b in enumerate(blocks):
        np.save(tmp_path / f"s{i}.npy", b)
        files.append(tmp_path / f"s{i}.npy")
    for layer in range(3):
        write_layer(tmp_path / f"layer_{layer}.npy", files, layer, 12, 5)
        got = np.load(tmp_path / f"layer_{layer}.npy")
        assert got.dtype == np.int16
        np.testing.assert_array_equal(got, np.concatenate([b[layer] for b in blocks]))
    with pytest.raises(AssertionError):
        write_layer(tmp_path / "bad.npy", files, 0, 11, 5)
