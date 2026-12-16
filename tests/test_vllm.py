"""Option B (vLLM generation + Hugging Face replay) end to end on CPU, with a fake vLLM that samples from the
same tiny random Qwen3 as test_collect.py. vLLM itself is not installed locally; the 5-problem benchmark on
Modal checks the real engine."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from collect.generate import Collector, build_prompt_ids, shard_done
from collect.generate_vllm import finished_ids, generate_tokens, read_tokens, sampling_kwargs, tokens_path, write_atomic
from collect.grade import grade_attempts
from collect.merge import merge
from common import problem_seed, read_jsonl
from .test_collect import CONFIG as HF_CONFIG
from .test_collect import PROBLEMS, VOCAB, FakeTokenizer

CONFIG = {**HF_CONFIG, "run_name": "tiny_vllm", "engine": "vllm"}
EOS = 1
GEN_ENV = {"gpu": "cpu", "vllm": "fake", "torch": torch.__version__, "transformers": "x", "python": "3",
           "platform": "test", "dtype": "bfloat16"}


def tiny_model():
    cfg = Qwen3Config(vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model.generation_config.eos_token_id = [EOS]
    model.generation_config.pad_token_id = 0
    return model


class FakeLLM:
    """vLLM's offline API shape: generate(prompts, params) -> [RequestOutput(prompt_token_ids, outputs)].
    drop_eos_for: (problem index, completion index) pairs where the eos id is left out of token_ids and only
    reported as stop_reason, to exercise that path."""

    def __init__(self, model, drop_eos_for=()):
        self.model, self.drop = model, set(drop_eos_for)
        self.calls = []

    def generate(self, prompts, params):
        self.calls.append((prompts, params))
        results = []
        for i, (pr, sp) in enumerate(zip(prompts, params)):
            torch.manual_seed(sp.seed)
            ids = pr["prompt_token_ids"]
            out = self.model.generate(torch.tensor([ids] * sp.n), attention_mask=torch.ones(sp.n, len(ids), dtype=torch.long),
                                      do_sample=True, max_new_tokens=sp.max_tokens, pad_token_id=0)
            completions = []
            for j in range(sp.n):
                gen = out[j, len(ids):].tolist()
                if EOS in gen:
                    gen = gen[: gen.index(EOS) + 1]
                    reason, stop_reason = "stop", None
                    if (i, j) in self.drop:
                        gen, stop_reason = gen[:-1], EOS
                else:
                    reason, stop_reason = "length", None
                completions.append(SimpleNamespace(index=j, token_ids=gen, finish_reason=reason, stop_reason=stop_reason))
            results.append(SimpleNamespace(prompt_token_ids=list(ids), outputs=completions[::-1]))  # any order
        return results


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    root = tmp_path_factory.mktemp("vllm")
    model = tiny_model()
    llm = FakeLLM(model, drop_eos_for=[(0, 0), (1, 2)])
    records = generate_tokens(CONFIG, PROBLEMS, llm, FakeTokenizer(), SimpleNamespace, {EOS}, GEN_ENV)
    for r in records:
        write_atomic(tokens_path(root, CONFIG["run_name"], r["problem_id"]), r)
    collector = Collector(CONFIG, device="cpu", model=model, tokenizer=FakeTokenizer())
    for p in PROBLEMS:
        collector.process_tokens(p, read_tokens(root, CONFIG["run_name"], p["unique_id"]), root)
    return root, merge(CONFIG, root), llm


def test_sampling_parameters_come_from_config_only():
    kw = sampling_kwargs(CONFIG, seed=7, stop_token_ids=[1, 5])
    s = CONFIG["sampling"]
    assert (kw["temperature"], kw["top_p"], kw["top_k"], kw["max_tokens"]) == (s["temperature"], s["top_p"], s["top_k"], s["max_new_tokens"])
    assert kw["n"] == CONFIG["attempts_per_problem"] and kw["seed"] == 7 and kw["stop_token_ids"] == [1, 5]
    assert kw["repetition_penalty"] == 1.0 and kw["min_p"] == 0.0 and kw["presence_penalty"] == 0.0


def test_one_request_per_problem_with_problem_seed_and_pipeline_prompt(collected):
    _, _, llm = collected
    prompts, params = llm.calls[0]  # all problems in one call
    assert len(prompts) == len(PROBLEMS)
    for p, pr, sp in zip(PROBLEMS, prompts, params):
        assert pr["prompt_token_ids"] == build_prompt_ids(FakeTokenizer(), CONFIG, p["problem"])
        assert sp.seed == problem_seed(CONFIG["base_seed"], p["unique_id"])


def test_tokens_files_and_shards_written(collected):
    root, _, _ = collected
    for p in PROBLEMS:
        r = read_tokens(root, CONFIG["run_name"], p["unique_id"])
        assert r["engine"] == "vllm" and len(r["outputs"]) == CONFIG["attempts_per_problem"]
        assert shard_done(root, CONFIG["run_name"], p["unique_id"])
    shard = root / "shards" / CONFIG["run_name"] / "test__a__1.json"
    assert not (shard / "generation.npy").exists() and (shard / "replay.npy").exists()


def test_attempt_records(collected):
    root, check, _ = collected
    a = read_jsonl(root / "data" / CONFIG["run_name"] / "attempts.jsonl")
    assert len(a) == 12 and set(a["engine"]) == {"vllm"}
    assert a["capture_consistent"].isna().all() and a["gen_seconds_batch"].isna().all()
    for r in a.itertuples():
        assert len(r.token_logprobs) == len(r.gen_ids) and all(lp <= 0 for lp in r.token_logprobs)
        assert r.hit_cap == (r.finish_reason == "length") == (not r.hit_eos)
        assert r.gen_env == GEN_ENV
    assert check["eos_appended"] == int(a["eos_appended"].sum())


def test_eos_left_out_by_engine_is_restored_and_flagged(collected):
    root, check, _ = collected
    o = read_tokens(root, CONFIG["run_name"], PROBLEMS[0]["unique_id"])["outputs"][0]
    assert o["finish_reason"] == "stop" and o["eos_appended"] and o["gen_ids"][-1] == EOS  # fixed by seed
    assert check["eos_appended"] >= 1 and check["hit_cap"] >= 1  # both stop paths and the cap are exercised


def test_merge_has_replay_only_and_no_generation_check(collected):
    root, check, _ = collected
    assert check["engine"] == "vllm" and check["capture_consistent_fraction"] is None
    assert "replay_ok" not in check and check["gen_env"]["vllm"] == "fake"
    assert not (root / "activations" / CONFIG["run_name"] / "generation").exists()
    meta = json.loads((root / "activations" / CONFIG["run_name"] / "replay" / "meta.json").read_text())
    assert meta["engine"] == "vllm" and meta["n_problems"] == 3
    assert (root / "results" / CONFIG["run_name"] / "merge_check.json").exists()


def test_grading_runs_on_vllm_attempts(collected):
    root, _, _ = collected
    a = read_jsonl(root / "data" / CONFIG["run_name"] / "attempts.jsonl")
    labels = grade_attempts(a)
    assert len(labels) == 12 and labels["correct"].isin([True, False]).all()


def test_replay_of_vllm_tokens_is_deterministic(collected, tmp_path):
    root, _, _ = collected
    pid = PROBLEMS[0]["unique_id"]
    Collector(CONFIG, device="cpu", model=tiny_model(), tokenizer=FakeTokenizer()).process_tokens(
        PROBLEMS[0], read_tokens(root, CONFIG["run_name"], pid), tmp_path)
    name = "test__a__1.json"
    a = np.load(root / "shards" / CONFIG["run_name"] / name / "replay.npy")
    b = np.load(tmp_path / "shards" / CONFIG["run_name"] / name / "replay.npy")
    assert np.array_equal(a, b)


def test_process_tokens_refuses_a_different_prompt(collected, tmp_path):
    root, _, _ = collected
    r = read_tokens(root, CONFIG["run_name"], PROBLEMS[0]["unique_id"])
    r["prompt_ids"] = r["prompt_ids"][:-1]
    c = Collector(CONFIG, device="cpu", model=tiny_model(), tokenizer=FakeTokenizer())
    with pytest.raises(ValueError, match="prompt ids"):
        c.process_tokens(PROBLEMS[0], r, tmp_path)


def test_process_tokens_refuses_a_different_seed(collected, tmp_path):
    root, _, _ = collected
    r = read_tokens(root, CONFIG["run_name"], PROBLEMS[0]["unique_id"])
    r["seed"] += 1
    c = Collector(CONFIG, device="cpu", model=tiny_model(), tokenizer=FakeTokenizer())
    with pytest.raises(ValueError, match="seed"):
        c.process_tokens(PROBLEMS[0], r, tmp_path)


def test_merge_refuses_mixed_engines(collected, tmp_path):
    root, _, _ = collected
    shutil.copytree(root / "shards", tmp_path / "shards")
    f = tmp_path / "shards" / CONFIG["run_name"] / "test__a__2.json" / "attempts.jsonl"
    a = read_jsonl(f)
    a["engine"] = "transformers"
    a.to_json(f, orient="records", lines=True)
    with pytest.raises(ValueError, match="more than one generation engine"):
        merge(CONFIG, tmp_path)


def test_merge_refuses_mixed_vllm_environments(collected, tmp_path):
    root, _, _ = collected
    shutil.copytree(root / "shards", tmp_path / "shards")
    f = tmp_path / "shards" / CONFIG["run_name"] / "test__a__2.json" / "attempts.jsonl"
    a = read_jsonl(f)
    a["gen_env"] = [{**e, "vllm": "other"} for e in a["gen_env"]]
    a.to_json(f, orient="records", lines=True)
    with pytest.raises(ValueError, match="more than one environment"):
        merge(CONFIG, tmp_path)


@pytest.mark.parametrize("ids, reason, stop_reason, expected", [
    ([5, 6, EOS], "stop", None, ([5, 6, EOS], False)),
    ([5, 6], "stop", EOS, ([5, 6, EOS], True)),
    ([5] * 4, "length", None, ([5] * 4, False)),
])
def test_finished_ids(ids, reason, stop_reason, expected):
    o = SimpleNamespace(token_ids=ids, finish_reason=reason, stop_reason=stop_reason)
    assert finished_ids(o, {EOS}, max_tokens=4) == expected


@pytest.mark.parametrize("ids, reason, stop_reason", [
    ([5, 6], "stop", None),          # stopped, but no eos anywhere
    ([5, 6], "length", None),        # 'length' before the cap
    ([5, 6], "abort", None),
])
def test_finished_ids_rejects_inconsistent_outputs(ids, reason, stop_reason):
    o = SimpleNamespace(token_ids=ids, finish_reason=reason, stop_reason=stop_reason)
    with pytest.raises(ValueError):
        finished_ids(o, {EOS}, max_tokens=4)


def test_prompt_too_long_for_the_cap_is_refused():
    llm = FakeLLM(tiny_model())
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        generate_tokens(CONFIG, PROBLEMS[:1], llm, FakeTokenizer(), SimpleNamespace, {EOS}, GEN_ENV,
                        max_model_len=CONFIG["sampling"]["max_new_tokens"] + 4)  # prompt is 5 tokens
    assert llm.calls == []  # nothing sampled
