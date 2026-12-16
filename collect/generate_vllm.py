"""Option B, first half (claude.md: Generation engine): sample token ids with vLLM, nothing else.

The second half is `Collector.process_tokens` (collect/generate.py): Hugging Face replay of these ids, which
writes the usual shard with replay activations and raw log-probabilities. Grading and merging are unchanged.

    python -m collect.generate_vllm --config configs/vllm_bench.yaml        # sample (Linux + CUDA, vLLM installed)
    python -m collect.generate --config configs/vllm_bench.yaml --from-tokens   # replay, write shards
    On Modal both stages run from collect/modal_app.py when the config says `engine: vllm`.

    tokens/<run>/<problem>.json   one file per problem, written atomically; a problem with a file is not resampled

What carries over from the current engine
- Prompt ids come from the same `build_prompt_ids` (same tokenizer and chat template) and go to vLLM as ids,
  never as text. Replay checks again that they match.
- One request per problem with n = attempts_per_problem and the problem's seed (`common.problem_seed`).
- Sampling settings from the config, set explicitly; vLLM's own defaults and the model's generation_config
  defaults are not used. Stop tokens = the model's generation_config eos ids, as in Hugging Face `generate`.

What differs (recorded per attempt and in the report)
- Many problems run concurrently, so an attempt's batch neighbours vary and it cannot be regenerated exactly.
  The saved token ids are the authoritative record.
- No generation-time activations and no log-probabilities here; both come from replay.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable

from collect.generate import build_prompt_ids, shard_name
from common import REPO_ROOT, load_config, load_problems, problem_seed


def tokens_path(root: Path, run: str, problem_id: str) -> Path:
    return root / "tokens" / run / f"{shard_name(problem_id)}.json"


def read_tokens(root: Path, run: str, problem_id: str) -> dict:
    return json.loads(tokens_path(root, run, problem_id).read_text())


def write_atomic(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, path)


def sampling_kwargs(config: dict, seed: int, stop_token_ids: list[int]) -> dict[str, Any]:
    """Every vLLM SamplingParams field that affects sampling, set explicitly from the config."""
    s = config["sampling"]
    return {"n": config["attempts_per_problem"], "temperature": s["temperature"], "top_p": s["top_p"],
            "top_k": s["top_k"], "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
            "frequency_penalty": 0.0, "max_tokens": s["max_new_tokens"], "seed": seed,
            "stop_token_ids": stop_token_ids, "ignore_eos": False, "detokenize": False}


def finished_ids(output, eos_ids: set[int], max_tokens: int) -> tuple[list[int], bool]:
    """Generated ids of one vLLM completion, ending with the eos token when it stopped on one.
    Returns (ids, eos_appended). If vLLM reports a stop on an eos id but leaves that id out of token_ids, the
    id it reports (stop_reason) is appended and flagged, so hit_eos/hit_cap are derived the same way as for the
    current engine. Anything inconsistent raises rather than guessing."""
    ids = list(output.token_ids)
    if output.finish_reason == "length":
        if len(ids) != max_tokens or (ids and ids[-1] in eos_ids):
            raise ValueError(f"finish_reason 'length' but {len(ids)} tokens (cap {max_tokens})")
        return ids, False
    if output.finish_reason != "stop":
        raise ValueError(f"unexpected finish_reason {output.finish_reason!r}")
    if ids and ids[-1] in eos_ids:
        return ids, False
    if output.stop_reason in eos_ids:
        return ids + [output.stop_reason], True
    raise ValueError(f"finish_reason 'stop' without an eos token (stop_reason {output.stop_reason!r})")


def generate_tokens(config: dict, problems: list[dict], llm, tokenizer, make_params: Callable[..., Any],
                    eos_ids: set[int], gen_env: dict, max_model_len: int | None = None) -> list[dict]:
    """Sample all problems in one vLLM call (continuous batching). Returns one record per problem.
    `llm.generate(prompts, params_list)` follows vLLM's offline API; `make_params(**kwargs)` builds SamplingParams.
    If max_model_len is given, refuses any prompt that would leave less than the full token cap, so no attempt
    is silently cut short."""
    stop = sorted(eos_ids)
    max_tokens = config["sampling"]["max_new_tokens"]
    prompts, params, seeds = [], [], []
    for p in problems:
        seed = problem_seed(config["base_seed"], p["unique_id"])
        ids = build_prompt_ids(tokenizer, config, p["problem"])
        if max_model_len is not None and len(ids) + max_tokens > max_model_len:
            raise ValueError(f"{p['unique_id']}: prompt of {len(ids)} tokens + cap {max_tokens} exceeds "
                             f"max_model_len {max_model_len}")
        prompts.append({"prompt_token_ids": ids})
        params.append(make_params(**sampling_kwargs(config, seed, stop)))
        seeds.append(seed)
    t0 = time.time()
    results = llm.generate(prompts, params)
    seconds = round(time.time() - t0, 1)
    if len(results) != len(problems):
        raise ValueError(f"vLLM returned {len(results)} results for {len(problems)} prompts")

    records = []
    for p, prompt, seed, res in zip(problems, prompts, seeds, results):
        if list(res.prompt_token_ids) != prompt["prompt_token_ids"]:
            raise ValueError(f"{p['unique_id']}: vLLM changed the prompt ids")
        if len(res.outputs) != config["attempts_per_problem"]:
            raise ValueError(f"{p['unique_id']}: {len(res.outputs)} completions, expected {config['attempts_per_problem']}")
        outputs = []
        for o in sorted(res.outputs, key=lambda o: o.index):
            ids, appended = finished_ids(o, eos_ids, max_tokens)
            outputs.append({"gen_ids": ids, "finish_reason": o.finish_reason, "eos_appended": appended})
        records.append({
            "problem_id": p["unique_id"], "prompt_ids": prompt["prompt_token_ids"], "seed": seed,
            "outputs": outputs, "engine": "vllm", "gen_env": gen_env, "sampling": config["sampling"],
            "gen_seconds_chunk": seconds, "chunk_n_problems": len(problems),
            "model_id": config["model"]["id"], "revision": config["model"]["revision"],
        })
    return records


def vllm_environment(dtype: str) -> dict[str, Any]:
    import torch
    import transformers
    import vllm

    return {"gpu": torch.cuda.get_device_name(0), "vllm": vllm.__version__, "torch": torch.__version__,
            "transformers": transformers.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "dtype": dtype}


class VllmEngine:
    """Holds a vLLM model; `run` samples a list of problems and writes their tokens files."""

    def __init__(self, config: dict, max_prompt_tokens: int = 2048):
        """max_model_len = max_prompt_tokens + token cap; Qwen3-4B allows 40960 = 2048 + 38912 (Qwen's
        recommended output length). Longer prompts are refused in generate_tokens."""
        from transformers import AutoTokenizer, GenerationConfig
        from vllm import LLM

        m = config["model"]
        self.cfg = config
        self.tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"])
        eos = GenerationConfig.from_pretrained(m["id"], revision=m["revision"]).eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        v = config.get("vllm", {})
        self.max_model_len = max_prompt_tokens + config["sampling"]["max_new_tokens"]
        self.llm = LLM(model=m["id"], revision=m["revision"], tokenizer_revision=m["revision"], dtype=m["dtype"],
                       seed=config["base_seed"], generation_config="vllm",  # no defaults from the model's file
                       max_model_len=self.max_model_len,
                       gpu_memory_utilization=v.get("gpu_memory_utilization", 0.90),
                       max_num_seqs=v.get("max_num_seqs", 256))
        self.env = vllm_environment(m["dtype"])

    def run(self, problems: list[dict], root: Path) -> list[Path]:
        from vllm import SamplingParams

        records = generate_tokens(self.cfg, problems, self.llm, self.tok, SamplingParams, self.eos_ids, self.env,
                                  self.max_model_len)
        paths = []
        for r in records:
            path = tokens_path(root, self.cfg["run_name"], r["problem_id"])
            write_atomic(path, r)
            paths.append(path)
        return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--limit", type=int, default=0, help="sample at most this many pending problems")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if cfg.get("engine") != "vllm":
        raise SystemExit(f"{args.config} does not say `engine: vllm`")
    problems = load_problems(cfg["dataset"]).set_index("unique_id", drop=False)
    pending = [p for p in cfg["problems"] if not tokens_path(args.root, cfg["run_name"], p).exists()]
    if args.limit:
        pending = pending[: args.limit]
    print(f"{len(pending)} problems to sample ({len(cfg['problems']) - len(pending)} already sampled)")
    if pending:
        paths = VllmEngine(cfg).run([problems.loc[p].to_dict() for p in pending], args.root)
        print(f"wrote {len(paths)} tokens files under {args.root / 'tokens' / cfg['run_name']}")


if __name__ == "__main__":
    main()
