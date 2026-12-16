"""Stage 1, per problem: sample all attempts as one batch with generation-time capture, then replay each
attempt, and write one self-contained shard. Runs anywhere (Modal, Kaggle, local); collect/modal_app.py
only wraps it.

Generation engine (claude.md: Generation engine). `process` is the current engine (Hugging Face `generate`
with online capture). `process_tokens` is the second half of option B: it takes token ids already sampled by
vLLM (collect/generate_vllm.py), replays them and writes the same shard, without generation-time activations.

    python -m collect.generate --config configs/dev.yaml               # local / Kaggle / Colab
    python -m collect.generate --config configs/dev.yaml --dtype float16 --limit 1   # e.g. on a T4
    python -m collect.generate --config configs/vllm_bench.yaml --from-tokens         # option B, replay stage

Shard layout (merged later by collect/merge.py):
    shards/<run>/<problem>/attempts.jsonl
    shards/<run>/<problem>/{generation,replay}.npy           int16 bits, [n_layers, n_rows, hidden]
    shards/<run>/<problem>/{generation,replay}_index.parquet
    shards/<run>/<problem>/DONE                               written last; shards without it are redone
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from collect.capture import END_THINK, LayerCapture, OnlineCapture, find_positions, step_token_table
from collect.replay import replay_attempt
from common import REPO_ROOT, git_state, load_config, load_problems, problem_seed


def clean_level(level) -> int | float | None:
    """MATH levels are integers, Omni-MATH difficulties can be 7.5, AIME and OlympiadBench have none."""
    if level is None or level != level:  # None or NaN
        return None
    level = float(level)
    return int(level) if level.is_integer() else level


def shard_name(problem_id: str) -> str:
    return problem_id.replace("/", "__")


def shard_done(root: Path, run: str, problem_id: str) -> bool:
    return (root / "shards" / run / shard_name(problem_id) / "DONE").exists()


def environment(device: str, dtype: torch.dtype) -> dict[str, Any]:
    import transformers

    gpu = torch.cuda.get_device_name(0) if device == "cuda" else device
    return {"gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "platform": platform.platform(), "dtype": str(dtype)}


def build_prompt_ids(tok, config: dict, problem_text: str) -> list[int]:
    """Prompt token ids: problem, blank line, instruction, through the model's chat template. Shared by both
    generation engines so their prompts are identical."""
    content = f"{problem_text}\n\n{config['prompt_instruction']}"
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True,
                                   enable_thinking=config["model"].get("enable_thinking", True))
    return list(tok(text, add_special_tokens=False)["input_ids"])


class Collector:
    """Holds the model; `process` handles one problem end to end."""

    def __init__(self, config: dict, device: str | None = None, dtype: torch.dtype | None = None,
                 model=None, tokenizer=None):
        self.cfg = config
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = dtype or getattr(torch, config["model"]["dtype"])
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            m = config["model"]
            tokenizer = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"])
            model = AutoModelForCausalLM.from_pretrained(m["id"], revision=m["revision"], dtype=self.dtype)
        self.model = model.to(self.device, self.dtype).eval()
        self.tok = tokenizer
        self.end_id = tokenizer.convert_tokens_to_ids(END_THINK)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.is_step = step_token_table(tokenizer, self.model.config.vocab_size).to(self.device)
        self.env = environment(self.device, self.dtype)
        self.git = config.get("git") or git_state()  # Modal containers have no .git: launcher passes it in

    def prompt_ids(self, problem_text: str) -> list[int]:
        return build_prompt_ids(self.tok, self.cfg, problem_text)

    def trim(self, ids: list[int]) -> tuple[list[int], bool]:
        """Cut at the first end-of-sequence token (kept). Returns (ids, hit_eos)."""
        for i, t in enumerate(ids):
            if t in self.eos_ids:
                return ids[: i + 1], True
        return ids, False

    @torch.no_grad()
    def process(self, problem: dict, root: Path) -> Path:
        cfg = self.cfg
        n, samp = cfg["attempts_per_problem"], cfg["sampling"]
        pid = problem["unique_id"]
        seed = problem_seed(cfg["base_seed"], pid)
        prompt = self.prompt_ids(problem["problem"])

        # 1. One batch of n attempts, generation-time capture of step ends and last_reasoning
        online = OnlineCapture(self.model, self.is_step, self.end_id)
        try:
            online.start(n)
            torch.manual_seed(seed)
            t0 = time.time()
            out = self.model.generate(
                torch.tensor([prompt] * n, device=self.device), attention_mask=torch.ones(n, len(prompt), dtype=torch.long, device=self.device),
                do_sample=True, temperature=samp["temperature"], top_p=samp["top_p"], top_k=samp["top_k"],
                max_new_tokens=samp["max_new_tokens"],
                pad_token_id=self.model.generation_config.pad_token_id,
            )
            gen_seconds = time.time() - t0
            gen_acts, gen_rows = online.stop()
        finally:
            online.remove()

        sequences = [out[b, len(prompt):].tolist() for b in range(n)]
        engine = {"engine": "transformers", "gen_seconds_batch": round(gen_seconds, 1)}
        return self._replay_and_write(problem, seed, prompt, sequences, engine, gen_acts, gen_rows, root, t0)

    @torch.no_grad()
    def process_tokens(self, problem: dict, record: dict, root: Path) -> Path:
        """Option B (vLLM), second half: replay token ids sampled elsewhere and write the shard.

        `record` is one tokens file from collect/generate_vllm.py. Its prompt must equal the prompt this
        pipeline builds for the problem, token for token, so both engines answer the same prompt."""
        pid = problem["unique_id"]
        if record["problem_id"] != pid:
            raise ValueError(f"tokens record is for {record['problem_id']}, not {pid}")
        prompt = self.prompt_ids(problem["problem"])
        if list(record["prompt_ids"]) != prompt:
            raise ValueError(f"{pid}: prompt ids from generation differ from this pipeline's prompt")
        seed = problem_seed(self.cfg["base_seed"], pid)
        if record["seed"] != seed:
            raise ValueError(f"{pid}: tokens were sampled with seed {record['seed']}, expected {seed}")
        if len(record["outputs"]) != self.cfg["attempts_per_problem"]:
            raise ValueError(f"{pid}: {len(record['outputs'])} attempts, expected {self.cfg['attempts_per_problem']}")
        sequences = [list(o["gen_ids"]) for o in record["outputs"]]
        engine = {"engine": record["engine"], "gen_env": record["gen_env"], "gen_seconds_batch": None,
                  "gen_seconds_chunk": record["gen_seconds_chunk"], "chunk_n_problems": record["chunk_n_problems"],
                  "finish_reason": [o["finish_reason"] for o in record["outputs"]],
                  "eos_appended": [o["eos_appended"] for o in record["outputs"]]}
        return self._replay_and_write(problem, seed, prompt, sequences, engine, None, [], root, time.time())

    def _replay_and_write(self, problem: dict, seed: int, prompt: list[int], sequences: list[list[int]],
                          engine: dict, gen_acts, gen_rows: list[dict], root: Path, t0: float) -> Path:
        """Replay each sampled sequence and write the shard. Generation-time activations exist only for the
        transformers engine; for option B no generation files are written and capture_consistent is None."""
        cfg, run = self.cfg, self.cfg["run_name"]
        n, samp = len(sequences), cfg["sampling"]
        pid = problem["unique_id"]
        per_attempt = {k: engine.pop(k) for k in ("finish_reason", "eos_appended") if k in engine}

        # 2. Replay each attempt from its saved token ids, at all positions
        attempts, rep_blocks, rep_rows = [], [], []
        cap = LayerCapture(self.model.model.layers)
        try:
            for b in range(n):
                gen_ids, hit_eos = self.trim(sequences[b])
                positions, info = find_positions(gen_ids, self.tok)
                acts, logprobs = replay_attempt(self.model, cap, prompt, gen_ids, [r["gen_idx"] for r in positions])
                rep_blocks.append(acts)
                rep_rows += [{"attempt_id": b, **r} for r in positions]

                online_rows = sorted((r["position_type"], r["gen_idx"]) for r in gen_rows if r["attempt_id"] == b)
                offline_rows = sorted((r["position_type"], r["gen_idx"]) for r in positions
                                      if r["position_type"] in ("step_end", "last_reasoning"))
                by_type = {r["position_type"]: r["gen_idx"] for r in positions if r["position_type"] != "step_end"}
                n_reason = info["n_reasoning_tokens"]
                answer_ids = gen_ids[n_reason + 1:] if info["finished_thinking"] else []
                attempts.append({
                    "problem_id": pid, "attempt_id": b, "batch_position": b, "batch_size": n, "problem_seed": seed,
                    "level": clean_level(problem.get("level")), "subject": problem["subject"],
                    "source": problem.get("source", "math500"),
                    "reference_answer": problem["answer"],
                    "prompt_ids": prompt, "gen_ids": gen_ids,
                    "reasoning": self.tok.decode(gen_ids[:n_reason]),
                    "text_pre_answer": self.tok.decode(gen_ids[: by_type["pre_answer"] + 1]) if "pre_answer" in by_type else None,
                    "text_reasoning": self.tok.decode(gen_ids[: by_type["last_reasoning"] + 1]) if "last_reasoning" in by_type else None,
                    "answer_text": self.tok.decode(answer_ids, skip_special_tokens=True).strip(),
                    **info,
                    "n_generated_tokens": len(gen_ids),
                    "hit_eos": hit_eos, "hit_cap": not hit_eos,
                    "token_logprobs": logprobs,
                    "capture_consistent": online_rows == offline_rows if engine["engine"] == "transformers" else None,
                    **engine, **{k: v[b] for k, v in per_attempt.items()},
                    "model_id": cfg["model"]["id"], "revision": cfg["model"]["revision"],
                    "sampling": samp, "env": self.env, "git": self.git,
                })
        finally:
            cap.remove()

        # 3. Write the shard atomically: tmp dir, then rename, then DONE
        final = root / "shards" / run / shard_name(pid)
        tmp = final.with_name(final.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        pd.DataFrame(attempts).to_json(tmp / "attempts.jsonl", orient="records", lines=True, double_precision=15)
        hidden = self.model.config.hidden_size
        sources = [("replay", torch.cat(rep_blocks, dim=1) if rep_blocks else None, rep_rows)]
        if engine["engine"] == "transformers":
            sources.insert(0, ("generation", gen_acts, gen_rows))
        for source, acts, rows in sources:
            if acts is None:
                acts = torch.zeros(len(self.model.model.layers), 0, hidden, dtype=self.dtype)
            np.save(tmp / f"{source}.npy", acts.contiguous().view(torch.int16).cpu().numpy())
            index = pd.DataFrame(rows, columns=["attempt_id", "position_type", "step_idx", "gen_idx", "before_answer"])
            index.insert(0, "problem_id", pid)
            index["token_idx"] = len(prompt) + index["gen_idx"]
            index.to_parquet(tmp / f"{source}_index.parquet", index=False)
        shutil.rmtree(final, ignore_errors=True)
        tmp.rename(final)
        (final / "DONE").write_text(json.dumps({"seconds": round(time.time() - t0, 1)}))
        return final


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], help="override (development only, e.g. T4)")
    ap.add_argument("--limit", type=int, default=0, help="process at most this many pending problems")
    ap.add_argument("--from-tokens", action="store_true",
                    help="option B: replay token ids sampled by collect.generate_vllm instead of sampling here")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    problems = load_problems(cfg["dataset"]).set_index("unique_id", drop=False)
    pending = [p for p in cfg["problems"] if not shard_done(args.root, cfg["run_name"], p)]
    if args.limit:
        pending = pending[: args.limit]
    print(f"{len(pending)} problems to process ({len(cfg['problems']) - len(pending)} already done)")
    collector = Collector(cfg, dtype=getattr(torch, args.dtype) if args.dtype else None)
    if args.from_tokens:
        from collect.generate_vllm import read_tokens, tokens_path

        missing = [p for p in pending if not tokens_path(args.root, cfg["run_name"], p).exists()]
        if missing:
            print(f"{len(missing)} pending problems have no sampled tokens yet (first: {missing[0]}); skipping them")
        pending = [p for p in pending if p not in missing]
    for i, pid in enumerate(pending, 1):
        problem = problems.loc[pid].to_dict()
        if args.from_tokens:
            path = collector.process_tokens(problem, read_tokens(args.root, cfg["run_name"], pid), args.root)
        else:
            path = collector.process(problem, args.root)
        print(f"[{i}/{len(pending)}] {pid} -> {path}")


if __name__ == "__main__":
    main()
