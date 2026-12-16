"""Modal wrapper for Stage 1 (collection). All logic lives in collect/generate.py and collect/merge.py;
this file only says where it runs.

One-time setup
    pip install -r requirements.txt && modal setup

Smoke test (5 problems, 2,048-token cap), then the pilot
    modal run collect/modal_app.py --config configs/dev.yaml
    modal run collect/modal_app.py --config configs/pilot.yaml

Re-running the same command resumes: problems with a finished shard are skipped, failed ones are retried.
When every problem is done it merges on Modal, prints the generation-vs-replay check, then replays some
problems again in fresh containers to test that A100 PCIe and SXM4 boards give bit-identical results
(saved locally to results/<run>/board_check.json). Repeat only that check with --verify-only.

Generation engine (claude.md: Generation engine), chosen by the config's `engine` key
    transformers (default, current): Worker samples and replays each problem in one container
    vllm (option B): VllmGenerator samples chunks of problems to tokens/<run>/, then VllmReplayWorker replays
        each problem and writes the usual shard. Both run in vllm_image (requirements-vllm.lock.txt).
    Re-running resumes both stages: problems with tokens are not resampled, problems with a shard not replayed.

Download the merged run (then grade and analyse locally)
    modal volume get math-reasoning data/<run> data/
    modal volume get math-reasoning activations/<run> activations/
    modal volume get math-reasoning results/<run> results/

Environment variables
    COLLECT_GPU             GPU type for every container (default A100-80GB; one type per run, rule 7)
    COLLECT_MAX_CONTAINERS  parallel GPU containers (default 10)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # so `common`, `collect`, `analyse` import when run via `modal run`

GPU = os.environ.get("COLLECT_GPU", "A100-80GB")
MAX_CONTAINERS = int(os.environ.get("COLLECT_MAX_CONTAINERS", "10"))
VOL = "/vol"  # mirrors the repo root: shards/, data/, activations/, results/, plus hf/ (model cache)

volume = modal.Volume.from_name("math-reasoning", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(REPO / "requirements.txt"))
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("common", "collect", "analyse")
)
# Option B: vLLM pins its own torch, so generation and replay of a vLLM run share this second image
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(REPO / "requirements-vllm.lock.txt"))
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("common", "collect", "analyse")
)
app = modal.App("math-reasoning-collect", image=image)


@app.function(volumes={VOL: volume}, timeout=3600, cpu=4)
def download_model(model_id: str, revision: str) -> str:
    """Download the pinned model into the volume once, before GPU containers start (avoids parallel downloads)."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(model_id, revision=revision)
    volume.commit()
    return path


@app.function(volumes={VOL: volume}, timeout=600)
def finished_shards(run: str) -> list[str]:
    volume.reload()
    d = Path(VOL) / "shards" / run
    return sorted(p.name for p in d.iterdir() if (p / "DONE").exists()) if d.exists() else []


@app.cls(gpu=GPU, volumes={VOL: volume}, timeout=3 * 3600, max_containers=MAX_CONTAINERS, scaledown_window=300)
class Worker:
    @modal.enter()
    def setup(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"  # read the model from the volume cache only
        volume.reload()
        self.collector = None

    @modal.method()
    def process(self, config: dict, problem: dict) -> dict:
        from collect.generate import Collector

        if self.collector is None:
            self.collector = Collector(config)
        path = self.collector.process(problem, Path(VOL))
        volume.commit()
        return {"problem_id": problem["unique_id"], "shard": str(path), "gpu": self.collector.env["gpu"]}

    @modal.method()
    def verify(self, config: dict, problem_id: str) -> dict:
        """Re-replay a finished shard here and compare bit for bit with what was stored (cross-board check)."""
        from collect.generate import Collector, shard_name
        from collect.verify import verify_shard

        volume.reload()  # a warm container from generation may predate shards written by other containers
        if self.collector is None:
            self.collector = Collector(config)
        shard = Path(VOL) / "shards" / config["run_name"] / shard_name(problem_id)
        return verify_shard(self.collector.model, shard, self.collector.env["gpu"])


@app.function(volumes={VOL: volume}, timeout=600)
def finished_tokens(run: str) -> list[str]:
    """Problems of an option-B run whose token ids are sampled (tokens/<run>/<shard>.json)."""
    volume.reload()
    d = Path(VOL) / "tokens" / run
    return sorted(p.name.removesuffix(".json") for p in d.glob("*.json")) if d.exists() else []


@app.cls(image=vllm_image, gpu=GPU, volumes={VOL: volume}, timeout=12 * 3600, max_containers=MAX_CONTAINERS,
         scaledown_window=300)
class VllmGenerator:
    """Option B, first half: one vLLM engine per container samples a chunk of problems concurrently."""

    @modal.enter()
    def setup(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.engine = None

    @modal.method()
    def generate(self, config: dict, problems: list[dict]) -> dict:
        from collect.generate_vllm import VllmEngine

        volume.reload()
        if self.engine is None:
            self.engine = VllmEngine(config)
        paths = self.engine.run(problems, Path(VOL))
        volume.commit()
        return {"n_problems": len(paths), "gpu": self.engine.env["gpu"]}


@app.cls(image=vllm_image, gpu=GPU, volumes={VOL: volume}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
         scaledown_window=300)
class VllmReplayWorker:
    """Option B, second half: Hugging Face replay of sampled token ids, in the same image as generation."""

    @modal.enter()
    def setup(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        volume.reload()
        self.collector = None

    @modal.method()
    def process_tokens(self, config: dict, problem: dict) -> dict:
        from collect.generate import Collector
        from collect.generate_vllm import read_tokens

        volume.reload()  # tokens were written by other containers
        if self.collector is None:
            self.collector = Collector(config)
        record = read_tokens(Path(VOL), config["run_name"], problem["unique_id"])
        path = self.collector.process_tokens(problem, record, Path(VOL))
        volume.commit()
        return {"problem_id": problem["unique_id"], "shard": str(path), "gpu": self.collector.env["gpu"]}

    @modal.method()
    def verify(self, config: dict, problem_id: str) -> dict:
        from collect.generate import Collector, shard_name
        from collect.verify import verify_shard

        volume.reload()
        if self.collector is None:
            self.collector = Collector(config)
        shard = Path(VOL) / "shards" / config["run_name"] / shard_name(problem_id)
        return verify_shard(self.collector.model, shard, self.collector.env["gpu"])


def is_vllm(cfg: dict) -> bool:
    engine = cfg.get("engine", "transformers")
    if engine not in ("transformers", "vllm"):
        raise ValueError(f"unknown engine {engine!r}")
    return engine == "vllm"


def run_vllm(cfg: dict, pending: list[str], problem_args: dict[str, dict]) -> int:
    """Option B for the pending problems: sample the ones without tokens in chunks, then replay every pending
    problem that has tokens. Returns the number of failures (chunks or problems)."""
    from collect.generate import shard_name

    run = cfg["run_name"]
    sampled = set(finished_tokens.remote(run))
    to_sample = [p for p in pending if shard_name(p) not in sampled]
    # Default chunk: 32 problems x 8 attempts = 256 sequences, vLLM's default max_num_seqs here
    size = cfg.get("vllm", {}).get("chunk_size", 32)
    chunks = [[problem_args[p] for p in to_sample[i : i + size]] for i in range(0, len(to_sample), size)]
    failures = 0
    if chunks:
        print(f"vLLM sampling: {len(to_sample)} problems in {len(chunks)} chunk(s) of up to {size}")
        jobs = [(cfg, c) for c in chunks]
        for i, r in enumerate(VllmGenerator().generate.starmap(jobs, return_exceptions=True, order_outputs=False), 1):
            if isinstance(r, BaseException):
                failures += 1
                print(f"  chunk [{i}/{len(chunks)}] FAILED: {type(r).__name__}: {r}")
            else:
                print(f"  chunk [{i}/{len(chunks)}] {r['n_problems']} problems sampled on {r['gpu']}")

    sampled = set(finished_tokens.remote(run))
    ready = [p for p in pending if shard_name(p) in sampled]
    print(f"Replay: {len(ready)} problems with sampled tokens")
    jobs = [(cfg, problem_args[p]) for p in ready]
    for i, r in enumerate(VllmReplayWorker().process_tokens.starmap(jobs, return_exceptions=True, order_outputs=False), 1):
        if isinstance(r, BaseException):
            failures += 1
            print(f"  [{i}/{len(jobs)}] FAILED: {type(r).__name__}: {r}")
        else:
            print(f"  [{i}/{len(jobs)}] {r['problem_id']} replayed on {r['gpu']}")
    return failures


@app.function(volumes={VOL: volume}, timeout=3 * 3600, cpu=8, memory=65536)
def merge_remote(config: dict) -> dict:
    from collect.merge import merge

    volume.reload()
    check = merge(config, Path(VOL))
    volume.commit()
    return check


ANALYSIS_POSITIONS = ["pre_answer", "last_reasoning"]


@app.function(volumes={VOL: volume}, timeout=3600, cpu=4, memory=32768)
def extract_remote(run: str) -> dict:
    """Write activations/<run>_positions/<source>/: only the rows the pilot analysis reads (a few hundred MB
    instead of the full run), so the analysis can be downloaded and run locally."""
    from collect.merge import subset_positions

    volume.reload()
    n = {s: subset_positions(Path(VOL) / "activations" / run / s, Path(VOL) / "activations" / f"{run}_positions" / s,
                             ANALYSIS_POSITIONS) for s in ("generation", "replay")
         if (Path(VOL) / "activations" / run / s).exists()}  # option B runs have replay only
    volume.commit()
    return n


def board_check(cfg: dict, n_problems: int) -> None:
    """Replay up to n_problems finished shards twice each in fresh containers. Containers land on whichever
    board Modal assigns, so some replays run on a different board than the one that wrote the shard."""
    import json
    from collections import Counter

    from collect.generate import shard_name

    done = set(finished_shards.remote(cfg["run_name"]))
    problems = [p for p in cfg["problems"] if shard_name(p) in done][:n_problems]  # finished shards only
    jobs = [(cfg, p) for p in problems for _ in range(2)]
    worker = VllmReplayWorker() if is_vllm(cfg) else Worker()
    outputs = list(worker.verify.starmap(jobs, return_exceptions=True, order_outputs=False))
    errors = [f"{type(r).__name__}: {r}" for r in outputs if isinstance(r, BaseException)]
    results = [r for r in outputs if not isinstance(r, BaseException)]
    for e in errors:
        print(f"  FAILED CHECK: {e}")
    for r in results:
        print(f"  {r['problem_id']:<40} stored on {r['stored_gpu']:<24} replayed on {r['current_gpu']:<24} "
              f"bit-identical {r['bit_identical_rows']}/{r['n_rows']}  logprobs identical {r['logprobs_identical']}")
    cross = [r for r in results if not r["same_board"]]
    same = [r for r in results if r["same_board"]]
    summary = {
        "n_checks": len(results), "n_failed_checks": len(errors), "errors": errors,
        "boards_seen": dict(Counter(r["current_gpu"] for r in results)),
        "cross_board_checks": len(cross),
        "cross_board_bit_identical": all(r["bit_identical"] and r["logprobs_identical"] for r in cross) if cross else None,
        "same_board_bit_identical": all(r["bit_identical"] and r["logprobs_identical"] for r in same) if same else None,
        "max_abs_diff": max((r["max_abs_diff"] for r in results), default=None),
        "checks": results,
    }
    out = REPO / "results" / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "board_check.json").write_text(json.dumps(summary, indent=2))
    print({k: v for k, v in summary.items() if k != "checks"})
    if not cross:
        print("No replay landed on a different board this time; re-run with --verify-only to try again.")
    print(f"saved {out / 'board_check.json'}")


@app.local_entrypoint()
def main(config: str, limit: int = 0, per_level: int = 0, skip_merge: bool = False, verify_problems: int = 10,
         verify_only: bool = False, extract_only: bool = False, sources: str = "") -> None:
    """--sources a,b: process only unfinished problems from these sources (e.g. aime_2025,omni_math).
    --limit N: process only the next N unfinished problems (config order, i.e. level 1 first).
    --per-level N: process only the next N unfinished problems of each level (a test batch across levels).
    Merging runs only once every problem in the config is finished.
    --extract-only: write the analysis positions of a merged run to activations/<run>_positions/ for download."""
    from collect.generate import shard_name
    from collect.generate import clean_level
    from common import load_config, load_problems

    cfg = load_config(config)
    run = cfg["run_name"]
    from common import git_state

    cfg["git"] = git_state()  # recorded here: containers have no .git
    if cfg["git"]["dirty"]:
        print("WARNING: uncommitted changes in the repo; outputs will record git.dirty = true")
    if verify_only:
        board_check(cfg, verify_problems)
        return
    if extract_only:
        print("rows per source:", extract_remote.remote(run))
        print(f"Download into the analysis layout:\n  modal volume get math-reasoning activations/{run}_positions/replay "
              f"activations/{run}/replay  (and .../generation)")
        return
    done = set(finished_shards.remote(run))
    pending = [p for p in cfg["problems"] if shard_name(p) not in done]
    problems = load_problems(cfg["dataset"]).set_index("unique_id", drop=False) if pending else None
    if sources:
        wanted = {s.strip() for s in sources.split(",") if s.strip()}
        unknown = wanted - set(problems["source"]) if problems is not None else set()
        if unknown:
            raise ValueError(f"unknown sources {sorted(unknown)}; this config has {sorted(set(problems['source']))}")
        pending = [p for p in pending if problems.loc[p, "source"] in wanted]
    if per_level:
        batch, taken = [], {}
        for p in pending:  # config order, so the first unfinished problems of each level
            level = clean_level(problems.loc[p, "level"])
            if taken.get(level, 0) < per_level:
                batch.append(p)
                taken[level] = taken.get(level, 0) + 1
        pending = batch
    if limit:
        pending = pending[:limit]
    vllm = is_vllm(cfg)
    print(f"run {run}: {len(cfg['problems'])} problems, {len(done)} done, {len(pending)} to process on {GPU} "
          f"(max {MAX_CONTAINERS} containers, engine {'vllm' if vllm else 'transformers'})")

    if pending:
        print("sources in this batch:", problems.loc[pending, "source"].value_counts().to_dict())
        print("model cache:", download_model.remote(cfg["model"]["id"], cfg["model"]["revision"]))
        problem_args = {p: {k: (clean_level(v) if k == "level" else v) for k, v in problems.loc[p].to_dict().items()}
                        for p in pending}
        failures = 0
        if vllm:
            failures = run_vllm(cfg, pending, problem_args)
        else:
            args = [(cfg, problem_args[p]) for p in pending]
            for i, r in enumerate(Worker().process.starmap(args, return_exceptions=True, order_outputs=False), 1):
                if isinstance(r, BaseException):
                    failures += 1
                    print(f"[{i}/{len(args)}] FAILED: {type(r).__name__}: {r}")
                else:
                    print(f"[{i}/{len(args)}] {r['problem_id']} done on {r['gpu']}")
        if failures:
            print(f"{failures} problems failed. Re-run the same command to retry them; merge waits until all are done.")
            return

    if skip_merge:
        return
    unfinished = len(cfg["problems"]) - len(finished_shards.remote(run))
    if unfinished:
        print(f"{unfinished} problems still unfinished; merge runs once all are done.")
        return
    check = merge_remote.remote(cfg)
    print({k: v for k, v in check.items() if k != "layers"})
    if not vllm:  # option B has no generation-time activations to compare with
        print("replay matches generation (cos > 0.999 at every layer):", check["replay_ok"])
    if verify_problems:
        print(f"\nCross-board replay check on up to {verify_problems} problems:")
        board_check(cfg, verify_problems)
    print("\nDownload:")
    for sub in ("data", "activations", "results"):
        print(f"  modal volume get math-reasoning {sub}/{run} {sub}/")
