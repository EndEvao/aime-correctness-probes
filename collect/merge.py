"""Combine per-problem shards into the analysis layout, enforce one environment, and compare
generation-time activations with replay (current engine only; option B has no generation-time activations).

    python -m collect.merge --config configs/pilot.yaml [--root /vol]

Writes
    data/<run>/attempts.jsonl
    activations/<run>/{generation,replay}/layer_XX.npy + index.parquet + meta.json
    results/<run>/replay_check.json      per-layer agreement between generation and replay (current engine)
    results/<run>/merge_check.json       counts and environments only (option B, vLLM)
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analyse.data import bits_to_float32
from common import REPO_ROOT, load_config, read_jsonl, run_metadata

KEY = ["problem_id", "attempt_id", "position_type", "gen_idx"]
ENV_FIELDS = ("gpu_model", "torch", "transformers", "dtype")
GEN_ENV_FIELDS = ("gpu_model", "vllm", "torch", "transformers", "dtype")


def single_env(envs: pd.Series, fields: tuple[str, ...], what: str) -> dict:
    """The one environment all attempts share (rule 7), plus attempts per exact board."""
    found = {tuple({**e, "gpu_model": gpu_model(e["gpu"])}[f] for f in fields) for e in envs}
    if len(found) != 1:
        raise ValueError(f"shards come from more than one environment ({what}): {sorted(found)}")
    env = dict(zip(fields, found.pop()))
    env["gpu_variants"] = envs.map(lambda e: e["gpu"]).value_counts().to_dict()
    return env


def write_layer(path: Path, shard_files: list[Path], layer: int, n_rows: int, hidden: int) -> None:
    """Concatenate one layer of every shard ([n_layers, rows, hidden] int16) into a plain .npy file.

    Written one layer at a time with ordinary writes, dropping each file from the page cache once it is
    written or read: the main study's 60 GB of activations otherwise fill the container's memory limit
    with cache on the network volume and the process is killed (aime_v1, 2026-11-28)."""
    def drop_cache(f) -> None:
        if hasattr(os, "posix_fadvise"):  # Linux only; a no-op elsewhere
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    rows = 0
    with open(path, "wb") as out:
        np.lib.format.write_array_header_1_0(out, {"descr": np.dtype(np.int16).str, "fortran_order": False,
                                                   "shape": (n_rows, hidden)})
        for src in shard_files:
            block = np.load(src, mmap_mode="r")
            assert block.dtype == np.int16 and block.shape[2] == hidden, (src, block.dtype, block.shape)
            out.write(np.ascontiguousarray(block[layer]).tobytes())
            rows += block.shape[1]
            del block
            with open(src, "rb") as f:
                drop_cache(f)
        out.flush()
        os.fsync(out.fileno())
        drop_cache(out)
    assert rows == n_rows, (path, rows, n_rows)


def gpu_model(name: str) -> str:
    """GPU model without vendor or form factor (claude.md: Compute). Modal's "A100-80GB" is served by
    PCIe and SXM4 boards of the same chip:
        "NVIDIA A100 80GB PCIe" and "NVIDIA A100-SXM4-80GB" -> "A100-80GB"
    Anything else (chip, memory size, software) must still match exactly."""
    s = re.sub(r"\b(NVIDIA|PCIe|SXM\d*)\b", " ", name)
    return "-".join(re.findall(r"[A-Za-z0-9]+", s))


def merge(config: dict, root: Path, allow_partial: bool = False) -> dict:
    """Merge every finished shard. Refuses while problems listed in the config are unfinished, unless
    allow_partial (e.g. to inspect a test batch)."""
    run = config["run_name"]
    shard_root = root / "shards" / run
    shards = sorted(d for d in shard_root.iterdir() if (d / "DONE").exists()) if shard_root.exists() else []
    if not shards:
        raise FileNotFoundError(f"no finished shards in {shard_root}")

    # Attempts
    attempts = pd.concat([read_jsonl(d / "attempts.jsonl") for d in shards], ignore_index=True)
    if attempts.duplicated(["problem_id", "attempt_id"]).any():
        raise ValueError("duplicate attempts across shards")
    missing = sorted(set(config.get("problems", [])) - set(attempts["problem_id"]))
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} of {len(config['problems'])} problems have no finished shard "
                         f"(first: {missing[0]}); finish them or pass allow_partial")
    # Shards written before the engine field existed came from the current engine
    engines = set(attempts["engine"].fillna("transformers")) if "engine" in attempts else {"transformers"}
    if len(engines) != 1:  # claude.md: a run never mixes engines
        raise ValueError(f"shards come from more than one generation engine: {sorted(engines)}")
    engine = engines.pop()
    env = single_env(attempts["env"], ENV_FIELDS, "replay" if engine == "vllm" else "generation")
    gen_env = single_env(attempts["gen_env"], GEN_ENV_FIELDS, "vLLM generation") if engine == "vllm" else None
    data_dir = root / "data" / run
    data_dir.mkdir(parents=True, exist_ok=True)
    attempts.to_json(data_dir / "attempts.jsonl", orient="records", lines=True, double_precision=15)

    # Activations: one file per layer, filled shard by shard (see write_layer)
    pre_answer = attempts.set_index(["problem_id", "attempt_id"])["pre_answer_gen_idx"]
    sources = ("generation", "replay") if engine == "transformers" else ("replay",)
    for source in sources:
        index = pd.concat([pd.read_parquet(d / f"{source}_index.parquet") for d in shards], ignore_index=True)
        pa = pre_answer.reindex(list(zip(index["problem_id"], index["attempt_id"]))).to_numpy()
        index["before_answer"] = pd.isna(pa) | (index["gen_idx"].to_numpy() <= np.nan_to_num(pa, nan=np.inf))
        index.insert(0, "row", np.arange(len(index)))
        first = np.load(shards[0] / f"{source}.npy", mmap_mode="r")
        n_layers, hidden = first.shape[0], first.shape[2]
        out = root / "activations" / run / source
        out.mkdir(parents=True, exist_ok=True)
        for l in range(n_layers):
            write_layer(out / f"layer_{l:02d}.npy", [d / f"{source}.npy" for d in shards], l, len(index), hidden)
        index.to_parquet(out / "index.parquet", index=False)
        meta = run_metadata(config, source=source, engine=engine, gen_env=gen_env, dtype=env["dtype"], env=env, n_layers=n_layers,
                            hidden_size=hidden, n_rows=len(index), n_problems=len(shards),
                            storage="raw 16-bit pattern saved as int16; view back with dtype",
                            layer_output="residual stream after each decoder layer (no embeddings, no final norm)")
        (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # Generation vs replay can only be compared when generation captured activations (current engine)
    check = replay_check(root / "activations" / run, env["dtype"]) if engine == "transformers" else {}
    check.update({
        "engine": engine,
        "n_problems": len(shards),
        "missing_problems": missing,
        "n_attempts": len(attempts),
        "capture_consistent_fraction": float(attempts["capture_consistent"].mean()) if engine == "transformers" else None,
        "hit_cap": int(attempts["hit_cap"].sum()),
        "env": env,
        "gen_env": gen_env,
    })
    if engine == "vllm":
        check["eos_appended"] = int(attempts["eos_appended"].sum())
    res = root / "results" / run
    res.mkdir(parents=True, exist_ok=True)
    # option B has no generation-vs-replay comparison, so its summary gets a different name
    (res / ("replay_check.json" if engine == "transformers" else "merge_check.json")).write_text(json.dumps(check, indent=2))
    return check


def replay_check(act_root: Path, dtype: str) -> dict:
    """Per-layer cosine similarity and relative L2 difference between generation-time and replay activations
    at the positions both captured (step ends and last_reasoning)."""
    gi = pd.read_parquet(act_root / "generation" / "index.parquet")
    ri = pd.read_parquet(act_root / "replay" / "index.parquet")
    m = gi.merge(ri, on=KEY, suffixes=("_g", "_r"))
    layers = []
    n_layers = len(list((act_root / "generation").glob("layer_*.npy")))
    for l in range(n_layers):
        g = bits_to_float32(np.load(act_root / "generation" / f"layer_{l:02d}.npy", mmap_mode="r")[m["row_g"].to_numpy()], dtype)
        r = bits_to_float32(np.load(act_root / "replay" / f"layer_{l:02d}.npy", mmap_mode="r")[m["row_r"].to_numpy()], dtype)
        if len(m) == 0:
            layers.append({"layer": l})
            continue
        cos = (g * r).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(r, axis=1) + 1e-12)
        rel = np.linalg.norm(g - r, axis=1) / (np.linalg.norm(r, axis=1) + 1e-12)
        layers.append({"layer": l, "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
                       "rel_err_max": float(rel.max()), "rel_err_mean": float(rel.mean()),
                       "bit_equal": float((g == r).all(1).mean()), "max_abs": float(np.abs(g).max())})
    worst = min((x["cos_min"] for x in layers if "cos_min" in x), default=None)
    return {"n_matched_rows": int(len(m)), "n_generation_rows": int(len(gi)), "n_replay_rows": int(len(ri)),
            "cos_min_overall": worst, "replay_ok": worst is not None and worst > 0.999, "layers": layers}


def subset_rows(src: Path, dst: Path, rows: np.ndarray, **meta_extra) -> int:
    """Copy only the given row numbers (all layers) into the same layout, renumbering `row` and keeping the
    original as `source_row`."""
    index = pd.read_parquet(src / "index.parquet")
    sel = index.set_index("row", drop=False).loc[np.asarray(rows)].reset_index(drop=True)
    rows = sel["row"].to_numpy()
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("layer_*.npy")):
        np.save(dst / f.name, np.load(f, mmap_mode="r")[rows])
    out = sel.rename(columns={"row": "source_row"})
    out.insert(0, "row", np.arange(len(out)))
    out.to_parquet(dst / "index.parquet", index=False)
    meta = json.loads((src / "meta.json").read_text())
    meta.update(n_rows=len(out), subset_of_n_rows=len(index), **meta_extra)
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    return len(out)


def subset_positions(src: Path, dst: Path, position_types: list[str]) -> int:
    """Copy only the rows of the given position types. For analysis that needs a few positions, not every step end."""
    index = pd.read_parquet(src / "index.parquet")
    rows = index.loc[index["position_type"].isin(position_types), "row"].to_numpy()
    return subset_rows(src, dst, rows, subset_position_types=list(position_types))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--allow-partial", action="store_true", help="merge even if some problems are unfinished")
    args = ap.parse_args(argv)
    check = merge(load_config(args.config), args.root, allow_partial=args.allow_partial)
    print(json.dumps({k: v for k, v in check.items() if k != "layers"}, indent=2))


if __name__ == "__main__":
    main()
