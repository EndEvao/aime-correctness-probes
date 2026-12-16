"""Shared helpers for both stages: config, dataset, problem selection, seeds, run metadata."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent

MATH500_REPO = "HuggingFaceH4/MATH-500"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"  # pinned Hub commit (checked 2026-11-18)

TRACKED_PACKAGES = ("torch", "transformers", "tokenizers", "accelerate", "numpy", "pandas", "scikit-learn")


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def read_jsonl(path_or_url: str | Path) -> pd.DataFrame:
    """JSON Lines -> DataFrame with values exactly as written. pandas' default type guessing would turn the
    answer string "3" into the integer 3 and "0.50" into 0.5, silently changing what gets graded."""
    return pd.read_json(path_or_url, lines=True, dtype=False)


def load_math500(revision: str = MATH500_REVISION) -> pd.DataFrame:
    """MATH-500 test split, read from the Hub into memory (nothing written to disk)."""
    url = f"https://huggingface.co/datasets/{MATH500_REPO}/resolve/{revision}/test.jsonl"
    return read_jsonl(url)


# ---------------------------------------------------------------------------
# Other problem sources (all read from the Hub at pinned commits, nothing written to disk)
# ---------------------------------------------------------------------------

HUB = "https://huggingface.co/datasets"
SOURCE_REVISIONS = {  # pinned Hub commits (checked 2026-11-22)
    "di-zhang-fdu/AIME_1983_2024": "3e2cc8639066",   # 2024 part I is missing from this file
    "Maxwell-Jia/AIME_2024": "8d88b2876a82",
    "opencompass/AIME2025": "a6ad95f611d7",
    "KbsdJames/Omni-MATH": "40ba231d8f16",
    "Hothan/OlympiadBench": "91184b52131e",
}
PROBLEM_COLUMNS = ["unique_id", "problem", "answer", "level", "subject", "source"]


def _url(repo: str, path: str) -> str:
    return f"{HUB}/{repo}/resolve/{SOURCE_REVISIONS[repo]}/{path}"


def _load_aime_2022_2024() -> pd.DataFrame:
    old = pd.read_csv(_url("di-zhang-fdu/AIME_1983_2024", "AIME_Dataset_1983_2024.csv"), dtype=str)
    old = old[old["Year"].isin(["2022", "2023"])]
    new = pd.read_parquet(_url("Maxwell-Jia/AIME_2024", "aime_2024_problems.parquet"))
    df = pd.concat([pd.DataFrame({"id": old["ID"], "problem": old["Question"], "answer": old["Answer"]}),
                    pd.DataFrame({"id": new["ID"], "problem": new["Problem"], "answer": new["Answer"].astype(str)})])
    return df.assign(unique_id="aime/" + df["id"], level=None, subject="AIME", source="aime_2022_2024")


def _load_aime_2025() -> pd.DataFrame:
    parts = []
    for part in ("I", "II"):
        d = read_jsonl(_url("opencompass/AIME2025", f"aime2025-{part}.jsonl"))
        parts.append(pd.DataFrame({"unique_id": [f"aime/2025-{part}-{i}" for i in range(1, len(d) + 1)],  # file order
                                   "problem": d["question"], "answer": d["answer"].astype(str)}))
    return pd.concat(parts).assign(level=None, subject="AIME", source="aime_2025")


def _load_omni_math() -> pd.DataFrame:
    """Omni-MATH without problems that ask for a proof ("prove", "show that"): their listed answer is not the
    whole task, so a numeric match would not mean the attempt is correct."""
    d = read_jsonl(_url("KbsdJames/Omni-MATH", "test.jsonl")).reset_index(drop=True)
    d = d[~d["problem"].str.contains(r"\bprove\b|\bshow that\b", case=False, regex=True)]
    return pd.DataFrame({"unique_id": [f"omni_math/{i}" for i in d.index], "problem": d["problem"],
                         "answer": d["answer"].astype(str), "level": d["difficulty"].astype(float),
                         "subject": d["domain"].astype(str), "source": "omni_math"})


def _load_olympiadbench() -> pd.DataFrame:
    """English, text-only, open-ended maths competition problems with one numerical answer and no unit."""
    d = pd.read_parquet(_url("Hothan/OlympiadBench", "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet"))
    keep = ((d["modality"] == "Text-only") & (d["answer_type"] == "Numerical") & (d["is_multiple_answer"].astype(str) == "False")
            & d["unit"].isna() & (d["final_answer"].map(len) == 1))
    d = d[keep]
    context = d["context"].where(d["context"].notna(), "")
    return pd.DataFrame({"unique_id": "olympiadbench/" + d["id"].astype(str),
                         "problem": [f"{c}\n\n{q}" if c else q for c, q in zip(context, d["question"])],
                         "answer": d["final_answer"].map(lambda a: str(a[0])), "level": None,
                         "subject": d["subfield"].astype(str), "source": "olympiadbench"})


SOURCES = {"aime_2022_2024": _load_aime_2022_2024, "aime_2025": _load_aime_2025,
           "omni_math": _load_omni_math, "olympiadbench": _load_olympiadbench}


def load_problems(dataset: dict[str, Any]) -> pd.DataFrame:
    """Problems for a config's `dataset` section, one row per problem with PROBLEM_COLUMNS.

    MATH-500 configs ({repo, revision}) load as before. Multi-source configs list `sources`, each
    {name, min_level (optional)}; `strict_only: true` keeps problems whose reference answer is a plain number
    (the strict-subset rule), so grading stays deterministic."""
    if "sources" not in dataset:
        return load_math500(dataset["revision"]).assign(source="math500")
    from collect.grade import is_strict

    frames = []
    for src in dataset["sources"]:
        df = SOURCES[src["name"]]()
        if "min_level" in src:
            df = df[df["level"] >= src["min_level"]]
        if dataset.get("strict_only"):
            df = df[df["answer"].map(is_strict)]
        frames.append(df[PROBLEM_COLUMNS])
    out = pd.concat(frames, ignore_index=True)
    if out["unique_id"].duplicated().any():
        raise ValueError("duplicate unique_id across sources")
    return out


def select_per_source(df: pd.DataFrame, per_source: int, seed: int) -> list[str]:
    """Random draw of `per_source` problems from each source, reproducible from `seed` (sorted by unique_id
    first, so independent of row order). Returns unique_ids in source order, then by unique_id."""
    picked = []
    for i, (name, group) in enumerate(df.sort_values("unique_id").groupby("source", sort=False)):
        if len(group) < per_source:
            raise ValueError(f"source {name} has only {len(group)} eligible problems, need {per_source}")
        picked.append(group.sample(n=per_source, random_state=seed + i).sort_values("unique_id"))
    return pd.concat(picked)["unique_id"].tolist()


def select_problems(df: pd.DataFrame, per_level: int, seed: int) -> list[str]:
    """Random draw of `per_level` problems from each difficulty level, reproducible from `seed`.

    Sorting by unique_id first makes the draw independent of the file's row order.
    Returns unique_ids ordered by level, then by unique_id.
    """
    picked = []
    for level, group in df.sort_values("unique_id").groupby("level", sort=True):
        if len(group) < per_level:
            raise ValueError(f"level {level} has only {len(group)} problems, need {per_level}")
        picked.append(group.sample(n=per_level, random_state=seed + int(level)).sort_values("unique_id"))
    return pd.concat(picked)["unique_id"].tolist()


def problem_seed(base_seed: int, problem_id: str) -> int:
    """Per-problem sampling seed derived from the run's base seed. Stable across machines and Python versions."""
    digest = hashlib.sha256(f"{base_seed}:{problem_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def run_metadata(config: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """Everything needed to say where an output came from: config, git commit, versions, machine."""
    versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "git": git_state(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        **extra,
    }


def write_metadata(out_dir: Path, config: dict[str, Any], **extra: Any) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "meta.json"
    path.write_text(json.dumps(run_metadata(config, **extra), indent=2))
    return path
