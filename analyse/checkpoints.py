"""How early can you tell? Probe and text compared at fixed numbers of generated tokens.

    python -m analyse.checkpoints select  --config configs/aime_v1.yaml    # which activation rows are needed
    python -m analyse.checkpoints run     --config configs/aime_v1.yaml [--exclude-capped]
    python -m analyse.checkpoints summary --config configs/aime_v1.yaml    # tables and plot from finished checkpoints

Design agreed with the author on 2026-11-29, fixed before any result was seen:
- Progress is tokens generated so far, never a fraction of the trace (that would need the final length).
- Checkpoint t includes the attempts that have not reached their pre_answer token after t tokens (attempts without
  one: that are still reasoning). Each is represented by its last step end at or before t.
- The probe reads that step end's activation; text signals read the tokens up to and including it, nothing later.
- MAIN_CHECKPOINT and MAIN_METRIC are the one pre-specified comparison; every other checkpoint is secondary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyse.baselines import hedge_rate, mean_logprob, signal_candidate
from analyse.data import KEY, bits_to_float32, load_attempts, n_layers
from analyse.evaluate import bootstrap_ci, nested_cv, summarise
from analyse.methods import probe_candidates, tfidf_candidates
from common import REPO_ROOT, load_config, run_metadata

FIRST_STEP = 0  # checkpoint value meaning "end of the first reasoning step"
CHECKPOINTS = [FIRST_STEP, 500, 1000, 2000, 4000, 8000, 12000, 16000]
MAIN_CHECKPOINT = 2000
MAIN_METRIC = "within_problem_auroc"


def checkpoint_name(t: int) -> str:
    return "first_step" if t == FIRST_STEP else f"t{t:05d}"


def select_rows(index: pd.DataFrame, attempts: pd.DataFrame, t: int) -> pd.DataFrame:
    """One row per attempt still running at checkpoint t: its last step end at or before t tokens.
    Token counts are gen_idx + 1. Columns: KEY, row (in the full layer files), gen_idx, step_idx, checkpoint."""
    end = attempts["pre_answer_gen_idx"].fillna(attempts["n_reasoning_tokens"]).to_numpy(dtype=float)
    info = attempts[KEY].assign(end=end)
    steps = index.loc[index["position_type"] == "step_end", KEY + ["row", "gen_idx", "step_idx"]].merge(
        info, on=KEY, how="inner", validate="many_to_one")
    steps = steps[steps["gen_idx"] < steps["end"]]
    if t == FIRST_STEP:
        sel = steps[steps["step_idx"] == 0]
    else:
        sel = steps[(steps["end"] + 1 > t) & (steps["gen_idx"] + 1 <= t)]
        sel = sel.sort_values("gen_idx").groupby(KEY, as_index=False).tail(1)
    return sel.drop(columns="end").sort_values(KEY).assign(checkpoint=t).reset_index(drop=True)


def load_rows(act_dir: Path, source_rows: np.ndarray, layers: list[int]) -> np.ndarray:
    """[n_layers, len(source_rows), hidden] float32 from a subset folder whose index keeps `source_row`."""
    index = pd.read_parquet(act_dir / "index.parquet")
    pos = pd.Series(index["row"].to_numpy(), index=index["source_row"].to_numpy())
    rows = pos.loc[source_rows].to_numpy()  # KeyError if a row was not copied
    dtype = json.loads((act_dir / "meta.json").read_text())["dtype"]
    return np.stack([bits_to_float32(np.load(act_dir / f"layer_{l:02d}.npy", mmap_mode="r")[rows], dtype) for l in layers])


def run_checkpoint(attempts: pd.DataFrame, sel: pd.DataFrame, acts: np.ndarray, layers: list[int], decode,
                   seed: int, n_boot: int, n_jobs: int = -1) -> tuple[dict, pd.DataFrame]:
    """Score every method at one checkpoint. `acts` is aligned with `sel`; decode(list[int]) -> str."""
    a = sel[KEY + ["gen_idx"]].merge(attempts, on=KEY, how="left", validate="one_to_one")
    y = a["correct"].to_numpy().astype(int)
    pids, levels = a["problem_id"].to_numpy(), a["level"].to_numpy()
    n = a["gen_idx"].to_numpy() + 1
    texts = [decode(ids[:k]) for ids, k in zip(a["gen_ids"], n)]
    signals = {
        "length": n.astype(float),
        "hedging": np.array([hedge_rate(x) for x in texts]),
        "mean_logprob": np.array([mean_logprob(lp, k) for lp, k in zip(a["token_logprobs"], n)]),
    }
    cv = dict(y=y, problem_ids=pids, levels=levels, seed=seed)
    res = {s: nested_cv(signal_candidate(x, s), n_jobs=1, **cv) for s, x in signals.items()}
    res["text"] = nested_cv(tfidf_candidates(texts), n_jobs=n_jobs, **cv)
    res["probe"] = nested_cv(probe_candidates(acts, layers), n_jobs=n_jobs, **cv)
    fold = res["text"].fold
    assert all(np.array_equal(r.fold, fold) for r in res.values())
    scores = {m: r.scores for m, r in res.items()}
    t = int(sel["checkpoint"].iloc[0])
    metrics = {
        "checkpoint": t,
        "n_attempts": len(a),
        "n_problems": int(len(np.unique(pids))),
        "accuracy": float(y.mean()),
        "wrong_per_fold": [int((y[fold == k] == 0).sum()) for k in np.unique(fold)],
        "tokens_before_checkpoint": None if t == FIRST_STEP else
            {"median": float(np.median(t - n)), "max": int((t - n).max())},
        "all": {m: summarise(y, s, pids, fold) for m, s in scores.items()},
        "chosen": {m: res[m].chosen for m in ("text", "probe")},
        "ci": bootstrap_ci(y, scores, pids, fold, n_boot=n_boot, seed=seed),
    }
    preds = a[KEY + ["gen_idx", "correct", "hit_cap"]].assign(fold=fold, **scores)
    return metrics, preds


def _selection(root: Path, run_name: str, attempts: pd.DataFrame) -> dict[int, pd.DataFrame]:
    index = pd.read_parquet(root / "activations" / run_name / "_full_index" / "index.parquet")
    return {t: select_rows(index, attempts, t) for t in CHECKPOINTS}


def select(config_path: Path, root: Path = REPO_ROOT) -> Path:
    run_name = load_config(config_path)["run_name"]
    sel = _selection(root, run_name, load_attempts(root / "data" / run_name))
    rows = np.unique(np.concatenate([s["row"].to_numpy() for s in sel.values()]))
    path = root / "activations" / run_name / "checkpoint_rows.json"
    path.write_text(json.dumps([int(r) for r in rows]))
    for t, s in sel.items():
        gap = "" if t == FIRST_STEP else f", tokens before checkpoint: median {(t - s.gen_idx - 1).median():.0f}, max {(t - s.gen_idx - 1).max()}"
        print(f"{checkpoint_name(t)}: {len(s)} attempts{gap}")
    print(f"{len(rows)} unique rows -> {path}")
    return path


def run(config_path: Path, root: Path = REPO_ROOT, exclude_capped: bool = False, n_jobs: int = -1) -> None:
    from transformers import AutoTokenizer

    config = load_config(config_path)
    run_name, seed = config["run_name"], int(config.get("analysis_seed", 0))
    n_boot = int(config.get("bootstrap_resamples", 2000))
    attempts = load_attempts(root / "data" / run_name)
    tok = AutoTokenizer.from_pretrained(attempts["model_id"].iloc[0], revision=attempts["revision"].iloc[0])
    sel = _selection(root, run_name, attempts)
    act_dir = root / "activations" / run_name / "checkpoints"
    layers = list(range(n_layers(act_dir)))
    out = root / "results" / run_name / ("checkpoints" + ("_nocap" if exclude_capped else ""))
    out.mkdir(parents=True, exist_ok=True)
    for t, s in sel.items():
        if exclude_capped:
            capped = attempts.loc[attempts["hit_cap"].astype(bool), KEY]
            s = s.merge(capped, on=KEY, how="left", indicator=True)
            s = s[s["_merge"] == "left_only"].drop(columns="_merge").reset_index(drop=True)
        acts = load_rows(act_dir, s["row"].to_numpy(), layers)
        metrics, preds = run_checkpoint(attempts, s, acts, layers, tok.decode, seed, n_boot, n_jobs)
        metrics["meta"] = run_metadata(config, analysis={"script": "analyse.checkpoints", "checkpoint": t,
                                                         "exclude_capped": exclude_capped, "seed": seed, "n_boot": n_boot})
        (out / f"{checkpoint_name(t)}.json").write_text(json.dumps(metrics, indent=2))
        preds.to_parquet(out / f"{checkpoint_name(t)}.parquet", index=False)
        print(f"done {checkpoint_name(t)}", flush=True)
    summary(config_path, root, exclude_capped)


def summary(config_path: Path, root: Path = REPO_ROOT, exclude_capped: bool = False) -> None:
    run_name = load_config(config_path)["run_name"]
    out = root / "results" / run_name / ("checkpoints" + ("_nocap" if exclude_capped else ""))
    ms = [json.loads((out / f"{checkpoint_name(t)}.json").read_text()) for t in CHECKPOINTS]
    text = markdown(ms)
    (out / "table.md").write_text(text)
    plot(ms, out / "checkpoints.png")
    print(text)


def markdown(ms: list[dict]) -> str:
    lines = [f"Main comparison, fixed in advance: probe − text, {MAIN_METRIC}, {MAIN_CHECKPOINT} tokens. "
             "Everything else is secondary. Brackets: 95% bootstrap CI over problems."]
    for metric, title in (("within_problem_auroc", "Within-problem AUROC"), ("auroc", "AUROC, mean over folds")):
        lines += ["", f"## {title}", "",
                  "| checkpoint | attempts | accuracy | mixed problems | text | probe | probe − text | length | hedging | mean logprob |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for m in ms:
            cell = lambda k: "{:.3f} [{:.3f}, {:.3f}]".format(m["all"][k][metric], *m["ci"][k][metric])
            d = m["all"]["probe"][metric] - m["all"]["text"][metric]
            diff = "{:+.3f} [{:+.3f}, {:+.3f}]".format(d, *m["ci"]["probe - text"][metric])
            name = checkpoint_name(m["checkpoint"]) + (" (main)" if m["checkpoint"] == MAIN_CHECKPOINT else "")
            lines.append(f"| {name} | {m['n_attempts']} | {m['accuracy']:.3f} | {m['all']['text']['n_mixed_problems']} | {cell('text')} | "
                         f"{cell('probe')} | {diff} | {cell('length')} | {cell('hedging')} | {cell('mean_logprob')} |")
    return "\n".join(lines) + "\n"


def plot(ms: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyse.report import GRID, INK, INK_2, PROBE_COLOR, SURFACE, TEXT_COLOR

    x = np.arange(len(ms))
    labels = ["first\nstep" if m["checkpoint"] == FIRST_STEP else f"{m['checkpoint'] / 1000:g}k" for m in ms]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, facecolor=SURFACE)
    for ax, (metric, title) in zip(axes, (("within_problem_auroc", "Within problems"), ("auroc", "All attempts (mean over folds)"))):
        ax.set_facecolor(SURFACE)
        for name, color, dx in (("text", TEXT_COLOR, -0.06), ("probe", PROBE_COLOR, 0.06)):
            v = np.array([m["all"][name][metric] for m in ms])
            ci = np.array([m["ci"][name][metric] for m in ms])
            ax.plot(x + dx, v, color=color, lw=2, marker="o", ms=5, label=name)
            ax.vlines(x + dx, ci[:, 0], ci[:, 1], color=color, lw=1.5, alpha=0.6)
        ax.axhline(0.5, color=INK_2, lw=1, ls="--")
        ax.set_xticks(x, labels)
        ax.set_xlabel("tokens generated so far", color=INK_2)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        ax.grid(axis="y", color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUROC (95% CI)", color=INK_2)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["select", "run", "summary"])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--exclude-capped", action="store_true")
    args = ap.parse_args(argv)
    if args.command == "select":
        select(args.config, args.root)
    elif args.command == "run":
        run(args.config, args.root, args.exclude_capped)
    else:
        summary(args.config, args.root, args.exclude_capped)


if __name__ == "__main__":
    main()
