"""Run the pilot analysis end to end and write every table and plot into results/<run>/<variant>/.

    python -m analyse.report --config configs/pilot.yaml
    python -m analyse.report --config configs/pilot.yaml --exclude-capped
    python -m analyse.report --config configs/pilot.yaml --source generation --position last_reasoning

This is the only place that writes results, so no number in the write-up is copied by hand (rule 8).
Every headline number carries a 95% bootstrap CI over problems (claude.md: Confidence intervals).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyse.data import load_attempts, load_position, n_layers
from analyse.evaluate import CVResult, bootstrap_ci, nested_cv, summarise
from analyse.methods import probe_candidates, tfidf_candidates
from common import REPO_ROOT, load_config, write_metadata

# Chart colours: validated categorical slots 1-2 (dataviz reference palette, light mode)
PROBE_COLOR, TEXT_COLOR = "#2a78d6", "#eb6834"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def run(
    config_path: Path,
    root: Path = REPO_ROOT,
    source: str = "replay",
    position: str = "pre_answer",
    exclude_capped: bool = False,
    n_jobs: int = -1,
    n_boot: int | None = None,
) -> Path:
    config = load_config(config_path)
    run_name = config["run_name"]
    variant = f"{source}_{position}" + ("_nocap" if exclude_capped else "")
    out_dir = root / "results" / run_name / variant
    seed = int(config.get("analysis_seed", 0))
    n_boot = int(config.get("bootstrap_resamples", 2000)) if n_boot is None else n_boot

    attempts = load_attempts(root / "data" / run_name)
    n_total = len(attempts)
    if exclude_capped:
        attempts = attempts[~attempts["hit_cap"].astype(bool)].reset_index(drop=True)
    n_after_cap = len(attempts)

    act_dir = root / "activations" / run_name / source
    layers = list(range(n_layers(act_dir)))
    acts, available = load_position(act_dir, position, attempts, layers)
    # Both methods are scored on exactly the same attempts
    attempts = attempts[available].reset_index(drop=True)

    y = attempts["correct"].to_numpy().astype(int)
    pids = attempts["problem_id"].to_numpy()
    levels = attempts["level"].to_numpy()

    # The text arm reads exactly the span the probe position has seen
    text_col = {"pre_answer": "text_pre_answer", "last_reasoning": "text_reasoning"}[position]
    text = nested_cv(tfidf_candidates(attempts[text_col].tolist()), y, pids, levels, seed=seed, n_jobs=n_jobs)
    probe = nested_cv(probe_candidates(acts, layers), y, pids, levels, seed=seed, n_jobs=n_jobs)

    strict = attempts["strict"].to_numpy()
    assert np.array_equal(text.fold, probe.fold), "both methods must use the same outer folds"
    fold = text.fold
    metrics = {
        "variant": variant,
        "counts": {
            "attempts_total": n_total,
            "excluded_capped": n_total - n_after_cap,
            "excluded_no_position": int((~available).sum()),
            "attempts_scored": len(attempts),
        },
        "all": {m: summarise(y, r.scores, pids, fold) for m, r in (("text", text), ("probe", probe))},
        "strict": {m: summarise(y[strict], r.scores[strict], pids[strict], fold[strict])
                   for m, r in (("text", text), ("probe", probe))} if strict.any() else None,
        "chosen": {"text": text.chosen, "probe": probe.chosen},
    }
    both = {"text": text.scores, "probe": probe.scores}
    metrics["ci"] = {
        "method": f"bootstrap over problems within folds, {n_boot} resamples, 95% percentile",
        "all": bootstrap_ci(y, both, pids, fold, n_boot=n_boot, seed=seed),
        "strict": bootstrap_ci(y[strict], {m: s[strict] for m, s in both.items()}, pids[strict], fold[strict],
                               n_boot=n_boot, seed=seed) if strict.any() else None,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    preds = attempts[["problem_id", "attempt_id", "level", "correct", "strict", "hit_cap"]].copy()
    preds["fold"] = text.fold
    preds["text_score"] = text.scores
    preds["probe_score"] = probe.scores
    preds.to_parquet(out_dir / "predictions.parquet", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "table.md").write_text(markdown_table(metrics))
    plot(metrics, text, probe, layers, out_dir / "auroc.png")
    write_metadata(out_dir, config, analysis={"source": source, "position": position,
                                              "exclude_capped": exclude_capped, "seed": seed, "n_boot": n_boot})
    return out_dir


def markdown_table(metrics: dict) -> str:
    lines = [f"# {metrics['variant']}", "", f"Brackets: 95% CI ({metrics['ci']['method']}).", ""]

    def cell(est: float, ci: list[float], signed: bool = False) -> str:
        f = "{:+.3f}" if signed else "{:.3f}"
        return f"{f.format(est)} [{f.format(ci[0])}, {f.format(ci[1])}]"

    for subset in ("all", "strict"):
        if not metrics[subset]:
            continue
        t, p, ci = metrics[subset]["text"], metrics[subset]["probe"], metrics["ci"][subset]
        d = ci["probe - text"]
        lines += [
            f"## {subset} ({t['n_attempts']} attempts, {t['n_problems']} problems, accuracy {t['accuracy']:.1%})",
            "",
            "| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |",
            "|---|---|---|---|",
            f"| text (TF-IDF) | {cell(t['auroc'], ci['text']['auroc'])} | "
            f"{cell(t['within_problem_auroc'], ci['text']['within_problem_auroc'])} | {t['auroc_pooled']:.3f} |",
            f"| probe | {cell(p['auroc'], ci['probe']['auroc'])} | "
            f"{cell(p['within_problem_auroc'], ci['probe']['within_problem_auroc'])} | {p['auroc_pooled']:.3f} |",
            f"| probe − text | {cell(p['auroc'] - t['auroc'], d['auroc'], True)} | "
            f"{cell(p['within_problem_auroc'] - t['within_problem_auroc'], d['within_problem_auroc'], True)} | |",
            "",
            "Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.",
            "",
            f"Within-problem AUROC uses the {t['n_mixed_problems']} problems with both correct and incorrect attempts.",
            "",
        ]
    c = metrics["counts"]
    lines += [f"Excluded: {c['excluded_capped']} capped, {c['excluded_no_position']} without this position.", ""]
    lines += ["## Chosen settings per outer fold (validation only)", "", "| fold | probe | text |", "|---|---|---|"]
    for p, t in zip(metrics["chosen"]["probe"], metrics["chosen"]["text"]):
        lines.append(f"| {p['fold']} | {p['name']} | {t['name']} |")
    return "\n".join(lines) + "\n"


def plot(metrics: dict, text: CVResult, probe: CVResult, layers: list[int], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 2.2]}, facecolor=SURFACE)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0.5, color=INK_2, linewidth=1, linestyle=":")

    # Left: held-out AUROC per method, with 95% bootstrap CI whiskers
    vals = [metrics["all"]["text"]["auroc"], metrics["all"]["probe"]["auroc"]]
    cis = [metrics["ci"]["all"]["text"]["auroc"], metrics["ci"]["all"]["probe"]["auroc"]]
    for x, v, ci, color in zip([0, 1], vals, cis, [TEXT_COLOR, PROBE_COLOR]):
        ax1.plot([x, x], ci, color=color, linewidth=2, solid_capstyle="round")
        ax1.plot([x], [v], "o", markersize=10, color=color, markeredgecolor=SURFACE, markeredgewidth=2)
        ax1.annotate(f"{v:.3f}", (x, v), xytext=(12, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    ax1.set_xticks([0, 1], ["Text (TF-IDF)", "Probe"], color=INK)
    ax1.set_xlim(-0.5, 1.8)
    ax1.set_ylabel("AUROC, held-out problems (95% CI)", color=INK_2, fontsize=9)
    ax1.set_title("Predicting a correct attempt", color=INK, fontsize=11, loc="left")

    # Right: validation AUROC by layer (best C per layer, mean over outer folds), text as reference
    probe_by_layer = []
    for layer in layers:
        per_fold = [max(v for n, v in fold.items() if n.startswith(f"layer={layer},")) for fold in probe.val_auroc]
        probe_by_layer.append(np.nanmean(per_fold))
    text_val = np.nanmean([max(fold.values()) for fold in text.val_auroc])
    ax2.plot(layers, probe_by_layer, color=PROBE_COLOR, linewidth=2, label="Probe")
    ax2.plot([layers[0], layers[-1]], [text_val, text_val], color=TEXT_COLOR, linewidth=2, linestyle="--",
             label="Text (TF-IDF)")
    # Direct labels just past the line ends (room made by the extended x-limit), legend above the plot
    ax2.set_xlim(layers[0] - 0.5, layers[-1] + max(1.5, 0.12 * len(layers)))
    ax2.annotate("Probe", (layers[-1], probe_by_layer[-1]), xytext=(8, 0), textcoords="offset points",
                 va="center", color=INK, fontsize=9,
                 bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1})
    ax2.annotate("Text", (layers[-1], text_val), xytext=(8, 0), textcoords="offset points",
                 va="center", color=INK, fontsize=9,
                 bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1})
    ax2.set_xlabel("Layer", color=INK_2, fontsize=9)
    ax2.set_ylabel("AUROC, validation folds", color=INK_2, fontsize=9)
    ax2.set_title("Probe by layer (selection data, not test)", color=INK, fontsize=11, loc="left", pad=24)
    ax2.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
               labelcolor=INK, borderaxespad=0.2)
    ax1.set_title("Predicting a correct attempt", color=INK, fontsize=11, loc="left", pad=24)

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="folder containing data/, activations/, results/")
    ap.add_argument("--source", default="replay", choices=["replay", "generation"])
    ap.add_argument("--position", default="pre_answer", choices=["pre_answer", "last_reasoning"])
    ap.add_argument("--exclude-capped", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args(argv)
    out = run(args.config, args.root, args.source, args.position, args.exclude_capped, args.n_jobs)
    print((out / "table.md").read_text())
    print(f"written to {out}")


if __name__ == "__main__":
    main()
