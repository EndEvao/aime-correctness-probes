"""Does giving the text arm the problem statement close its early gap to the probe?

    python -m analyse.problem_text --config configs/aime_v1.yaml [--exclude-capped]

The probe's activations come after the model has read the problem statement; the text arm in analyse.report and
analyse.checkpoints reads only the reasoning. This adds text arms that also read the statement, at every early
checkpoint and at pre_answer. Agreed with the author on 2026-11-29 after the checkpoint results were seen, so it
is a follow-up, not a pre-specified comparison. The arms below were fixed before any of their scores were seen.

    problem               statement only (the same score for every attempt of a problem at one checkpoint, so its
                          within-problem AUROC is 0.5 by construction)
    problem+text          PRIMARY: separate TF-IDF blocks for statement and reasoning, so that a long trace does
                          not drown the statement
    problem+text_concat   one TF-IDF over statement + blank line + reasoning

A statement n-gram must occur in at least two training problems (min_df = attempts per problem + 1 in attempts);
otherwise it could only identify one training problem. The other settings are those of the existing text arm.
Nothing else is refitted: text, probe and mean log-probability scores are read from the finished runs, and the
folds are recomputed and must match. Bootstrap draws depend only on the problems, folds and seed, so they are
the same as before. The results of earlier scripts are not modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from analyse.baselines import signal_candidate
from analyse.checkpoints import CHECKPOINTS, checkpoint_name
from analyse.data import KEY, load_attempts
from analyse.evaluate import Candidate, bootstrap_ci, nested_cv, summarise
from analyse.methods import TEXT_C_GRID, tfidf_candidates
from common import REPO_ROOT, load_config, run_metadata

PRIMARY = "problem+text"
NEW = ["problem", PRIMARY, "problem+text_concat"]
METHODS = ["text", *NEW, "mean_logprob", "probe"]  # probe last, so bootstrap_ci gives "probe - X"


def problem_statement(prompt: str, instruction: str) -> str:
    """The problem text inside a decoded chat prompt. Fails if the prompt is not in the expected form."""
    head, tail = "<|im_start|>user\n", f"\n\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
    if not (prompt.startswith(head) and prompt.endswith(tail)):
        raise ValueError(f"unexpected prompt form: {prompt[:80]!r} ... {prompt[-80:]!r}")
    return prompt[len(head):-len(tail)]


def block_candidates(problems: list[str], texts: list[str] | None, problem_min_df: int,
                     c_grid: list[float] = TEXT_C_GRID) -> list[Candidate]:
    """TF-IDF on the statement and, if given, a separate TF-IDF block on the reasoning; fitted in training folds."""
    X = np.empty((len(problems), 1 if texts is None else 2), dtype=object)
    X[:, 0] = problems
    if texts is not None:
        X[:, 1] = texts

    def make(c: float):
        def build():
            blocks = [("problem", TfidfVectorizer(ngram_range=(1, 2), min_df=problem_min_df, sublinear_tf=True), 0)]
            if texts is not None:
                blocks.append(("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), 1))
            return make_pipeline(ColumnTransformer(blocks), LogisticRegression(C=c, max_iter=5000))
        return build

    return [Candidate(name=f"C={c:g}", params={"C": c}, X=X, make=make(c)) for c in c_grid]


def evaluate(a: pd.DataFrame, problems: list[str], texts: list[str], old: dict[str, np.ndarray], fold: np.ndarray,
             seed: int, n_boot: int, n_jobs: int = -1) -> tuple[dict, pd.DataFrame]:
    """Score the new arms on attempts `a` and compare with already computed scores `old` on the same folds."""
    y, pids, levels = a["correct"].to_numpy().astype(int), a["problem_id"].to_numpy(), a["level"].to_numpy()
    min_df = int(a.groupby("problem_id").size().max()) + 1
    arms = {
        "problem": block_candidates(problems, None, min_df),
        PRIMARY: block_candidates(problems, texts, min_df),
        "problem+text_concat": tfidf_candidates([f"{p}\n\n{t}" for p, t in zip(problems, texts)]),
    }
    res = {m: nested_cv(c, y, pids, levels, seed=seed, n_jobs=n_jobs) for m, c in arms.items()}
    for m, r in res.items():
        if not np.array_equal(r.fold, fold):
            raise AssertionError(f"{m}: folds differ from the finished run")
    scores = {m: (res[m].scores if m in res else np.asarray(old[m], dtype=float)) for m in METHODS}
    metrics = {
        "n_attempts": len(a),
        "n_problems": int(len(np.unique(pids))),
        "problem_min_df": min_df,
        "all": {m: summarise(y, s, pids, fold) for m, s in scores.items()},
        "chosen": {m: r.chosen for m, r in res.items()},
        "ci": bootstrap_ci(y, scores, pids, fold, n_boot=n_boot, seed=seed),
    }
    return metrics, a[KEY + ["correct"]].assign(fold=fold, **scores)


def check_reproduces(new: dict, old: dict, where: str) -> None:
    """The point estimates and CIs of text and probe must equal those of the finished run."""
    for m in ("text", "probe"):
        for metric in ("auroc", "within_problem_auroc"):
            if not (np.isclose(new["all"][m][metric], old["all"][m][metric])
                    and np.allclose(new["ci"][m][metric], old["ci"][m][metric])):
                raise AssertionError(f"{where}: {m} {metric} differs from the finished run")


def run(config_path: Path, root: Path = REPO_ROOT, exclude_capped: bool = False, n_jobs: int = -1) -> Path:
    from transformers import AutoTokenizer

    config = load_config(config_path)
    run_name, seed = config["run_name"], int(config.get("analysis_seed", 0))
    n_boot = int(config.get("bootstrap_resamples", 2000))
    suffix = "_nocap" if exclude_capped else ""
    res_dir = root / "results" / run_name
    out = res_dir / f"problem_text{suffix}"
    out.mkdir(parents=True, exist_ok=True)

    attempts = load_attempts(root / "data" / run_name)
    tok = AutoTokenizer.from_pretrained(attempts["model_id"].iloc[0], revision=attempts["revision"].iloc[0])
    attempts["problem_text"] = [problem_statement(tok.decode(ids), config["prompt_instruction"])
                                for ids in attempts["prompt_ids"]]
    meta = run_metadata(config, analysis={"script": "analyse.problem_text", "exclude_capped": exclude_capped,
                                          "seed": seed, "n_boot": n_boot})

    def finish(name: str, a: pd.DataFrame, texts: list[str], old: dict, fold: np.ndarray, old_metrics: dict) -> None:
        metrics, preds = evaluate(a, list(a["problem_text"]), texts, old, fold, seed, n_boot, n_jobs)
        check_reproduces(metrics, old_metrics, name)
        (out / f"{name}.json").write_text(json.dumps({"position": name, **metrics, "meta": meta}, indent=2))
        preds.to_parquet(out / f"{name}.parquet", index=False)
        print(f"done {name}", flush=True)

    for t in CHECKPOINTS:
        name = checkpoint_name(t)
        src = res_dir / f"checkpoints{suffix}"
        p = pd.read_parquet(src / f"{name}.parquet")
        a = p[KEY + ["gen_idx"]].merge(attempts, on=KEY, how="left", validate="one_to_one")
        texts = [tok.decode(ids[:k + 1]) for ids, k in zip(a["gen_ids"], a["gen_idx"])]
        old = {m: p[m].to_numpy() for m in ("text", "mean_logprob", "probe")}
        finish(name, a, texts, old, p["fold"].to_numpy(), json.loads((src / f"{name}.json").read_text()))

    src = res_dir / f"replay_pre_answer{suffix}"
    p = pd.read_parquet(src / "predictions.parquet").sort_values(KEY).reset_index(drop=True)
    a = p[KEY].merge(attempts, on=KEY, how="left", validate="one_to_one")
    n = a["pre_answer_gen_idx"].to_numpy(dtype=float) + 1
    lp = np.array([np.mean(x[:int(k)]) for x, k in zip(a["token_logprobs"], n)])
    r = nested_cv(signal_candidate(lp, "mean_logprob"), a["correct"].to_numpy().astype(int), a["problem_id"].to_numpy(),
                  a["level"].to_numpy(), seed=seed, n_jobs=1)
    old = {"text": p["text_score"].to_numpy(), "probe": p["probe_score"].to_numpy(), "mean_logprob": r.scores}
    report = json.loads((src / "metrics.json").read_text())
    finish("pre_answer", a, list(a["text_pre_answer"].fillna("")), old, p["fold"].to_numpy(),
           {"all": report["all"], "ci": report["ci"]["all"]})

    names = [checkpoint_name(t) for t in CHECKPOINTS] + ["pre_answer"]
    (out / "table.md").write_text(markdown([json.loads((out / f"{n}.json").read_text()) for n in names]))
    return out


def markdown(ms: list[dict]) -> str:
    lines = ["Text arms that also read the problem statement. Follow-up analysis; primary arm: problem+text. "
             "Brackets: 95% bootstrap CI over problems (no refitting)."]
    for metric, title in (("auroc", "AUROC, mean over folds"), ("within_problem_auroc", "Within-problem AUROC")):
        head = [*METHODS, *(f"probe − {m}" for m in METHODS[:-1]), f"{PRIMARY} − text"]
        lines += ["", f"## {title}", "", "| position | attempts | " + " | ".join(head) + " |", "|---" * (len(head) + 2) + "|"]
        for m in ms:
            v = lambda k: m["all"][k][metric]
            cell = lambda k: "{:.3f} [{:.3f}, {:.3f}]".format(v(k), *m["ci"][k][metric])
            diff = lambda b, a: "{:+.3f} [{:+.3f}, {:+.3f}]".format(v(b) - v(a), *m["ci"][f"{b} - {a}"][metric])
            cells = [*map(cell, METHODS), *(diff("probe", k) for k in METHODS[:-1]), diff(PRIMARY, "text")]
            lines.append(f"| {m['position']} | {m['n_attempts']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--exclude-capped", action="store_true")
    args = ap.parse_args(argv)
    print((run(args.config, args.root, args.exclude_capped) / "table.md").read_text())


if __name__ == "__main__":
    main()
