# Can a linear probe tell which math attempt will succeed?

At a 2,000-token checkpoint, a linear probe on Qwen3-4B activations ranked correct AIME solutions above incorrect ones with **0.745 AUROC** across held-out problems. When asked to rank two attempts **on the same problem**, the probe scored **0.429** and a TF-IDF classifier reading the same reasoning prefix scored **0.476**. The paired difference was **−0.047** (95% interval **−0.169 to +0.075**). The study found no early probe advantage on this test. The interval leaves room for meaningful differences in either direction.

Qwen3-4B generated eight attempts on each of 117 AIME problems from 2022–2025. Of 936 attempts, 661 were correct. The model solved 56 problems every time and missed 19 every time. The remaining **42 mixed-outcome problems** let us ask which attempt would succeed while holding the problem fixed.

| Position | Eligible attempts / mixed problems | Ranking measure | Text | Probe | Probe minus text (95% interval) |
|---|---:|---|---:|---:|---:|
| 2k tokens | 935 / 42 | Within problem | 0.476 | 0.429 | −0.047 [−0.169, +0.075] |
| 2k tokens | 935 / 42 | Across attempts, mean over folds | 0.685 | 0.745 | +0.060 [−0.004, +0.121] |
| Late reasoning | 909 / 40 | Within problem | 0.794 | 0.768 | −0.026 [−0.102, +0.047] |
| Late reasoning | 909 / 40 | Across attempts, mean over folds | 0.901 | 0.899 | −0.001 [−0.039, +0.034] |

Within-problem AUROC gives each mixed-outcome problem equal weight. A score of 0.5 is chance ranking. At each early checkpoint, both methods see through the last completed reasoning step before the token budget. Later checkpoints include progressively fewer attempts. The connected points describe those changing groups.

![Text and probe AUROC at eight checkpoints, shown within problems and across held-out attempts](results/aime_v1/checkpoints/checkpoints.png)

**By late reasoning, both methods can rank attempts.** The position called `pre_answer` is defined relative to the last formatted answer block in the reasoning. Of 909 prefixes, 304 already contained an earlier boxed marker. In 300 cases the last boxed answer in that prefix matched the eventual extracted answer. The late scores therefore say little about when the model first reached its conclusion. [Boundary audit](results/aime_v1/attempt_audit.csv)

**Once all answers are available, agreement is a strong benchmark.** The fraction of the other seven attempts giving the same answer achieved **0.927 within-problem AUROC** [0.862, 0.978] on the 909 attempts used in the late comparison. This measures the ranking of completed solutions and requires the sibling answers. [Baseline table](results/aime_v1/replay_pre_answer/baselines.md)

## Verify the results on CPU

From this directory, use Python 3.11 and run the following commands. The verifier reads the released out-of-fold predictions, checks their labels against the audit, and recomputes the point estimates and paired problem-bootstrap intervals. It requires no model, dataset download, or GPU.

```sh
python -m pip install -r requirements-verify.txt
python verify_results.py
```

The [methods and reproduction notes](METHODS.md) cover collection, grading corrections, splits, interval construction, the MATH-500 pilot, and the distinction between rescoring and refitting. The [full checkpoint table](results/aime_v1/checkpoints/table.md), [cap sensitivity](results/aime_v1/checkpoints_nocap/table.md), [length and masking controls](results/aime_v1/replay_pre_answer/followups.md), and [problem-statement comparison](results/aime_v1/problem_text/table.md) include the secondary analyses.
