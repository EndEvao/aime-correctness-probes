# Follow-ups, replay_pre_answer

909 attempts, 117 problems, 40 with both correct and incorrect attempts. Brackets: 95% bootstrap CI over problems within folds.

| method | AUROC (mean over folds) | within-problem AUROC |
|---|---|---|
| length | 0.882 [0.837, 0.919] | 0.679 [0.578, 0.781] |
| self_consistency | 0.983 [0.971, 0.993] | 0.927 [0.862, 0.978] |
| text | 0.901 [0.849, 0.939] | 0.794 [0.714, 0.868] |
| text_masked | 0.903 [0.853, 0.940] | 0.793 [0.707, 0.870] |
| probe | 0.899 [0.852, 0.931] | 0.768 [0.684, 0.850] |
| probe_minus_length | 0.736 [0.656, 0.802] | 0.749 [0.673, 0.824] |
| text+probe | 0.916 [0.873, 0.946] | 0.802 [0.724, 0.876] |
| text+length | 0.908 [0.866, 0.942] | 0.754 [0.658, 0.844] |
| probe+length | 0.906 [0.861, 0.937] | 0.763 [0.668, 0.853] |
| sc+text | 0.987 [0.977, 0.996] | 0.956 [0.910, 0.991] |
| sc+probe | 0.985 [0.972, 0.994] | 0.950 [0.895, 0.992] |
| sc+text+probe | 0.987 [0.977, 0.996] | 0.955 [0.909, 0.991] |

## Key differences (paired)

| comparison | fold mean | within-problem |
|---|---|---|
| text+probe − text | [-0.007, +0.038] | [-0.046, +0.062] |
| text+probe − probe | [+0.002, +0.034] | [-0.002, +0.070] |
| probe+length − length | [+0.000, +0.045] | [+0.024, +0.144] |
| text+length − length | [+0.001, +0.050] | [+0.016, +0.131] |
| sc+probe − self_consistency | [-0.004, +0.008] | [-0.020, +0.068] |
| sc+text − self_consistency | [-0.000, +0.009] | [+0.002, +0.064] |
| sc+text+probe − sc+text | [-0.003, +0.003] | [-0.012, +0.008] |
| text_masked − text | [-0.007, +0.011] | [-0.030, +0.030] |
| probe_minus_length − probe | [-0.228, -0.106] | [-0.115, +0.073] |
| probe_minus_length − text_masked | [-0.239, -0.102] | [-0.131, +0.047] |

## Probe and length

- Spearman(probe score, log length): -0.776 overall, -0.375 within problems (mean over problems).
- Spearman(text score, log length): -0.756 overall, -0.492 within problems.
- Log length from activations, out-of-fold R²: best layer 5 (0.990); all layers in followups.json (descriptive; no choice depends on it).

Combinations are logistic regressions fitted inside each outer training fold on inner out-of-fold scores. text_masked: numbers and \boxed{} contents masked. probe_minus_length: log length regressed out of the activations inside each training fold.
