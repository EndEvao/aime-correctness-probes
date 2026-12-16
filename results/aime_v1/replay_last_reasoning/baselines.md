# Baselines, replay_last_reasoning

909 attempts, 117 problems; within-problem AUROC over 40 problems with both correct and incorrect attempts. Brackets: 95% bootstrap CI over problems within folds.

| method | AUROC (mean over folds) | within-problem AUROC | probe − method, fold mean | probe − method, within-problem |
|---|---|---|---|---|
| length | 0.882 [0.837, 0.919] | 0.679 [0.578, 0.781] | [-0.011, +0.056] | [+0.030, +0.170] |
| hedging | 0.611 [0.521, 0.705] | 0.488 [0.393, 0.583] | [+0.188, +0.393] | [+0.170, +0.408] |
| mean_logprob | 0.585 [0.480, 0.668] | 0.429 [0.333, 0.527] | [+0.224, +0.430] | [+0.198, +0.499] |
| self_consistency | 0.983 [0.971, 0.993] | 0.927 [0.862, 0.978] | [-0.125, -0.043] | [-0.258, -0.047] |
| text | 0.901 [0.849, 0.939] | 0.796 [0.717, 0.870] | [-0.024, +0.031] | [-0.104, +0.062] |
| probe | 0.907 [0.858, 0.942] | 0.778 [0.680, 0.869] | — | — |

Self-consistency compares final answers across attempts; every other method sees only the reasoning up to the probe position.
