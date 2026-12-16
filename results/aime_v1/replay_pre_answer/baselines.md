# Baselines, replay_pre_answer

909 attempts, 117 problems; within-problem AUROC over 40 problems with both correct and incorrect attempts. Brackets: 95% bootstrap CI over problems within folds.

| method | AUROC (mean over folds) | within-problem AUROC | probe − method, fold mean | probe − method, within-problem |
|---|---|---|---|---|
| length | 0.882 [0.837, 0.919] | 0.679 [0.578, 0.781] | [-0.013, +0.044] | [+0.016, +0.160] |
| hedging | 0.611 [0.521, 0.705] | 0.488 [0.393, 0.583] | [+0.175, +0.390] | [+0.167, +0.398] |
| mean_logprob | 0.584 [0.478, 0.667] | 0.429 [0.333, 0.527] | [+0.217, +0.425] | [+0.191, +0.488] |
| self_consistency | 0.983 [0.971, 0.993] | 0.927 [0.862, 0.978] | [-0.130, -0.054] | [-0.266, -0.057] |
| text | 0.901 [0.849, 0.939] | 0.794 [0.714, 0.868] | [-0.039, +0.034] | [-0.102, +0.047] |
| probe | 0.899 [0.852, 0.931] | 0.768 [0.684, 0.850] | — | — |

Self-consistency compares final answers across attempts; every other method sees only the reasoning up to the probe position.
