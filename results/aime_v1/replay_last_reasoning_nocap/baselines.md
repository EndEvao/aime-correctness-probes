# Baselines, replay_last_reasoning_nocap

906 attempts, 117 problems; within-problem AUROC over 39 problems with both correct and incorrect attempts. Brackets: 95% bootstrap CI over problems within folds.

| method | AUROC (mean over folds) | within-problem AUROC | probe − method, fold mean | probe − method, within-problem |
|---|---|---|---|---|
| length | 0.881 [0.835, 0.918] | 0.670 [0.567, 0.774] | [-0.009, +0.057] | [+0.013, +0.159] |
| hedging | 0.616 [0.526, 0.710] | 0.500 [0.409, 0.597] | [+0.184, +0.387] | [+0.138, +0.372] |
| mean_logprob | 0.591 [0.487, 0.673] | 0.433 [0.335, 0.531] | [+0.220, +0.424] | [+0.163, +0.473] |
| self_consistency | 0.983 [0.971, 0.993] | 0.925 [0.860, 0.977] | [-0.125, -0.043] | [-0.283, -0.063] |
| text | 0.896 [0.842, 0.936] | 0.782 [0.697, 0.860] | [-0.015, +0.037] | [-0.113, +0.055] |
| probe | 0.908 [0.859, 0.942] | 0.756 [0.651, 0.852] | — | — |

Self-consistency compares final answers across attempts; every other method sees only the reasoning up to the probe position.
