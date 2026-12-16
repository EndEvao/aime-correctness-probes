# Baselines, replay_pre_answer_nocap

906 attempts, 117 problems; within-problem AUROC over 39 problems with both correct and incorrect attempts. Brackets: 95% bootstrap CI over problems within folds.

| method | AUROC (mean over folds) | within-problem AUROC | probe − method, fold mean | probe − method, within-problem |
|---|---|---|---|---|
| length | 0.881 [0.835, 0.918] | 0.670 [0.567, 0.774] | [-0.019, +0.040] | [+0.006, +0.139] |
| hedging | 0.617 [0.526, 0.710] | 0.500 [0.409, 0.597] | [+0.166, +0.374] | [+0.140, +0.352] |
| mean_logprob | 0.590 [0.486, 0.672] | 0.433 [0.335, 0.531] | [+0.207, +0.410] | [+0.164, +0.460] |
| self_consistency | 0.983 [0.971, 0.993] | 0.925 [0.860, 0.977] | [-0.139, -0.058] | [-0.281, -0.081] |
| text | 0.895 [0.842, 0.936] | 0.780 [0.695, 0.859] | [-0.039, +0.032] | [-0.101, +0.029] |
| probe | 0.894 [0.844, 0.927] | 0.744 [0.665, 0.827] | — | — |

Self-consistency compares final answers across attempts; every other method sees only the reasoning up to the probe position.
