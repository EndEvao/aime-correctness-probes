# replay_pre_answer_nocap

Brackets: 95% CI (bootstrap over problems within folds, 2000 resamples, 95% percentile).

## all (906 attempts, 117 problems, accuracy 73.0%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.895 [0.842, 0.936] | 0.780 [0.695, 0.859] | 0.875 |
| probe | 0.894 [0.844, 0.927] | 0.744 [0.665, 0.827] | 0.865 |
| probe − text | -0.002 [-0.039, +0.032] | -0.036 [-0.101, +0.029] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 39 problems with both correct and incorrect attempts.

## strict (906 attempts, 117 problems, accuracy 73.0%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.895 [0.842, 0.936] | 0.780 [0.695, 0.859] | 0.875 |
| probe | 0.894 [0.844, 0.927] | 0.744 [0.665, 0.827] | 0.865 |
| probe − text | -0.002 [-0.039, +0.032] | -0.036 [-0.101, +0.029] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 39 problems with both correct and incorrect attempts.

Excluded: 30 capped, 0 without this position.

## Chosen settings per outer fold (validation only)

| fold | probe | text |
|---|---|---|
| 0 | layer=17,C=0.01 | C=100 |
| 1 | layer=20,C=0.0001 | C=100 |
| 2 | layer=27,C=0.01 | C=10 |
| 3 | layer=14,C=0.001 | C=10 |
| 4 | layer=25,C=0.1 | C=100 |
