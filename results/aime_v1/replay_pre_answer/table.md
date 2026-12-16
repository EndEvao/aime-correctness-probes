# replay_pre_answer

Brackets: 95% CI (bootstrap over problems within folds, 2000 resamples, 95% percentile).

## all (909 attempts, 117 problems, accuracy 72.7%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.901 [0.849, 0.939] | 0.794 [0.714, 0.868] | 0.876 |
| probe | 0.899 [0.852, 0.931] | 0.768 [0.684, 0.850] | 0.877 |
| probe − text | -0.001 [-0.039, +0.034] | -0.026 [-0.102, +0.047] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 40 problems with both correct and incorrect attempts.

## strict (909 attempts, 117 problems, accuracy 72.7%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.901 [0.849, 0.939] | 0.794 [0.714, 0.868] | 0.876 |
| probe | 0.899 [0.852, 0.931] | 0.768 [0.684, 0.850] | 0.877 |
| probe − text | -0.001 [-0.039, +0.034] | -0.026 [-0.102, +0.047] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 40 problems with both correct and incorrect attempts.

Excluded: 0 capped, 27 without this position.

## Chosen settings per outer fold (validation only)

| fold | probe | text |
|---|---|---|
| 0 | layer=17,C=0.01 | C=100 |
| 1 | layer=20,C=0.0001 | C=100 |
| 2 | layer=20,C=0.001 | C=100 |
| 3 | layer=14,C=0.001 | C=10 |
| 4 | layer=23,C=0.01 | C=100 |
