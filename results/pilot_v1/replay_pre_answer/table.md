# replay_pre_answer

Brackets: 95% CI (bootstrap over problems within folds, 2000 resamples, 95% percentile).

## all (798 attempts, 100 problems, accuracy 96.5%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.892 [0.799, 0.949] | 0.544 [0.337, 0.763] | 0.817 |
| probe | 0.927 [0.853, 0.973] | 0.674 [0.493, 0.845] | 0.862 |
| probe − text | +0.035 [-0.030, +0.109] | +0.130 [-0.048, +0.344] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 8 problems with both correct and incorrect attempts.

## strict (646 attempts, 81 problems, accuracy 97.2%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.912 [0.800, 0.981] | 0.586 [0.359, 0.829] | 0.835 |
| probe | 0.922 [0.838, 0.983] | 0.723 [0.531, 0.883] | 0.895 |
| probe − text | +0.011 [-0.051, +0.085] | +0.137 [-0.083, +0.389] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 7 problems with both correct and incorrect attempts.

Excluded: 0 capped, 2 without this position.

## Chosen settings per outer fold (validation only)

| fold | probe | text |
|---|---|---|
| 0 | layer=11,C=0.1 | C=10 |
| 1 | layer=10,C=10 | C=100 |
| 2 | layer=20,C=0.0001 | C=10 |
| 3 | layer=4,C=0.001 | C=1 |
| 4 | layer=20,C=0.001 | C=10 |
