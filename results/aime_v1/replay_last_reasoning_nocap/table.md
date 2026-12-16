# replay_last_reasoning_nocap

Brackets: 95% CI (bootstrap over problems within folds, 2000 resamples, 95% percentile).

## all (906 attempts, 117 problems, accuracy 73.0%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.896 [0.842, 0.936] | 0.782 [0.697, 0.860] | 0.875 |
| probe | 0.908 [0.859, 0.942] | 0.756 [0.651, 0.852] | 0.881 |
| probe − text | +0.012 [-0.015, +0.037] | -0.026 [-0.113, +0.055] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 39 problems with both correct and incorrect attempts.

## strict (906 attempts, 117 problems, accuracy 73.0%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.896 [0.842, 0.936] | 0.782 [0.697, 0.860] | 0.875 |
| probe | 0.908 [0.859, 0.942] | 0.756 [0.651, 0.852] | 0.881 |
| probe − text | +0.012 [-0.015, +0.037] | -0.026 [-0.113, +0.055] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 39 problems with both correct and incorrect attempts.

Excluded: 30 capped, 0 without this position.

## Chosen settings per outer fold (validation only)

| fold | probe | text |
|---|---|---|
| 0 | layer=21,C=0.01 | C=100 |
| 1 | layer=19,C=0.0001 | C=100 |
| 2 | layer=13,C=0.001 | C=10 |
| 3 | layer=15,C=0.001 | C=10 |
| 4 | layer=7,C=0.01 | C=100 |
