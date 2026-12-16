# replay_last_reasoning

Brackets: 95% CI (bootstrap over problems within folds, 2000 resamples, 95% percentile).

## all (909 attempts, 117 problems, accuracy 72.7%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.901 [0.849, 0.939] | 0.796 [0.717, 0.870] | 0.876 |
| probe | 0.907 [0.858, 0.942] | 0.778 [0.680, 0.869] | 0.882 |
| probe − text | +0.006 [-0.024, +0.031] | -0.018 [-0.104, +0.062] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 40 problems with both correct and incorrect attempts.

## strict (909 attempts, 117 problems, accuracy 72.7%)

| method | AUROC (mean over folds) | within-problem AUROC | AUROC (pooled, for reference) |
|---|---|---|---|
| text (TF-IDF) | 0.901 [0.849, 0.939] | 0.796 [0.717, 0.870] | 0.876 |
| probe | 0.907 [0.858, 0.942] | 0.778 [0.680, 0.869] | 0.882 |
| probe − text | +0.006 [-0.024, +0.031] | -0.018 [-0.104, +0.062] | |

Pooled AUROC mixes fold-specific model offsets and is biased; the headline is the fold mean.

Within-problem AUROC uses the 40 problems with both correct and incorrect attempts.

Excluded: 0 capped, 27 without this position.

## Chosen settings per outer fold (validation only)

| fold | probe | text |
|---|---|---|
| 0 | layer=21,C=0.01 | C=100 |
| 1 | layer=23,C=0.0001 | C=100 |
| 2 | layer=13,C=0.001 | C=100 |
| 3 | layer=15,C=0.001 | C=10 |
| 4 | layer=7,C=0.01 | C=100 |
