# LeakBench model comparison audit

**Team project · Varsha S Rao and collaborators**

How often does the score in a column ending in `_small` fall below the matching base score? This analysis pairs the two values within each model, seed and test set.

## Results across five test sets

The recorded `_small` score was lower in **58 of 60 pairs**. All four models had a lower mean in those columns. FPN PVTv2-B2 had the highest mean in both groups and the narrowest range across the three seeds.

| Model | Base mean | Small mean | Mean gap | Base range | Small range |
|---|---:|---:|---:|---:|---:|
| FPN PVTv2-B2 | 0.85056 | 0.81211 | 0.03845 | 0.00472 | 0.00644 |
| SegFormer B2 | 0.84384 | 0.80607 | 0.03777 | 0.00782 | 0.00734 |
| U-Net R34 | 0.80198 | 0.76151 | 0.04047 | 0.03846 | 0.03796 |
| XAttn | 0.83349 | 0.79651 | 0.03698 | 0.01758 | 0.02034 |

The **gap** is base minus small. The **range** is the highest seed mean minus the lowest. A smaller range indicates less variation in these three runs.

## Two exceptions on ColonDB

At seed 43, the U-Net R34 score rose from 0.7011 to 0.7034 and the XAttn score rose from 0.7550 to 0.7615. All 20 model and test set combinations still had lower small scores after averaging over seeds.

## Evidence and limits

The source was the saved LeakBench results table for manifest `v2.csv`. The extract keeps only the model label, seed and ten aggregate test columns. The analysis code is new. It does not rerun training or require images, predictions or checkpoints.

The source table does not specify the scoring formula, the definition of `_small` or the number of observations per group. The labels refer only to the columns. The differences cannot establish an effect of lesion size or a change in clinical performance. The groups may overlap. These descriptive results are separate from the timing and blur experiments.

For each model and seed, average the five scores for ClinicDB, ColonDB, CVC-300, ETIS and Kvasir with equal weight. Then average the three seed means (42, 43 and 44). Each test set has equal influence regardless of sample count. Calculate differences before rounding. The script prints five decimal places to make its arithmetic reproducible from the rounded inputs.

## Run the audit

Use Python 3.10 or later in the repository root. The comparison uses only the standard library.

```sh
python compare_models.py
python -m unittest -v test_compare_models
```

The script reads `model_scores.csv`, checks that every expected run occurs once and prints the overall and per-test-set summaries followed by every pair where small equals or exceeds base. Range B and range S refer to base and small respectively. The existing inference benchmark has its own dependencies.
