# Experiment log

Append one block per run worth remembering. Measured numbers only.

## 2026-12-08 -- dataset validation (phase 1)

Config: `sim_default.yaml`, 8 runs, 300 s, 50 nodes, 10% blackhole, 6% grayhole,
10% congested, link error 0.02, observation coverage 0.75.

Dataset: 12,000 raw rows, 5,553 after the `obs_rx >= 3` filter.
Classes: normal 3,953 / blackhole 1,012 / grayhole 588.

Mean observed forwarding ratio: blackhole 0.07, grayhole 0.53, normal 0.85,
congested honest 0.64. The congested group overlaps grayhole, as intended.

Quick RandomForest (300 trees, balanced weights, GroupShuffleSplit 0.25):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| normal | 0.988 | 0.938 | 0.962 |
| blackhole | 0.997 | 0.997 | 0.997 |
| grayhole | 0.520 | 0.857 | 0.647 |

Macro F1 0.869. False-positive rate on congested honest nodes: 0.33 for the
forest, 0.29 for the threshold rule.

Reading: blackholes are trivially separable; grayhole precision is the weak
point, and the forest does not yet beat the classic watchdog rule on the
congestion confounder. Both are the substance of the report.

## 2026-12-08 -- model comparison (phase 2)

Config: `sim_default.yaml` (12 runs, 300 s, 50 nodes, 10% blackhole, 6% grayhole,
10% congested, link error 0.02, coverage 0.75) + `train.yaml` (multiclass,
GroupShuffleSplit by node, test 0.25, seed 42, balanced weights, 5-fold
StratifiedGroupKFold on the training groups).

Dataset: 18,000 raw rows, 8,397 after the `obs_rx >= 3` filter. Classes: normal
5,990 / blackhole 1,528 / grayhole 879; 765 normal rows are congested.
(Supersedes the 8-run numbers above: the default config now has 12 runs.)

Held-out test scores:

| Model | Acc | Macro F1 | F1 black | F1 gray | Congested FPR | ROC-AUC | CV macro F1 |
|---|---|---|---|---|---|---|---|
| threshold_baseline | 0.793 | 0.686 | 0.893 | 0.310 | 0.648 | 0.838 | 0.654 +/- 0.022 |
| decision_tree | 0.952 | 0.902 | 0.991 | 0.748 | 0.239 | 0.985 | 0.887 +/- 0.013 |
| random_forest | 0.970 | 0.936 | 0.993 | 0.834 | 0.273 | 0.996 | 0.902 +/- 0.020 |
| xgboost | 0.973 | 0.934 | 0.993 | 0.829 | 0.068 | 0.996 | 0.919 +/- 0.008 |
| mlp | 0.966 | 0.916 | 0.992 | 0.781 | 0.080 | 0.995 | 0.894 +/- 0.016 |
| svm_rbf | 0.970 | 0.937 | 0.990 | 0.840 | 0.250 | 0.994 | 0.896 +/- 0.016 |

Reading: every learned model beats the watchdog rule on macro F1 (0.90-0.94 vs
0.69) and on the congestion confounder (the rule flags 65% of congested honest
rows). Macro F1 is within noise across forest, xgboost and SVM (CV std 0.01-0.02),
but congested-node FPR separates them: xgboost and the MLP sit near 0.07-0.08
while forest, tree and SVM are at 0.24-0.27. Scores are well below the 0.98
leak-suspicion line. Single test split of ~585 node groups, so differences of a
point or two are not conclusive. Fit time: xgboost 2.2 s, SVM 2.9 s, forest 0.9 s.

## 2026-12-08 -- condition sweep (phase 5)

Config: `sweep.yaml`, one_at_a_time around `sim_default.yaml`, 3 runs per point
(seed 42), same `train.yaml` split. Models: svm_rbf and random_forest, the top two
by macro F1 in `model_comparison.csv`. ~2,000 filtered rows per point. Wall time 35 s.
Output: `artifacts/reports/sweep_results.csv`, `artifacts/figures/condition_sweep.png`.

Macro F1 (svm / forest), congested-node FPR in brackets:

| Parameter | Low | Base | High |
|---|---|---|---|
| num_nodes 25 / 50 / 75 | 0.81 / 0.81 (0.44 / 0.81) | 0.79 / 0.78 (0.41 / 0.57) | 0.88 / 0.90 (0.38 / 0.38) |
| max_speed 5 / 10 / 20 | 0.81 / 0.79 (0.23 / 0.35) | 0.79 / 0.78 (0.41 / 0.57) | 0.84 / 0.84 (0.34 / 0.45) |
| blackhole_frac .05 / .10 / .20 | 0.90 / 0.91 (0.38 / 0.49) | 0.79 / 0.78 (0.41 / 0.57) | 0.82 / 0.83 (0.50 / 0.64) |
| link_error 0 / .05 / .10 | 0.81 / 0.79 (0.40 / 0.53) | -- | 0.87 / 0.89 (0.25 / 0.48) |

(link_error has no base point: default is 0.02. The middle value 0.05 scored
0.91 / 0.90, FPR 0.26 / 0.39.)

Blackhole recall is 0.96-1.00 at every point for both models.

Noise check: the base point alone, re-simulated with seeds 42 / 7 / 123 / 2024 / 99
(3 runs each), gives macro F1 svm 0.79-0.93 (mean 0.87, std 0.05), forest 0.78-0.95
(mean 0.89, std 0.07), and congested FPR 0.00-0.57. Seed 42 is the worst of the five.

Reading: no swept condition moves macro F1 by more than the seed-to-seed spread at
a single point, so at 3 runs per point there is no trend I can defend. The apparent
pattern, where every non-base value beats base, comes from all three base cells
sharing the same unlucky seed-42 draw, not from the conditions. What does hold:
blackhole detection is insensitive to density, mobility, attacker share and channel
loss (recall >= 0.96 everywhere), and svm and forest track each other within 0.02 F1
at every point. Congested-node FPR is 0.23-0.81 at 3 runs, against 0.25-0.27 with 12
runs, and swings 0 to 0.57 on seed alone, so it needs more data per point before it
says anything about conditions. To get a real trend, raise runs_per_point or average
over several seeds per point.

## 2026-12-08 -- condition sweep, 5 seeds per point (phase 5)

Supersedes the single-seed sweep above. Config: as above, plus `seeds: [42, 7, 123,
2024, 99]` in `sweep.yaml`. Every point is simulated and trained once per seed, and
every point uses the same seeds. Values below are the mean over seeds, with +/- one
std of macro F1. Wall time 2 min 20 s.

Metric change: macro F1 is now averaged over the classes present in the test split.
At 3 runs a 25% group split sometimes holds no node of a class, and scoring that
class turned a few false alarms into F1 0 (seed 123 at link_error 0.05: no
blackhole in test, macro F1 0.57). That happened in 2 of 60 splits: 25 nodes (no
grayhole) and link_error 0.05 (no blackhole).

Macro F1 svm / forest (+/- std), congested-node FPR svm / forest:

| Point | svm F1 | forest F1 | Congested FPR |
|---|---|---|---|
| num_nodes 25 | 0.90 +/- 0.06 | 0.91 +/- 0.06 | 0.50 / 0.64 |
| num_nodes 50 (base) | 0.87 +/- 0.05 | 0.89 +/- 0.07 | 0.25 / 0.30 |
| num_nodes 75 | 0.87 +/- 0.07 | 0.88 +/- 0.05 | 0.33 / 0.36 |
| max_speed 5 | 0.86 +/- 0.03 | 0.88 +/- 0.06 | 0.38 / 0.46 |
| max_speed 20 | 0.88 +/- 0.03 | 0.89 +/- 0.05 | 0.33 / 0.39 |
| blackhole_frac 0.05 | 0.90 +/- 0.02 | 0.93 +/- 0.02 | 0.31 / 0.37 |
| blackhole_frac 0.20 | 0.83 +/- 0.02 | 0.84 +/- 0.04 | 0.27 / 0.35 |
| link_error 0.00 | 0.89 +/- 0.04 | 0.89 +/- 0.06 | 0.31 / 0.46 |
| link_error 0.05 | 0.84 +/- 0.07 | 0.85 +/- 0.08 | 0.38 / 0.49 |
| link_error 0.10 | 0.88 +/- 0.03 | 0.90 +/- 0.03 | 0.33 / 0.42 |

Blackhole recall is 0.98-1.00 at every point for both models.

Reading: attacker share is the only condition with a clear trend. Macro F1 drops
steadily as blackhole_fraction rises: 0.90 -> 0.87 -> 0.83 for svm and
0.93 -> 0.89 -> 0.84 for the forest. The 0.05-to-0.20 drop (0.07 / 0.09) is several
standard errors wide (std/sqrt(5) is about 0.01-0.02 at the end points). Blackhole
recall stays at 0.98 or above, so the lost F1 comes from the other classes, not from
missing blackholes. Density, mobility and channel loss stay within about 0.05 of
each other, inside one std, so treat them as flat. The link_error 0.05 dip is the
noisiest point (std 0.07-0.08) and is not monotonic. The largest FPR shift is at
25 nodes (0.50 / 0.64 vs 0.25 / 0.30 at base), but at that size there are only ~2
congested nodes per run, so it rests on very few nodes. Across models, the forest
is level with or slightly ahead of svm on F1 at every point (0.00-0.03), but has
higher congested-node FPR at every point (+0.03 to +0.15). The F1 tie hides a real
difference in false alarms on congested nodes.

## Template

```
## <date> -- <what changed>
Config: ...
Dataset: ...
Result: ...
Reading: ...
```
