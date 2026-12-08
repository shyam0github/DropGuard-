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

## Template

```
## <date> -- <what changed>
Config: ...
Dataset: ...
Result: ...
Reading: ...
```
