# Roadmap

MVP target: a defensible model comparison with figures and a demo. Hours are
budget, not estimates of difficulty.

| Phase | Deliverable | Budget | State |
|---|---|---|---|
| 0 | Skeleton, configs, simulator, features, registry, baseline, tests | - | done |
| 1 | Verify data: class balance, feature distributions, leakage check | 1 h | done |
| 2 | `models/train.py` + `evaluation/metrics.py` -> model_comparison.csv | 4 h | todo |
| 3 | `evaluation/plots.py` -> five figures | 2 h | todo |
| 4 | `app/dashboard.py` Streamlit demo | 2 h | todo |
| 5 | `experiments.py` condition sweep + sweep figure | 3 h | todo |
| 6 | README results section, report tables, limitations | 3 h | todo |
| 7 | Buffer: grayhole improvement, congestion-aware features | rest | todo |

## Out of scope for the MVP

Deep learning (LSTM/GNN) baselines, real-time deployment, cooperative
multi-watchdog voting, NS-3 cross-validation, wormhole or flooding attacks.
Each is listed as future work in the report rather than attempted.

## Phase 7 ideas, in priority order

1. Aggregate predictions per node over a sliding horizon of windows: a majority
   vote across five windows should cut the congestion false-positive rate.
2. Add a relative feature: the node's forwarding ratio minus the median ratio of
   its current neighbours, which cancels out local congestion.
3. Cost-sensitive thresholds tuned for a fixed false-positive budget, reported
   as a precision-recall curve instead of a single operating point.
