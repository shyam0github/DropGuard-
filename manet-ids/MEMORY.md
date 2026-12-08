# Project memory

Running state. Update at the end of every work session: keep it short, replace
stale lines rather than appending a log.

## Status

- Phases 0-2 complete: simulator, features, and the training pipeline
  (`models/train.py`, `evaluation/metrics.py`). `make train` writes
  `artifacts/reports/model_comparison.csv` with all six models; 11 tests pass.
- Phases 3-5 done: figures, dashboard, condition sweep (`sweep_results.csv`,
  `condition_sweep.png`). Next: Phase 6 write-up.
- Sweep averages each point over `seeds` in sweep.yaml (5 seeds, ~2.5 min). With a
  single seed at 3 runs, seed noise (F1 0.78-0.95) swamped every effect. Measured
  trend: macro F1 falls as blackhole_fraction rises (svm 0.90 -> 0.83); density,
  speed, link error are flat within noise. See EXPERIMENTS.md.

## Verified facts

- Default scenario, 12 runs: 18,000 raw node-window rows, 8,397 kept after the
  `obs_rx >= 3` evidence filter. Classes: normal 5,990 / blackhole 1,528 /
  grayhole 879 (765 normal rows are congested).
- Full simulate+featurize of the default config is fast, so regenerating data
  is always cheaper than reasoning about it. `make` is not installed on this
  Windows box; run the `python -m manetids.cli ...` lines from the Makefile.
- Held-out results (group split, seed 42): xgboost is the best trade-off (macro
  F1 0.934, congested-node FPR 0.068, CV F1 0.919); threshold baseline macro F1
  0.686, FPR 0.648. Random forest and SVM have the best raw F1 but FPR 0.25-0.27.
  Full table in `docs/EXPERIMENTS.md`.

## Decisions that are settled

- Python simulator instead of NS-3. See `docs/DECISIONS.md` D1.
- Features come from noisy neighbour observations (`obs_*`), never ground
  truth. See D4. This is the single most important design rule in the repo.
- CSV, not parquet, for intermediate data. One dependency fewer, inspectable.

## Gotchas

- `rrep_per_rreq` was a near-perfect label leak until honest nodes were given
  route-cache replies and attackers were made to forge selectively. If a model
  suddenly scores above 0.98, suspect a new leak of this kind first.
- Small datasets (sweep, 3 runs) can leave a class out of the 25% group test split.
  The sweep scores macro F1 over the classes present and logs a warning when one is missing.
- Grayhole is the minority class; always report per-class F1, never accuracy
  alone.
