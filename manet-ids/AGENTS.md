# Agent working notes

Read this file and `MEMORY.md` before making changes. Do not re-read the whole
tree; the map below is authoritative.

## What this project is

Detect packet-dropping attacks (blackhole, grayhole) in Mobile Ad Hoc Networks
using supervised machine learning, and compare models across network
conditions. Scope is an MVP: a working pipeline with defensible numbers, not a
production IDS.

## Stack

Python 3.10+, numpy / pandas / scikit-learn / xgboost / matplotlib, Streamlit
for the demo, pytest for tests, YAML for all configuration. No simulator
binaries, no deep-learning frameworks, no notebooks in the repo.

## Commands

```
make install     # deps + editable install
make simulate    # writes data/raw/<scenario>_traces.csv
make featurize   # writes data/processed/<scenario>_features.csv
make train       # fits every model, writes artifacts/reports/model_comparison.csv
make evaluate    # writes figures to artifacts/figures/
make test        # pytest
make app         # streamlit dashboard
```

A full simulate+featurize of the default scenario takes a few seconds. Always
run it rather than guessing at data shapes.

## File map

```
src/manetids/
  config.py          Config.load / .get("a.b.c") / .set  -- dotted access
  cli.py             argparse entry point, one function per subcommand
  sim/
    mobility.py      random-waypoint positions and speeds
    network.py       unit-disc adjacency, BFS shortest path, route validity
    attackers.py     role assignment, drop_decision (malicious/queue/link)
    routing.py       AODV-lite discovery + fake-RREP route capture
    runner.py        time-step loop -> per-(node, window) counter rows
  features/
    schema.py        FEATURE_COLUMNS -- the only columns a model may see
    extract.py       counters -> ratios, rolling stats, group key
  models/
    registry.py      build_model(name) -> unfitted sklearn estimator
    baseline.py      ThresholdDetector, the non-learned reference
    train.py         training + comparison pipeline
  evaluation/
    metrics.py       report frame, congestion FPR, detection latency
    plots.py         one function per figure, each saves a PNG
  app/dashboard.py   Streamlit demo
  experiments.py     condition sweep
configs/             sim_default, sim_sparse, train, sweep
tests/               smoke + leakage tests
```

## Invariants -- do not break these

1. **No ground truth in features.** Any column named `gt_*` is simulator truth
   for analysis only. `FEATURE_COLUMNS` in `features/schema.py` is the single
   allowed feature list. A model that sees `gt_drop_malicious` scores ~1.0 and
   the result is worthless.
2. **Group-aware splitting.** Split on `group_key` (`run_id:node_id`) with
   `GroupShuffleSplit` / `StratifiedGroupKFold`. Rolling features mean adjacent
   windows of one node are correlated; a random split leaks and inflates scores.
3. **Congested honest nodes stay labelled normal.** They are the hard negatives
   and the point of the project. Never relabel them.
4. **Seeded randomness only.** Every stochastic call takes an rng from
   `utils.seeded_rng`. Never call `np.random.*` directly.
5. **Configs hold numbers, code holds logic.** No magic constants in modules;
   add a config key instead.

## Code style

Type hints on public functions. Short docstrings that say *why*, not *what*.
Guard heavy imports (xgboost, streamlit, matplotlib) inside the function that
uses them. Line length 100. No comments that restate the code.

## Working rules

- Stubs carry their spec in the module docstring. Implement to that contract
  and delete the `NotImplementedError`.
- After finishing a phase: run `make test`, then update `MEMORY.md` (status +
  any decision worth keeping) and `docs/EXPERIMENTS.md` (numbers you measured).
- Record real measured numbers only. Never write a metric you did not run.
- Commit per phase with a plain imperative message, e.g.
  `add training pipeline with group-aware split`. No trailing metadata lines.
