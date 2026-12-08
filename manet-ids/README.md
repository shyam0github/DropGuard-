# AI-Based Detection of Packet Dropping Attacks in MANETs

Supervised detection of blackhole and grayhole attacks in mobile ad hoc
networks, evaluated under varying network conditions, with a deliberate focus on
telling an attack apart from ordinary congestion.

## Problem

A node on a MANET route can quietly discard the traffic it was asked to forward.
Blackhole nodes forge a route reply to attract traffic and then drop all of it;
grayhole nodes drop only a fraction, which keeps them below the radar of simple
threshold detectors. The complication is that honest nodes also drop packets,
because queues overflow, links break under mobility and the channel is lossy.
Any detector worth reporting has to separate malice from circumstance.

## Approach

1. **Simulate.** A compact Python MANET simulator: random-waypoint mobility,
   unit-disc connectivity, on-demand AODV-style routing with fake-RREP route
   capture, CBR traffic, and three node types (honest, blackhole, grayhole) plus
   congested honest nodes and channel loss as benign confounders.
2. **Observe, not oracle.** Features are built from what a neighbourhood
   watchdog would actually overhear: partial coverage, missed forwards, and
   drops occasionally miscredited as forwards. Simulator ground truth is kept
   strictly out of the feature set.
3. **Classify.** Each (node, 10-second window) becomes a 19-feature row labelled
   normal / blackhole / grayhole. Six models are compared, from a classic
   threshold watchdog rule to random forest, gradient boosting, SVM and an MLP.
4. **Stress.** The whole pipeline is re-run while node density, mobility speed,
   attacker ratio and channel error are swept, to show which model degrades
   gracefully.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install
make simulate      # ~5 s
make featurize
make train
make evaluate
make app           # optional dashboard
```

`make test` runs the test suite, including a check that no ground-truth column
can reach a model.

## Repository layout

| Path | Contents |
|---|---|
| `src/manetids/sim/` | mobility, connectivity, routing, attacker behaviour, simulation loop |
| `src/manetids/features/` | feature schema and extraction |
| `src/manetids/models/` | model registry, threshold baseline, training pipeline |
| `src/manetids/evaluation/` | metrics and figures |
| `src/manetids/app/` | Streamlit dashboard |
| `configs/` | scenario, training and sweep configuration |
| `docs/` | architecture, decision log, roadmap, experiment log |

Everything in `data/` and `artifacts/` is generated. `make clean` removes it.

## Results

From `artifacts/reports/model_comparison.csv`. Metrics are reported per class,
since the grayhole class is both the minority and the hard case, together with
the false-positive rate measured on congested honest nodes. Held-out test
metrics, plus the cross-validated macro F1 (mean ± std) on the training folds.

| Model | Macro F1 | Blackhole F1 | Grayhole F1 | FPR on congested nodes | CV macro F1 |
|---|---|---|---|---|---|
| threshold watchdog | 0.686 | 0.893 | 0.310 | 0.648 | 0.654 ± 0.022 |
| decision tree | 0.902 | 0.991 | 0.748 | 0.239 | 0.887 ± 0.013 |
| random forest | 0.936 | 0.993 | 0.834 | 0.273 | 0.902 ± 0.020 |
| gradient boosting (XGBoost) | 0.934 | 0.993 | 0.829 | **0.068** | **0.919 ± 0.008** |
| SVM (RBF) | **0.937** | 0.990 | **0.840** | 0.250 | 0.896 ± 0.016 |
| MLP | 0.916 | 0.992 | 0.781 | 0.080 | 0.894 ± 0.016 |

### Findings

- **XGBoost is the model to use.** SVM (0.937), random forest (0.936) and
  XGBoost (0.934) are effectively tied on held-out macro F1; the gaps are
  smaller than the cross-validation spread. XGBoost separates itself on the
  other two axes: the highest and most stable CV macro F1 (0.919 ± 0.008) and
  the lowest false-positive rate on congested nodes (0.068).
- **Grayhole is where detection fails.** Blackhole F1 is 0.990–0.993 for every
  learned model, but grayhole F1 tops out at 0.840 (SVM) and drops to 0.748 for
  the decision tree. The threshold rule all but misses grayholes (F1 0.310)
  while still catching blackholes reasonably well (0.893): a node that forwards
  some of its traffic looks, to a drop-ratio threshold, like an honest node on
  a lossy or congested link.
- **Congestion is what the threshold rule gets wrong.** It flags 0.648 of
  congested honest-node windows as attacks. Every learned model does better,
  but they split into two groups: random forest (0.273), SVM (0.250) and the
  decision tree (0.239) still flag roughly a quarter, while XGBoost (0.068) and
  the MLP (0.080) bring it under a tenth. The cost for those two is lower macro
  recall (0.915 and 0.894, against 0.963 for random forest and 0.961 for SVM),
  so they trade some missed attacks for far fewer false alarms on busy nodes.

## Reproducibility

Every run is determined by the `seed` in its config. Simulation, role
assignment and observation noise all draw from one seeded generator, so a given
config and seed reproduce a dataset exactly. Splits are grouped by
`(run_id, node_id)` so no node appears in both train and test.

## Limitations

The simulator abstracts the MAC layer, models route capture as an outcome rather
than packet-level control-plane exchange, and uses a single-watchdog observation
model instead of cooperative voting among neighbours. Results should be read as
a comparison between detectors under controlled conditions, not as absolute
field performance.

## License

MIT. See `LICENSE`.
