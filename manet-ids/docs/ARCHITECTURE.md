# Architecture

## Pipeline

```
configs/sim_*.yaml
      |
      v
  sim/runner.py  --------->  data/raw/<scenario>_traces.csv
  mobility + routing +        per (node, window) counters
  attackers + traffic         obs_* observed, gt_* ground truth
      |
      v
  features/extract.py ----->  data/processed/<scenario>_features.csv
  ratios, rolling stats,      19 features + label + group_key
  evidence filter
      |
      v
  models/train.py ---------->  artifacts/models/*.joblib
  group split, 6 models        artifacts/reports/model_comparison.csv
      |
      v
  evaluation/ -------------->  artifacts/figures/*.png
  metrics + plots
      |
      v
  app/dashboard.py             interactive demo
```

## Why a simulator rather than a public dataset

Published MANET attack datasets are small, inconsistently labelled, and fix the
network conditions. The deliverable requires comparing models *under varying
conditions*, which means conditions must be a parameter. A 300-line simulator
gives labelled data with a knob for density, mobility, attacker ratio and
channel loss, and makes every number reproducible from a seed.

## Threat model

| Role | Behaviour |
|---|---|
| Blackhole | Forges an RREP with a maximal sequence number to capture routes, then drops every data packet it receives. |
| Grayhole | Same route capture, but drops only a fraction of packets, and forges RREPs less often. Harder to detect, and the realistic case. |
| Congested honest node | Small forwarding queue. Drops packets under load with no malice. Labelled normal. |
| Channel loss | Uniform per-hop error probability affecting every node. |

The last two rows exist so that "this node drops packets" is not sufficient
evidence of an attack. A detector that cannot separate attack from congestion
is useless in a real MANET, and that separation is the project's actual claim.

## Observation model

The detector is a neighbourhood watchdog, not an oracle. It sees:

- a fraction (`observation.coverage`) of the events in its radio range,
- with a false-negative rate (a genuine forward missed),
- and a false-positive rate (a drop wrongly credited as a forward, modelling
  collisions and misattributed transmissions).

So `obs_fwd_ratio` is a noisy estimate whose reliability falls with traffic
volume. Rows where fewer than three packets were observed are dropped: a
detector should not judge a node it has barely heard from.

## Feature groups

| Group | Features | Rationale |
|---|---|---|
| Forwarding behaviour | obs_fwd_ratio, obs_drop_ratio, obs_rx, obs_fwd | Direct but noisy attack signal |
| Control plane | rreq_seen, rrep_sent, rrep_per_rreq | Forged RREPs raise the reply rate |
| Routing position | flows_relayed, relay_intensity, route_centrality, load_per_neighbour, hop_pos_mean, path_len_mean | Route capture makes attackers unusually central |
| Local conditions | neighbour_mean, speed_mean, link_changes | Lets a model explain drops by mobility instead of malice |
| Temporal | fwd_ratio_roll_mean, fwd_ratio_roll_std | Attacks persist, congestion fluctuates |

## Evaluation

Headline metrics, in order of importance to the deliverable:

1. per-class F1, especially grayhole
2. false-positive rate on congested honest nodes
3. macro F1 across models, with a group-aware 5-fold CV mean and std
4. stability of the above as network conditions vary (the sweep)
5. median detection latency in windows

Accuracy alone is not reported: the classes are imbalanced and it hides the
grayhole failure mode.
