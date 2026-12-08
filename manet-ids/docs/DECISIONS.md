# Decision log

One entry per choice that would be expensive to reverse. Append, never rewrite.

## D1 - Python simulator instead of NS-3

NS-3 installation, AODV scripting and trace parsing is days of work and most of
it is not the research contribution. A compact Python simulator produces the
same kind of labelled node-window data, runs a full scenario in seconds, and
makes network conditions a config parameter. Cost: reviewers may question
fidelity, so the threat model and observation model are documented explicitly
and the limitation is stated in the report.

## D2 - Node-window rows as the unit of classification

Per-packet rows are too many and carry no per-node behaviour; per-node rows
collapse the time dimension and give far too few samples. A 10-second window
per node balances sample count against signal, and makes detection latency
measurable in windows.

## D3 - Congestion and channel loss modelled as benign confounders

Without them the task degenerates: any node with a low forwarding ratio is an
attacker, and every model scores near 1.0. Congested honest nodes are kept
labelled normal and become the hard negatives. The false-positive rate on these
nodes is the project's headline metric.

## D4 - Features come from noisy observation, never ground truth

The simulator knows exactly how many packets each node dropped and why. A real
detector does not. Feeding `gt_*` columns to a model produces a perfect score
that means nothing. Only `obs_*` counters, degraded by coverage and both error
rates, plus locally observable context, are allowed as features. Enforced by
`FEATURE_COLUMNS` and a test.

## D5 - Group-aware splitting on (run_id, node_id)

Rolling features correlate consecutive windows of the same node. A random split
puts window 4 in train and window 5 in test and the score becomes meaningless.
All splits and CV folds are grouped.

## D6 - CSV over parquet

Intermediate tables are a few megabytes. CSV removes the pyarrow dependency and
stays inspectable with any editor, which matters more than read speed here.

## D7 - Attackers forge RREPs selectively

An attacker that answers every RREQ while honest nodes answer none makes
`rrep_per_rreq` a perfect separator. Honest nodes now reply from their route
cache and attackers forge probabilistically, so the control-plane signal is
informative but not decisive.
