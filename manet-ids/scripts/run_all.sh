#!/usr/bin/env bash
# Regenerate everything from scratch for the default scenario.
set -euo pipefail
python -m manetids.cli simulate  --config configs/sim_default.yaml
python -m manetids.cli featurize --config configs/sim_default.yaml
python -m manetids.cli train     --config configs/train.yaml
python -m manetids.cli evaluate  --config configs/train.yaml
echo "done: see artifacts/reports and artifacts/figures"
