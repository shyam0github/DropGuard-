"""Condition sweep.  [TO IMPLEMENT -- PHASE 5, optional for MVP]

Contract
--------
run_sweep(cfg) -> pd.DataFrame
    For each parameter listed under cfg.vary (one_at_a_time mode: hold the rest
    at base), copy the base sim config, apply Config.set(dotted, value),
    simulate, featurize, train the two best models only, and append a row:
        parameter, value, model, f1_macro, recall_blackhole,
        false_positive_rate_on_congested
    Write to cfg.output.

Keep runs low (2-3) per point: this is a robustness trend, not a final number.
"""

from __future__ import annotations

import pandas as pd


def run_sweep(cfg) -> pd.DataFrame:
    raise NotImplementedError("Phase 5")
