"""Turn raw node-window counters into a model-ready feature table.

Rules enforced here:
  1. No gt_* column becomes a feature.
  2. Rows with too little observed traffic are dropped -- a detector should not
     judge a node it has barely overheard.
  3. Rolling features are computed inside (run_id, node_id) only, in window
     order, so no information crosses between nodes or runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import get_logger
from .schema import (
    BINARY_LABEL_COL,
    CONTEXT_COLUMNS,
    FEATURE_COLUMNS,
    GROUP_COL,
    LABEL_COL,
    LABEL_NAME_COL,
    LEAKAGE_PREFIX,
)

log = get_logger(__name__)

ROLL_WINDOW = 3


def build_features(raw: pd.DataFrame, min_observed_packets: int = 3) -> pd.DataFrame:
    df = raw.copy()

    safe_rx = df["obs_rx"].clip(lower=1)
    df["obs_fwd_ratio"] = df["obs_fwd"] / safe_rx
    df["obs_drop_ratio"] = 1.0 - df["obs_fwd_ratio"]
    df["rrep_per_rreq"] = df["rrep_sent"] / df["rreq_seen"].clip(lower=1)
    df["relay_intensity"] = df["obs_rx"] / df["flows_relayed"].clip(lower=1)
    df["route_centrality"] = df["flows_relayed"] / df["neighbour_mean"].clip(lower=1.0)
    df["load_per_neighbour"] = df["obs_rx"] / df["neighbour_mean"].clip(lower=1.0)

    df = df.sort_values(["run_id", "node_id", "window"])
    grp = df.groupby(["run_id", "node_id"], sort=False)
    df["fwd_ratio_roll_mean"] = grp["obs_fwd_ratio"].transform(
        lambda s: s.rolling(ROLL_WINDOW, min_periods=1).mean()
    )
    df["fwd_ratio_roll_std"] = grp["obs_fwd_ratio"].transform(
        lambda s: s.rolling(ROLL_WINDOW, min_periods=1).std()
    ).fillna(0.0)
    df["rx_roll_mean"] = grp["obs_rx"].transform(
        lambda s: s.rolling(ROLL_WINDOW, min_periods=1).mean()
    )

    before = len(df)
    df = df[df["obs_rx"] >= min_observed_packets].copy()
    log.info("kept %d/%d rows with >= %d observed packets", len(df), before, min_observed_packets)

    df[BINARY_LABEL_COL] = (df[LABEL_COL] > 0).astype(int)
    df[GROUP_COL] = df["run_id"].astype(str) + ":" + df["node_id"].astype(str)

    keep = [c for c in CONTEXT_COLUMNS if c in df.columns]
    keep += FEATURE_COLUMNS + [LABEL_COL, LABEL_NAME_COL, BINARY_LABEL_COL, GROUP_COL]
    keep += [c for c in df.columns if c.startswith(LEAKAGE_PREFIX)]

    out = df[keep].replace([np.inf, -np.inf], 0.0).fillna(0.0).reset_index(drop=True)
    assert not any(c.startswith(LEAKAGE_PREFIX) for c in FEATURE_COLUMNS), "leakage in schema"
    return out


def featurize_scenario(cfg) -> Path:
    raw_dir = Path(cfg.get("paths.raw_dir", "data/raw"))
    proc_dir = Path(cfg.get("paths.processed_dir", "data/processed"))
    proc_dir.mkdir(parents=True, exist_ok=True)

    name = cfg.get("name", "scenario")
    raw = pd.read_csv(raw_dir / f"{name}_traces.csv")
    feats = build_features(raw)
    path = proc_dir / f"{name}_features.csv"
    feats.to_csv(path, index=False)
    log.info("wrote %s (%d rows, %d features)", path, len(feats), len(FEATURE_COLUMNS))
    return path
