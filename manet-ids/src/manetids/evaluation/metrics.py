"""Metric helpers.

classification_report_frame(y_true, y_pred, labels) -> pd.DataFrame
    Tidy per-class precision/recall/f1/support.

congestion_false_positive_rate(df, y_pred) -> float
    Among rows where df.is_congested is True and the true label is 0, the
    fraction predicted malicious.

detection_latency(df, y_pred) -> pd.Series
    Per (run_id, node_id) malicious group, the number of windows between the
    node's first relayed packet and the first window it is flagged in.
    Reported as median windows-to-detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from ..features.schema import GROUP_COL, LABEL_COL


def classification_report_frame(y_true, y_pred, labels=None) -> pd.DataFrame:
    """Per-class precision/recall/f1/support as one row per class."""
    if labels is None:
        labels = sorted(set(np.asarray(y_true)) | set(np.asarray(y_pred)))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame(
        {"label": labels, "precision": p, "recall": r, "f1": f, "support": s}
    )


def congestion_false_positive_rate(df: pd.DataFrame, y_pred) -> float:
    """Share of congested honest rows flagged malicious; NaN if there are none."""
    pred = np.asarray(y_pred)
    mask = df["is_congested"].to_numpy(dtype=bool) & (df[LABEL_COL].to_numpy() == 0)
    if not mask.any():
        return float("nan")
    return float((pred[mask] > 0).mean())


def detection_latency(df: pd.DataFrame, y_pred) -> pd.Series:
    """Windows from a malicious node's first relayed packet to its first flag.

    Indexed by group key. Nodes never flagged get NaN so misses stay visible;
    take `.median()` for the headline windows-to-detection figure.
    """
    frame = df[[GROUP_COL, "window", LABEL_COL, "gt_rx"]].copy()
    frame["flagged"] = np.asarray(y_pred) > 0
    out: dict[str, float] = {}
    for key, g in frame[frame[LABEL_COL] > 0].groupby(GROUP_COL):
        relayed = g.loc[g["gt_rx"] > 0, "window"]
        if relayed.empty:
            continue
        flagged = g.loc[g["flagged"] & (g["window"] >= relayed.min()), "window"]
        out[key] = float(flagged.min() - relayed.min()) if not flagged.empty else np.nan
    return pd.Series(out, name="windows_to_detection", dtype=float)
