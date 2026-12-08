"""Figures for the report.  [TO IMPLEMENT -- PHASE 3]

Every function saves a 300-dpi PNG into cfg paths.figure_dir and returns its
path. Matplotlib only, one chart per figure, no seaborn styling calls that
depend on a global theme.

    plot_model_comparison(results_df, out_dir)      grouped bars, f1 per model
    plot_confusion(y_true, y_pred, labels, out_dir) normalised confusion matrix
    plot_feature_importance(model, names, out_dir)  top 12 features, horizontal
    plot_condition_sweep(sweep_df, out_dir)         f1 vs each swept parameter
    plot_congestion_tradeoff(results_df, out_dir)   recall vs congested-FPR
"""

from __future__ import annotations

from pathlib import Path


def plot_model_comparison(results_df, out_dir: str | Path) -> Path:
    raise NotImplementedError("Phase 3")


def plot_confusion(y_true, y_pred, labels, out_dir: str | Path) -> Path:
    raise NotImplementedError("Phase 3")


def plot_feature_importance(model, feature_names, out_dir: str | Path) -> Path:
    raise NotImplementedError("Phase 3")


def plot_condition_sweep(sweep_df, out_dir: str | Path) -> Path:
    raise NotImplementedError("Phase 3")


def plot_congestion_tradeoff(results_df, out_dir: str | Path) -> Path:
    raise NotImplementedError("Phase 3")
