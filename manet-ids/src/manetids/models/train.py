"""Training pipeline.

Fits every model in the config on a group-aware split, cross-validates on the
training groups, scores on the held-out groups, and writes one comparison
table. Splits are on GROUP_COL (or run_id) so rolling features of one node
never straddle train and test.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from ..evaluation.metrics import congestion_false_positive_rate
from ..features.schema import (
    BINARY_LABEL_COL,
    FEATURE_COLUMNS,
    GROUP_COL,
    LABEL_COL,
    LEAKAGE_PREFIX,
)
from ..utils import get_logger
from .registry import build_model

log = get_logger("train")

COLUMNS = [
    "model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
    "f1_blackhole", "f1_grayhole", "false_positive_rate_on_congested",
    "roc_auc_ovr", "fit_seconds", "cv_f1_macro_mean", "cv_f1_macro_std",
]


def _feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURE_COLUMNS]
    leaked = [c for c in X.columns if c.startswith(LEAKAGE_PREFIX)]
    assert not leaked, f"ground-truth columns reached X: {leaked}"
    return X


def _make(name: str, cfg):
    """Fresh estimator; the baseline needs its feature index set on every instance."""
    model = build_model(
        name, seed=cfg.get("split.seed", 42), class_weight=cfg.get("class_weight", "balanced")
    )
    if name == "threshold_baseline":
        model.set_ratio_index(FEATURE_COLUMNS.index("obs_fwd_ratio"))
    return model


def _roc_auc(y_true, proba, classes) -> float:
    try:
        if len(classes) == 2:
            return float(roc_auc_score(y_true, proba[:, 1]))
        if not np.isin(classes, np.unique(y_true)).all():
            return float("nan")
        return float(roc_auc_score(y_true, proba, multi_class="ovr", labels=classes))
    except ValueError:
        return float("nan")


def _cv_f1(name: str, cfg, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray):
    skf = StratifiedGroupKFold(
        n_splits=cfg.get("cv_folds", 5), shuffle=True, random_state=cfg.get("split.seed", 42)
    )
    scores = []
    for tr, va in skf.split(X, y, groups):
        model = _make(name, cfg).fit(X.iloc[tr], y[tr])
        scores.append(f1_score(y[va], model.predict(X.iloc[va]), average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def split_dataset(cfg):
    """Load the dataset and the group-aware split; evaluation reuses it to see the same test rows."""
    task = cfg.get("task", "multiclass")
    label_col = {"multiclass": LABEL_COL, "binary": BINARY_LABEL_COL}[task]
    df = pd.read_csv(cfg.get("dataset"))
    X, y = _feature_matrix(df), df[label_col].to_numpy()

    group_col = {"group_by_node": GROUP_COL, "group_by_run": "run_id"}[
        cfg.get("split.strategy", "group_by_node")
    ]
    groups = df[group_col].to_numpy()
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=cfg.get("split.test_size", 0.25),
        random_state=cfg.get("split.seed", 42),
    )
    train_idx, test_idx = next(splitter.split(X, y, groups))
    assert not set(groups[train_idx]) & set(groups[test_idx]), "group straddles the split"
    return df, X, y, groups, train_idx, test_idx, group_col


def train_all(cfg) -> pd.DataFrame:
    task = cfg.get("task", "multiclass")
    df, X, y, groups, train_idx, test_idx, group_col = split_dataset(cfg)
    X_tr, X_te, y_tr, y_te = X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]
    df_te = df.iloc[test_idx]
    log.info("train %d rows / test %d rows (%s, task=%s)", len(X_tr), len(X_te), group_col, task)

    model_dir = Path(cfg.get("paths.model_dir", "artifacts/models"))
    report_dir = Path(cfg.get("paths.report_dir", "artifacts/reports"))
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    multiclass = task == "multiclass"
    rows = []
    for entry in cfg.get("models", []):
        name = entry["name"]
        try:
            model = _make(name, cfg)
            start = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_seconds = time.perf_counter() - start
            cv_mean, cv_std = _cv_f1(name, cfg, X_tr, y_tr, groups[train_idx])
        except ImportError as exc:
            log.warning("skipping %s: %s", name, exc)
            continue

        pred = model.predict(X_te)
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
        per_class = f1_score(y_te, pred, labels=[0, 1, 2], average=None, zero_division=0)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_te, pred),
            "precision_macro": p,
            "recall_macro": r,
            "f1_macro": f,
            "f1_blackhole": per_class[1] if multiclass else np.nan,
            "f1_grayhole": per_class[2] if multiclass else np.nan,
            "false_positive_rate_on_congested": congestion_false_positive_rate(df_te, pred),
            "roc_auc_ovr": _roc_auc(y_te, model.predict_proba(X_te), model.classes_),
            "fit_seconds": fit_seconds,
            "cv_f1_macro_mean": cv_mean,
            "cv_f1_macro_std": cv_std,
        })
        joblib.dump(model, model_dir / f"{name}.joblib")
        log.info("%s: f1_macro=%.3f cv=%.3f+/-%.3f", name, f, cv_mean, cv_std)

    results = pd.DataFrame(rows, columns=COLUMNS)
    results.to_csv(report_dir / "model_comparison.csv", index=False)
    return results
