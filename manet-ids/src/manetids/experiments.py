"""Condition sweep.

Contract
--------
run_sweep(cfg) -> pd.DataFrame
    For each parameter listed under cfg.vary (one_at_a_time mode: hold the rest
    at base), copy the base sim config, apply Config.set(dotted, value),
    simulate, featurize, train the two best models only, and append a row:
        parameter, value, model, f1_macro, recall_blackhole,
        false_positive_rate_on_congested, f1_macro_std, n_seeds
    Write to cfg.output.

Keep runs low (2-3) per point: this is a robustness trend, not a final number.
At 3 runs a single seed moves macro F1 by more than any swept condition does, so
each point is repeated for every seed in cfg.seeds (default: the base sim seed
only). Metrics are the mean over seeds, and f1_macro_std is their spread. The
same seeds are used at every point, so all points share the same random draws.

"Two best" are the top two by f1_macro in the main model_comparison.csv, so
the sweep follows whatever `train` last found; cfg.models overrides that.
Each point is simulated and featurized in memory and trained in a scratch
directory, so the sweep never overwrites data/ or artifacts/models.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from .config import Config
from .evaluation.metrics import congestion_false_positive_rate
from .features import build_features
from .models.train import _make, split_dataset
from .sim import run_scenario
from .utils import get_logger

log = get_logger(__name__)

COLUMNS = [
    "parameter", "value", "model", "f1_macro", "recall_blackhole",
    "false_positive_rate_on_congested", "f1_macro_std", "n_seeds",
]
METRICS = ["f1_macro", "recall_blackhole", "false_positive_rate_on_congested"]
FALLBACK_MODELS = ["xgboost", "random_forest"]


def _best_models(cfg, train_cfg) -> list[str]:
    if cfg.get("models"):
        return list(cfg.get("models"))
    report = Path(train_cfg.get("paths.report_dir", "artifacts/reports")) / "model_comparison.csv"
    if not report.exists():
        log.warning("no %s -- sweeping %s", report, FALLBACK_MODELS)
        return FALLBACK_MODELS
    results = pd.read_csv(report).sort_values("f1_macro", ascending=False)
    return results["model"].head(2).tolist()


def _features(sim_cfg, runs: int) -> pd.DataFrame:
    base_seed = int(sim_cfg.get("seed", 0))
    frames = [build_features(run_scenario(sim_cfg, r, base_seed + 1000 * r)) for r in range(runs)]
    return pd.concat(frames, ignore_index=True)


def _score_point(train_cfg, dataset: Path, models: list[str]) -> list[dict]:
    cfg = train_cfg.copy()
    cfg.set("dataset", str(dataset))
    df, X, y, _, train_idx, test_idx, _ = split_dataset(cfg)
    X_tr, X_te, y_tr, y_te = X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]
    # At 3 runs a 25% group split can hold no node of a class. Scoring that class
    # anyway gives it F1 0 from a few false alarms, so average over present classes.
    present = np.unique(y_te)
    if len(present) < len(np.unique(y)):
        log.warning("test split has no rows of class %s", sorted(set(np.unique(y)) - set(present)))
    rows = []
    for name in models:
        pred = _make(name, cfg).fit(X_tr, y_tr).predict(X_te)
        rows.append({
            "model": name,
            "f1_macro": f1_score(y_te, pred, labels=present, average="macro", zero_division=0),
            # Class 1 is blackhole; NaN if the test split happened to hold none.
            "recall_blackhole": (
                recall_score(y_te, pred, labels=[1], average="macro", zero_division=0)
                if (y_te == 1).any() else np.nan
            ),
            "false_positive_rate_on_congested": congestion_false_positive_rate(
                df.iloc[test_idx], pred
            ),
        })
    return rows


def run_sweep(cfg) -> pd.DataFrame:
    mode = cfg.get("mode", "one_at_a_time")
    if mode != "one_at_a_time":
        raise ValueError(f"sweep mode {mode!r} not supported (only one_at_a_time)")
    base = Config.load(cfg.get("base_config"))
    train_cfg = Config.load(cfg.get("train_config"))
    models = _best_models(cfg, train_cfg)
    runs = int(cfg.get("runs_per_point", 3))
    seeds = [int(s) for s in cfg.get("seeds", [base.get("seed", 0)])]
    log.info("sweeping %s, %d runs per point, seeds %s", models, runs, seeds)

    rows = []
    with tempfile.TemporaryDirectory(prefix="manetids_sweep_") as tmp:
        dataset = Path(tmp) / "features.csv"
        for param, values in cfg.get("vary", {}).items():
            for value in values:
                per_seed = []
                for seed in seeds:
                    sim_cfg = base.copy()
                    sim_cfg.set(param, value)
                    sim_cfg.set("seed", seed)
                    _features(sim_cfg, runs).to_csv(dataset, index=False)
                    per_seed += _score_point(train_cfg, dataset, models)
                scores = pd.DataFrame(per_seed).groupby("model", sort=False)
                for model, g in scores:
                    rows.append({
                        "parameter": param, "value": value, "model": model,
                        **g[METRICS].mean().to_dict(),
                        "f1_macro_std": g["f1_macro"].std(ddof=1) if len(g) > 1 else np.nan,
                        "n_seeds": len(g),
                    })
                    log.info("%s=%s %s: f1_macro=%.3f +/- %.3f", param, value, model,
                             rows[-1]["f1_macro"], rows[-1]["f1_macro_std"])

    out = pd.DataFrame(rows, columns=COLUMNS)
    path = Path(cfg.get("output", "artifacts/reports/sweep_results.csv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(out))
    return out
