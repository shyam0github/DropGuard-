"""The training pipeline must run end to end and never see ground truth."""

import pandas as pd
import pytest

from manetids.config import Config
from manetids.features import build_features
from manetids.features.schema import FEATURE_COLUMNS, LEAKAGE_PREFIX
from manetids.models import train as train_mod
from manetids.sim import run_scenario


@pytest.fixture(scope="module")
def two_run_features(tmp_path_factory):
    cfg = Config.load("configs/sim_default.yaml")
    cfg.set("topology.num_nodes", 30)
    cfg.set("traffic.num_flows", 8)
    cfg.set("simulation.duration_s", 120)
    cfg.set("runs", 2)
    frames = [build_features(run_scenario(cfg, run_id=i, seed=10 + i)) for i in range(2)]
    path = tmp_path_factory.mktemp("data") / "features.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return path


def _train_cfg(dataset, out):
    cfg = Config.load("configs/train.yaml")
    cfg.set("dataset", str(dataset))
    cfg.set("cv_folds", 2)
    cfg.set("paths.model_dir", str(out / "models"))
    cfg.set("paths.report_dir", str(out / "reports"))
    return cfg


def test_pipeline_runs_on_two_runs(two_run_features, tmp_path):
    results = train_mod.train_all(_train_cfg(two_run_features, tmp_path))
    assert (tmp_path / "reports" / "model_comparison.csv").exists()
    assert {"threshold_baseline", "decision_tree", "random_forest"} <= set(results["model"])
    assert results["f1_macro"].between(0, 1).all()
    assert (tmp_path / "models" / "random_forest.joblib").exists()


def test_no_ground_truth_reaches_X(two_run_features):
    df = pd.read_csv(two_run_features)
    assert any(c.startswith(LEAKAGE_PREFIX) for c in df.columns)  # truth is in the file
    X = train_mod._feature_matrix(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert not [c for c in X.columns if c.startswith(LEAKAGE_PREFIX)]


def test_leak_guard_trips(two_run_features, monkeypatch):
    df = pd.read_csv(two_run_features)
    monkeypatch.setattr(train_mod, "FEATURE_COLUMNS", FEATURE_COLUMNS + ["gt_rx"])
    with pytest.raises(AssertionError):
        train_mod._feature_matrix(df)
