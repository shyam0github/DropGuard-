"""The feature layer must never hand ground truth to a model."""

from manetids.config import Config
from manetids.features import FEATURE_COLUMNS, build_features
from manetids.features.schema import LEAKAGE_PREFIX
from manetids.sim import run_scenario


def _features():
    cfg = Config.load("configs/sim_default.yaml")
    cfg.set("topology.num_nodes", 20)
    cfg.set("traffic.num_flows", 6)
    cfg.set("simulation.duration_s", 60)
    raw = run_scenario(cfg, run_id=0, seed=3)
    return build_features(raw)


def test_no_ground_truth_in_feature_list():
    assert not [c for c in FEATURE_COLUMNS if c.startswith(LEAKAGE_PREFIX)]


def test_all_features_exist():
    feats = _features()
    missing = [c for c in FEATURE_COLUMNS if c not in feats.columns]
    assert not missing, missing


def test_ratios_in_range():
    feats = _features()
    assert feats["obs_fwd_ratio"].between(0, 1).all()


def test_group_key_unique_per_node_run():
    feats = _features()
    pairs = feats.groupby("group_key")[["run_id", "node_id"]].nunique()
    assert (pairs == 1).all().all()
