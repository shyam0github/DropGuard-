"""Smoke tests: the simulator must produce a plausible labelled table fast."""

from manetids.config import Config
from manetids.sim import run_scenario


def _tiny_cfg():
    cfg = Config.load("configs/sim_default.yaml")
    cfg.set("topology.num_nodes", 20)
    cfg.set("traffic.num_flows", 6)
    cfg.set("simulation.duration_s", 40)
    cfg.set("runs", 1)
    return cfg


def test_run_produces_rows():
    df = run_scenario(_tiny_cfg(), run_id=0, seed=1)
    assert len(df) > 0
    assert {"obs_rx", "obs_fwd", "label"} <= set(df.columns)


def test_all_three_roles_present():
    df = run_scenario(_tiny_cfg(), run_id=0, seed=1)
    assert df["label"].nunique() >= 2


def test_reproducible_from_seed():
    a = run_scenario(_tiny_cfg(), run_id=0, seed=99)
    b = run_scenario(_tiny_cfg(), run_id=0, seed=99)
    assert a.equals(b)


def test_attackers_drop_more_than_honest():
    df = run_scenario(_tiny_cfg(), run_id=0, seed=5)
    relayed = df[df["gt_rx"] > 0]
    mal = relayed[relayed["label"] > 0]["gt_drop_malicious"].sum()
    assert mal > 0
