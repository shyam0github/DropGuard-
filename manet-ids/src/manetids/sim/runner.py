"""Discrete-time MANET simulation loop.

One run produces per-(node, window) counters. Two kinds of counter exist and
must not be confused:

  gt_*   ground truth, used only for labelling and analysis
  obs_*  what a neighbourhood watchdog actually overhears -- partial and noisy

Only obs_* counters and locally observable context (neighbour count, control
traffic, route participation) may become model features. Feeding gt_* to a
model makes the task trivial and the results meaningless.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import get_logger, seeded_rng
from .attackers import ROLE_NAMES, assign_roles, drop_decision
from .mobility import RandomWaypoint
from .network import adjacency, path_is_valid
from .routing import discover_route

log = get_logger(__name__)


def _new_counters():
    return defaultdict(float)


def run_scenario(cfg, run_id: int, seed: int) -> pd.DataFrame:
    """Simulate one scenario run and return its node-window counter table."""
    rng = seeded_rng(seed)

    n = int(cfg.get("topology.num_nodes"))
    tx_range = float(cfg.get("topology.tx_range_m"))
    duration = float(cfg.get("simulation.duration_s"))
    dt = float(cfg.get("simulation.step_s"))
    window = float(cfg.get("simulation.window_s"))
    link_err = float(cfg.get("benign_impairment.link_error_prob", 0.0))
    rate = float(cfg.get("traffic.packet_rate_pps"))
    num_flows = int(cfg.get("traffic.num_flows"))

    mob = RandomWaypoint(
        n,
        cfg.get("topology.area_width_m"),
        cfg.get("topology.area_height_m"),
        cfg.get("mobility.min_speed_mps"),
        cfg.get("mobility.max_speed_mps"),
        cfg.get("mobility.pause_time_s"),
        rng,
    )
    roles = assign_roles(n, cfg, rng)

    flows = []
    for fid in range(num_flows):
        src, dst = rng.choice(n, size=2, replace=False)
        flows.append({"id": fid, "src": int(src), "dst": int(dst), "path": None})

    cell = defaultdict(_new_counters)      # (node, window) -> counters
    flows_seen = defaultdict(set)          # (node, window) -> flow ids relayed
    prev_neighbours = [set() for _ in range(n)]
    stats = defaultdict(int)

    steps = int(duration / dt)
    for step in range(steps):
        t = step * dt
        w = int(t // window)
        if step:
            mob.step(dt)
        adj = adjacency(mob.pos, tx_range)

        for node in range(n):
            nb = set(adj[node])
            c = cell[(node, w)]
            c["neighbour_sum"] += len(nb)
            c["speed_sum"] += float(mob.speed[node])
            c["link_changes"] += len(nb ^ prev_neighbours[node])
            c["steps"] += 1
            prev_neighbours[node] = nb

        queue_load = defaultdict(int)

        for flow in flows:
            path = flow["path"]
            if path is None or not path_is_valid(adj, path):
                path, rreq_nodes, rrep_nodes = discover_route(
                    adj, flow["src"], flow["dst"], roles, cfg, rng, stats
                )
                flow["path"] = path
                stats["discoveries"] += 1
                for node in rreq_nodes:
                    cell[(node, w)]["rreq_seen"] += 1
                for node in rrep_nodes:
                    cell[(node, w)]["rrep_sent"] += 1
            if path is None or len(path) < 2:
                continue

            n_pkts = int(rng.poisson(rate * dt))
            relays = path[1:-1]
            cell[(flow["src"], w)]["pkts_originated"] += n_pkts

            for _ in range(n_pkts):
                for hop_index, node in enumerate(relays):
                    queue_load[node] += 1
                    c = cell[(node, w)]
                    c["gt_rx"] += 1
                    flows_seen[(node, w)].add(flow["id"])
                    c["hop_pos_sum"] += hop_index
                    c["path_len_sum"] += len(path) - 1

                    dropped, reason = drop_decision(
                        node, roles, queue_load[node], link_err, rng
                    )
                    if dropped:
                        c[f"gt_drop_{reason}"] += 1
                        break
                    c["gt_fwd"] += 1
                else:
                    cell[(flow["dst"], w)]["pkts_delivered"] += 1

    coverage = float(cfg.get("observation.coverage", 1.0))
    fn_prob = float(cfg.get("observation.false_negative_prob", 0.0))
    fp_prob = float(cfg.get("observation.false_positive_prob", 0.0))

    rows = []
    for (node, w), c in cell.items():
        gt_rx = int(c["gt_rx"])
        gt_fwd = int(c["gt_fwd"])
        obs_rx = int(rng.binomial(gt_rx, coverage)) if gt_rx else 0
        obs_fwd = int(rng.binomial(gt_fwd, coverage * (1.0 - fn_prob))) if gt_fwd else 0
        gt_drops = max(gt_rx - gt_fwd, 0)
        if gt_drops:
            # collision or misattributed transmission credited to this node
            obs_fwd += int(rng.binomial(gt_drops, coverage * fp_prob))
        obs_fwd = min(obs_fwd, obs_rx)
        steps_in_window = max(c["steps"], 1.0)

        rows.append(
            {
                "run_id": run_id,
                "scenario": cfg.get("name", "unnamed"),
                "node_id": node,
                "window": w,
                "obs_rx": obs_rx,
                "obs_fwd": obs_fwd,
                "rreq_seen": int(rng.binomial(int(c["rreq_seen"]), coverage))
                if c["rreq_seen"] else 0,
                "rrep_sent": int(rng.binomial(int(c["rrep_sent"]), coverage))
                if c["rrep_sent"] else 0,
                "pkts_originated": int(c["pkts_originated"]),
                "pkts_delivered": int(c["pkts_delivered"]),
                "flows_relayed": len(flows_seen[(node, w)]),
                "neighbour_mean": c["neighbour_sum"] / steps_in_window,
                "speed_mean": c["speed_sum"] / steps_in_window,
                "link_changes": c["link_changes"] / steps_in_window,
                "hop_pos_mean": c["hop_pos_sum"] / max(gt_rx, 1),
                "path_len_mean": c["path_len_sum"] / max(gt_rx, 1),
                "gt_rreq_seen": int(c["rreq_seen"]),
                "gt_rrep_sent": int(c["rrep_sent"]),
                "gt_rx": gt_rx,
                "gt_fwd": gt_fwd,
                "gt_drop_malicious": int(c["gt_drop_malicious"]),
                "gt_drop_queue": int(c["gt_drop_queue"]),
                "gt_drop_link": int(c["gt_drop_link"]),
                "is_congested": bool(roles.congested[node]),
                "label": int(roles.role[node]),
                "label_name": ROLE_NAMES[int(roles.role[node])],
                "cfg_num_nodes": n,
                "cfg_max_speed": float(cfg.get("mobility.max_speed_mps")),
                "cfg_link_error": link_err,
                "cfg_blackhole_frac": float(cfg.get("attack.blackhole_fraction", 0.0)),
            }
        )

    df = pd.DataFrame(rows).sort_values(["node_id", "window"]).reset_index(drop=True)
    log.info(
        "run %d: %d rows, %d discoveries, %d captured routes",
        run_id, len(df), stats["discoveries"], stats["captured_routes"],
    )
    return df


def simulate_all(cfg) -> Path:
    """Run every repetition of a scenario and write one combined CSV."""
    runs = int(cfg.get("runs", 1))
    base_seed = int(cfg.get("seed", 0))
    frames = [run_scenario(cfg, r, base_seed + 1000 * r) for r in range(runs)]
    out = pd.concat(frames, ignore_index=True)

    raw_dir = Path(cfg.get("paths.raw_dir", "data/raw"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{cfg.get('name', 'scenario')}_traces.csv"
    out.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(out))
    return path
