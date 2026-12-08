"""Node roles. The label a model must predict is the role; `congested` is a
benign impairment that mimics an attack and must stay labelled NORMAL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NORMAL = 0
BLACKHOLE = 1
GRAYHOLE = 2

ROLE_NAMES = {NORMAL: "normal", BLACKHOLE: "blackhole", GRAYHOLE: "grayhole"}


@dataclass
class NodeRoles:
    role: np.ndarray          # int array, one of NORMAL / BLACKHOLE / GRAYHOLE
    congested: np.ndarray     # bool array, benign nodes with a small queue
    grayhole_drop_prob: float
    queue_capacity: int

    @property
    def malicious(self) -> np.ndarray:
        return self.role != NORMAL


def assign_roles(num_nodes: int, cfg, rng) -> NodeRoles:
    """Pick attacker and congested nodes. Attackers are never also congested,
    so queue overflow stays a purely benign explanation for drops."""
    role = np.full(num_nodes, NORMAL, dtype=int)
    n_black = int(round(cfg.get("attack.blackhole_fraction", 0.0) * num_nodes))
    n_gray = int(round(cfg.get("attack.grayhole_fraction", 0.0) * num_nodes))
    n_cong = int(round(cfg.get("benign_impairment.congested_fraction", 0.0) * num_nodes))

    order = rng.permutation(num_nodes)
    role[order[:n_black]] = BLACKHOLE
    role[order[n_black:n_black + n_gray]] = GRAYHOLE

    congested = np.zeros(num_nodes, dtype=bool)
    honest = order[n_black + n_gray:]
    congested[honest[:n_cong]] = True

    return NodeRoles(
        role=role,
        congested=congested,
        grayhole_drop_prob=float(cfg.get("attack.grayhole_drop_prob", 0.4)),
        queue_capacity=int(cfg.get("benign_impairment.queue_capacity_pkts", 30)),
    )


def drop_decision(node: int, roles: NodeRoles, queue_load: int, link_error_prob: float, rng):
    """Return (dropped, reason). Reasons are kept apart because the feature
    layer must not be able to read the cause, only the effect."""
    r = roles.role[node]
    if r == BLACKHOLE:
        return True, "malicious"
    if r == GRAYHOLE and rng.random() < roles.grayhole_drop_prob:
        return True, "malicious"
    capacity = roles.queue_capacity if roles.congested[node] else roles.queue_capacity * 10
    if queue_load > capacity:
        return True, "queue"
    if rng.random() < link_error_prob:
        return True, "link"
    return False, ""
