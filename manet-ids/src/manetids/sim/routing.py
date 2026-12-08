"""AODV-lite on-demand routing, with a fake-RREP route capture attack.

A blackhole/grayhole node answers an RREQ immediately with a forged, maximal
destination sequence number, so the source adopts a route through it. We model
that outcome rather than the control-plane detail: if an attacker sits in the
source's flood footprint, with probability `route_capture_prob` the chosen route
is bent through that attacker.
"""

from __future__ import annotations

import numpy as np

from .network import reachable_set, shortest_path


def discover_route(adj, src, dst, roles, cfg, rng, stats):
    """Return (path | None, rreq_nodes, rrep_nodes).

    rreq_nodes  -- nodes that saw the RREQ flood (control-plane feature source)
    rrep_nodes  -- nodes that answered with an RREP (attackers answer every time)
    """
    footprint = reachable_set(adj, src)
    rreq_nodes = footprint - {src}

    rrep_nodes = set()
    if dst in footprint:
        rrep_nodes.add(dst)

    from .attackers import GRAYHOLE

    fake_rrep_prob = float(cfg.get("attack.fake_rrep_prob", 1.0))
    gray_rrep_prob = float(cfg.get("attack.grayhole_fake_rrep_prob", fake_rrep_prob))
    cache_reply_prob = float(cfg.get("routing.honest_cache_reply_prob", 0.0))

    attackers_in_range = [n for n in footprint if roles.malicious[n] and n not in (src, dst)]
    for n in attackers_in_range:
        prob = gray_rrep_prob if roles.role[n] == GRAYHOLE else fake_rrep_prob
        if rng.random() < prob:
            rrep_nodes.add(n)  # forged reply, no route needed

    # Honest intermediate nodes legitimately answer from their route cache, so
    # "sent an RREP" is not by itself evidence of an attack.
    for n in footprint:
        if n in (src, dst) or roles.malicious[n]:
            continue
        if rng.random() < cache_reply_prob:
            rrep_nodes.add(n)

    honest_path = shortest_path(adj, src, dst)

    capture_prob = float(cfg.get("attack.route_capture_prob", 0.0))
    if attackers_in_range and rng.random() < capture_prob:
        attacker = int(rng.choice(attackers_in_range))
        head = shortest_path(adj, src, attacker)
        tail = shortest_path(adj, attacker, dst)
        if head is not None:
            path = head if tail is None else head + tail[1:]
            if len(set(path)) == len(path):
                stats["captured_routes"] += 1
                return path, rreq_nodes, rrep_nodes

    return honest_path, rreq_nodes, rrep_nodes
