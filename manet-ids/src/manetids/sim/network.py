"""Connectivity: unit-disc neighbour graph plus shortest-path helpers."""

from __future__ import annotations

from collections import deque

import numpy as np


def adjacency(pos: np.ndarray, tx_range: float) -> list[list[int]]:
    """Neighbour lists under the unit-disc model."""
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt((diff**2).sum(-1))
    within = (dist <= tx_range) & (dist > 0)
    return [np.flatnonzero(row).tolist() for row in within]


def shortest_path(adj: list[list[int]], src: int, dst: int) -> list[int] | None:
    """BFS hop-count path, standing in for an AODV route discovery that
    returns the first RREP to arrive."""
    if src == dst:
        return [src]
    prev = {src: -1}
    queue = deque([src])
    while queue:
        node = queue.popleft()
        for nb in adj[node]:
            if nb in prev:
                continue
            prev[nb] = node
            if nb == dst:
                path = [dst]
                while path[-1] != src:
                    path.append(prev[path[-1]])
                return path[::-1]
            queue.append(nb)
    return None


def reachable_set(adj: list[list[int]], src: int) -> set[int]:
    """Nodes in src's connected component (the RREQ flood footprint)."""
    seen = {src}
    queue = deque([src])
    while queue:
        node = queue.popleft()
        for nb in adj[node]:
            if nb not in seen:
                seen.add(nb)
                queue.append(nb)
    return seen


def path_is_valid(adj: list[list[int]], path: list[int]) -> bool:
    """A cached route survives only while every hop is still a live link."""
    return all(b in adj[a] for a, b in zip(path, path[1:]))
