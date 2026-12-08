"""Random-waypoint mobility over a rectangular field."""

from __future__ import annotations

import numpy as np


class RandomWaypoint:
    def __init__(self, num_nodes, width, height, min_speed, max_speed, pause_time, rng):
        self.n = num_nodes
        self.w = float(width)
        self.h = float(height)
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.pause_time = float(pause_time)
        self.rng = rng

        self.pos = np.column_stack(
            [rng.uniform(0, self.w, self.n), rng.uniform(0, self.h, self.n)]
        )
        self.target = self._new_targets(np.ones(self.n, dtype=bool))
        self.speed = rng.uniform(self.min_speed, self.max_speed, self.n)
        self.pause_left = np.zeros(self.n)

    def _new_targets(self, mask):
        target = getattr(self, "target", np.zeros((self.n, 2)))
        target = target.copy()
        k = int(mask.sum())
        if k:
            target[mask] = np.column_stack(
                [self.rng.uniform(0, self.w, k), self.rng.uniform(0, self.h, k)]
            )
        return target

    def step(self, dt: float) -> None:
        """Advance all nodes by dt seconds."""
        paused = self.pause_left > 0
        self.pause_left[paused] = np.maximum(0.0, self.pause_left[paused] - dt)

        moving = ~paused
        delta = self.target - self.pos
        dist = np.linalg.norm(delta, axis=1)
        travel = self.speed * dt

        arrived = moving & (dist <= travel)
        advancing = moving & ~arrived

        if advancing.any():
            unit = delta[advancing] / np.maximum(dist[advancing, None], 1e-9)
            self.pos[advancing] += unit * travel[advancing, None]

        if arrived.any():
            self.pos[arrived] = self.target[arrived]
            self.target = self._new_targets(arrived)
            self.speed[arrived] = self.rng.uniform(self.min_speed, self.max_speed, int(arrived.sum()))
            self.pause_left[arrived] = self.pause_time
