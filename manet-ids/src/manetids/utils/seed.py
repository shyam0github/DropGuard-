import numpy as np


def seeded_rng(seed: int) -> np.random.Generator:
    """Single source of randomness. Every stochastic call must take an rng
    derived from here so that a run is reproducible from its seed alone."""
    return np.random.default_rng(seed)
