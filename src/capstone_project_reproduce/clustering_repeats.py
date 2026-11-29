"""Shared repeat policy for clustering stability experiments."""

import numpy as np

SEEDS = range(42, 72)
FRACTION = 0.8


def patient_subsamples(ids):
    order = np.argsort(ids)
    size = int(FRACTION * len(ids))
    return {
        seed: order[np.sort(np.random.default_rng(seed).choice(len(ids), size, replace=False))]
        for seed in SEEDS
    }
