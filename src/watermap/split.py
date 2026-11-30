"""Spatial train/test split by blocks.

Neighbouring pixels are nearly identical, so a random pixel split puts near-copies of test pixels in the
training set and inflates scores. Instead the map is cut into blocks, whole blocks are held out, and
training pixels within a buffer of any test block are dropped.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation


def block_ids(shape: tuple[int, int], n_blocks: int) -> np.ndarray:
    """Label each pixel with its block index (row-major), for an n_blocks x n_blocks layout."""
    h, w = shape
    rows = np.minimum(np.arange(h) * n_blocks // h, n_blocks - 1)
    cols = np.minimum(np.arange(w) * n_blocks // w, n_blocks - 1)
    return rows[:, None] * n_blocks + cols[None, :]


def stratified_test_blocks(ids: np.ndarray, labels: np.ndarray, n_test: int, seed: int) -> list[int]:
    """Pick n_test blocks, one from each water-fraction stratum (seeded choice within a stratum).

    Water in this scene runs along one diagonal, so an unstratified pick can easily hold out only
    dry land. Ranking blocks by reference water fraction and drawing one from each quantile keeps
    the test area representative. Uses the reference labels only, never model output.
    """
    n = int(ids.max()) + 1
    frac = np.array([labels[ids == b].mean() for b in range(n)])
    order = np.argsort(frac, kind="stable")
    strata = np.array_split(order, n_test)
    rng = np.random.default_rng(seed)
    return sorted(int(rng.choice(s)) for s in strata)


def make_split(shape: tuple[int, int], n_blocks: int, seed: int, labels: np.ndarray, n_test: int = 4, buffer_px: int = 10):
    """Return (train_mask, test_mask, test_block_ids). Pixels in the buffer are in neither set."""
    ids = block_ids(shape, n_blocks)
    test_blocks = stratified_test_blocks(ids, labels, n_test, seed)
    test = np.isin(ids, test_blocks)
    near_test = binary_dilation(test, iterations=buffer_px) if buffer_px > 0 else test
    train = ~near_test
    return train, test, test_blocks
