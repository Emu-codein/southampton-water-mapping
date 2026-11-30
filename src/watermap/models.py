"""Random forest pixel classifier."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .indices import mndwi, ndwi

FEATURES = ["blue", "green", "red", "nir", "swir1", "ndwi", "mndwi"]

# Fixed before training and not tuned on the test area.
RF_PARAMS = {"n_estimators": 200, "min_samples_leaf": 5, "n_jobs": -1}
N_TRAIN_SAMPLES = 200_000


def build_features(stack: np.ndarray) -> np.ndarray:
    """(5, H, W) reflectance stack -> (H, W, 7) feature cube in FEATURES order."""
    blue, green, red, nir, swir = stack
    return np.stack([blue, green, red, nir, swir, ndwi(green, nir), mndwi(green, swir)], axis=-1)


def sample_pixels(mask: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Flat indices of up to n pixels drawn uniformly (without replacement) from mask."""
    idx = np.flatnonzero(mask)
    if len(idx) <= n:
        return idx
    return np.random.default_rng(seed).choice(idx, size=n, replace=False)


def train_rf(feats: np.ndarray, labels: np.ndarray, train_mask: np.ndarray, seed: int) -> RandomForestClassifier:
    X = feats.reshape(-1, feats.shape[-1])
    y = labels.ravel().astype(np.uint8)
    ok = train_mask.ravel() & np.isfinite(X).all(axis=1)
    idx = sample_pixels(ok.reshape(train_mask.shape), N_TRAIN_SAMPLES, seed)
    model = RandomForestClassifier(random_state=seed, **RF_PARAMS)
    model.fit(X[idx], y[idx])
    return model


def predict(model: RandomForestClassifier, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (water_mask, water_probability) on the full grid. Non-finite pixels are land, prob NaN."""
    h, w, f = feats.shape
    X = feats.reshape(-1, f)
    ok = np.isfinite(X).all(axis=1)
    prob = np.full(h * w, np.nan, dtype=np.float32)
    prob[ok] = model.predict_proba(X[ok])[:, 1]
    with np.errstate(invalid="ignore"):
        water = prob > 0.5
    return water.reshape(h, w), prob.reshape(h, w)
