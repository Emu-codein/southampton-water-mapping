"""Spectral water indices and thresholds."""

from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b), with NaN where the denominator is zero or either input is NaN."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / denom
    out[denom == 0] = np.nan
    return out


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """McFeeters (1996) NDWI = (Green - NIR) / (Green + NIR). Water is high (positive)."""
    return normalized_difference(green, nir)


def mndwi(green: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """Xu (2006) modified NDWI = (Green - SWIR1) / (Green + SWIR1). Suppresses built-up areas better than NDWI."""
    return normalized_difference(green, swir)


def otsu_threshold(values: np.ndarray) -> float:
    """Otsu threshold over the finite values. Uses no labels."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    return float(threshold_otsu(v, nbins=512))


def threshold(index: np.ndarray, t: float) -> np.ndarray:
    """Water where index > t. NaN pixels become land (False)."""
    with np.errstate(invalid="ignore"):
        return np.asarray(index > t)
