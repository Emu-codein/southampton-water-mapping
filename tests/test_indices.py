import numpy as np
import pytest

from watermap.indices import mndwi, ndwi, otsu_threshold, threshold


def test_ndwi_known_values():
    green = np.array([0.10, 0.05, 0.20, 0.0])
    nir = np.array([0.02, 0.30, 0.20, 0.0])
    out = ndwi(green, nir)
    assert out[0] == pytest.approx((0.10 - 0.02) / 0.12)
    assert out[1] == pytest.approx((0.05 - 0.30) / 0.35)
    assert out[2] == pytest.approx(0.0)
    assert np.isnan(out[3])  # 0/0 is undefined, not water


def test_ndwi_range_and_sign():
    rng = np.random.default_rng(0)
    g, n = rng.uniform(0.01, 0.5, 1000), rng.uniform(0.01, 0.5, 1000)
    out = ndwi(g, n)
    assert np.all((out >= -1) & (out <= 1))
    assert np.all((out > 0) == (g > n))


def test_mndwi_uses_swir():
    assert mndwi(np.array([0.1]), np.array([0.3]))[0] == pytest.approx(-0.5)


def test_threshold_treats_nan_as_land():
    assert threshold(np.array([0.5, -0.5, np.nan, 0.0]), 0.0).tolist() == [True, False, False, False]


def test_otsu_separates_two_modes():
    rng = np.random.default_rng(1)
    v = np.concatenate([rng.normal(-0.4, 0.05, 5000), rng.normal(0.5, 0.05, 1000), [np.nan]])
    t = otsu_threshold(v)
    assert -0.3 < t < 0.4
