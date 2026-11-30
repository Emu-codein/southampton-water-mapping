"""Raster alignment, rasterisation, sea-from-coastline and OSM ring repair on tiny synthetic data."""

import numpy as np
import pytest
import rasterio
import geopandas as gpd
from affine import Affine
from shapely.geometry import LineString, box

from watermap.grid import Grid, make_grid
from watermap.io import check_aligned
from watermap.masks import rasterize, sea_from_coastline
from watermap.osm import rings_from_lines
from watermap.split import block_ids, make_split


def test_make_grid_snaps_to_10m_and_covers_bbox():
    g = make_grid((-1.50, 50.83, -1.30, 50.94), "EPSG:32630", 10.0)
    left, bottom, right, top = g.bounds
    for v in (left, bottom, right, top):
        assert v % 10 == 0
    assert g.transform.a == 10 and g.transform.e == -10
    assert g.width * 10 == pytest.approx(right - left)


def test_rasterize_burns_pixel_centres():
    g = Grid("EPSG:32630", Affine(10, 0, 0, 0, -10, 100), 10, 10)
    # Box covering x 0..30, y 70..100 -> top-left 3x3 pixels
    m = rasterize([box(0, 70, 30, 100)], g)
    assert m.sum() == 9 and m[:3, :3].all()


def _write(path, transform, shape=(4, 4), crs="EPSG:32630"):
    with rasterio.open(path, "w", driver="GTiff", width=shape[1], height=shape[0], count=1, dtype="uint8", crs=crs, transform=transform) as d:
        d.write(np.zeros(shape, np.uint8), 1)
    return rasterio.open(path)


def test_check_aligned(tmp_path):
    t = Affine(10, 0, 0, 0, -10, 40)
    a = _write(tmp_path / "a.tif", t)
    b = _write(tmp_path / "b.tif", t)
    check_aligned(a, b)
    shifted = _write(tmp_path / "c.tif", Affine(10, 0, 5, 0, -10, 40))
    with pytest.raises(ValueError):
        check_aligned(a, shifted)
    other_crs = _write(tmp_path / "d.tif", t, crs="EPSG:27700")
    with pytest.raises(ValueError):
        check_aligned(a, other_crs)


def test_sea_from_coastline_uses_right_hand_side():
    # Coastline running north along x=50: OSM convention is land on the left (west), sea on the right (east).
    coast = gpd.GeoSeries([LineString([(50, -10), (50, 110)])], crs="EPSG:32630")
    sea = sea_from_coastline(coast, (0, 0, 100, 100))
    assert len(sea) == 1
    assert sea.iloc[0].bounds == pytest.approx((50, 0, 100, 100))


def test_rings_from_lines_closes_small_gap_only():
    # A square in degrees near 50N, with a ~7 m gap at the start.
    d = 0.0001
    ring = [(0, 50), (0.01, 50), (0.01, 50.01), (0, 50.01), (0, 50 + d / 1.5)]
    polys, gaps = rings_from_lines([LineString(ring)], max_gap_m=50)
    assert len(polys) == 1 and len(gaps) == 1 and gaps[0] < 50
    polys, gaps = rings_from_lines([LineString(ring[:-2])], max_gap_m=50)  # gap ~1 km
    assert polys == [] and gaps == []


def test_block_split_has_no_overlap_and_buffer():
    shape = (40, 40)
    labels = np.zeros(shape, bool)
    labels[:, 20:] = True
    train, test, blocks = make_split(shape, 4, seed=0, labels=labels, n_test=4, buffer_px=2)
    assert len(set(blocks)) == 4
    assert not (train & test).any()
    ids = block_ids(shape, 4)
    assert set(np.unique(ids[test])) == set(blocks)
    # one test block from each water-fraction stratum -> both wet and dry blocks are held out
    fr = [labels[ids == b].mean() for b in blocks]
    assert min(fr) == 0 and max(fr) == 1


def test_rings_from_lines_handles_touching_rings_split_across_ways():
    # Two outer rings sharing one vertex, each drawn as two OSM ways.
    a1, a2 = LineString([(0, 50), (0.01, 50), (0.01, 50.01)]), LineString([(0.01, 50.01), (0, 50.01), (0, 50)])
    b1, b2 = LineString([(0.01, 50.01), (0.02, 50.01), (0.02, 50.02)]), LineString([(0.02, 50.02), (0.01, 50.02), (0.01, 50.01)])
    polys, gaps = rings_from_lines([a1, a2, b1, b2])
    assert len(polys) == 2 and gaps == []
    assert sum(p.area for p in polys) == pytest.approx(2 * 0.01 * 0.01)
