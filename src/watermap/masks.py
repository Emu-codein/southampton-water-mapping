"""Reference water masks: OSM polygons (including sea built from the coastline) rasterised to the analysis grid."""

from __future__ import annotations

import numpy as np
import geopandas as gpd
from rasterio import features
from shapely.geometry import Point, box
from shapely.ops import polygonize, unary_union

from .grid import Grid


def rasterize(geoms, grid: Grid, all_touched: bool = False) -> np.ndarray:
    """Burn geometries (already in grid.crs) to a uint8 0/1 mask. A pixel is 1 if its centre is inside."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(grid.shape, dtype=np.uint8)
    return features.rasterize(
        ((g, 1) for g in geoms),
        out_shape=grid.shape,
        transform=grid.transform,
        fill=0,
        dtype="uint8",
        all_touched=all_touched,
    )


def _iter_lines(geom):
    if geom.geom_type == "LineString":
        yield geom
    elif geom.geom_type in ("MultiLineString", "GeometryCollection"):
        for g in geom.geoms:
            yield from _iter_lines(g)


def sea_from_coastline(coastlines: gpd.GeoSeries, area_bounds, offset: float = 2.0) -> gpd.GeoSeries:
    """Build sea polygons inside `area_bounds` from OSM coastline lines.

    OSM does not store the sea as polygons. Coastline ways are drawn with land on the left and water
    on the right, at mean high water. We split the area by the coastline, then label each face by
    voting with points offset a few metres to the right (sea) and left (land) of every segment.
    Lines must be in a metric CRS.
    """
    area = box(*area_bounds)
    lines = [ln for g in coastlines for ln in _iter_lines(g)]
    clipped = [ln.intersection(area) for ln in lines]
    faces = list(polygonize(unary_union([area.boundary] + [c for c in clipped if not c.is_empty])))
    if not faces:
        return gpd.GeoSeries([], crs=coastlines.crs)

    sea_pts, land_pts = [], []
    for ln in lines:
        coords = np.asarray(ln.coords)
        for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
            dx, dy = x1 - x0, y1 - y0
            n = np.hypot(dx, dy)
            if n == 0:
                continue
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            rx, ry = dy / n * offset, -dx / n * offset  # unit normal to the right of travel
            sea_pts.append(Point(mx + rx, my + ry))
            land_pts.append(Point(mx - rx, my - ry))

    faces_gs = gpd.GeoSeries(faces, crs=coastlines.crs)
    sea = gpd.GeoSeries(sea_pts, crs=coastlines.crs)
    land = gpd.GeoSeries(land_pts, crs=coastlines.crs)
    sea_votes = gpd.sjoin(gpd.GeoDataFrame(geometry=sea), gpd.GeoDataFrame(geometry=faces_gs), predicate="within")["index_right"].value_counts()
    land_votes = gpd.sjoin(gpd.GeoDataFrame(geometry=land), gpd.GeoDataFrame(geometry=faces_gs), predicate="within")["index_right"].value_counts()
    is_sea = [sea_votes.get(i, 0) > land_votes.get(i, 0) for i in range(len(faces))]
    return faces_gs[is_sea].reset_index(drop=True)


def iou_masks(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    a, b = a.astype(bool), b.astype(bool)
    if valid is not None:
        a, b = a[valid], b[valid]
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else float("nan")
