"""Minimal Overpass client that assembles OSM water polygons itself.

Why not osmnx: with osmnx (2.1) the tidal River Itchen relation (3534881) was silently missing from the
result, so the whole river counted as land in the reference. Building multipolygons here, from
`out geom` member geometry, makes every dropped or repaired relation visible in the log. Ring ends
up to MAX_GAP_M apart are closed; anything that still cannot form a ring is reported, not hidden.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import requests
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, polygonize_full, unary_union

ENDPOINTS = ["https://overpass.kumi.systems/api/interpreter", "https://overpass-api.de/api/interpreter"]
MAX_GAP_M = 50.0
_M_PER_DEG_LAT = 111_320.0


def overpass(query: str, cache_dir: Path, retries: int = 4) -> list[dict]:
    """POST a query, caching the raw response on disk by query hash."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{hashlib.sha1(query.encode()).hexdigest()}.json"
    if path.exists():
        return json.loads(path.read_text())["elements"]
    last = None
    for attempt in range(retries):
        for url in ENDPOINTS:
            try:
                r = requests.post(url, data={"data": query}, headers={"User-Agent": "watermap-research-script"}, timeout=180)
                if r.ok:
                    body = r.json()
                    # Overpass reports timeouts and memory limits as HTTP 200 with a "remark" and
                    # partial data. Never cache or use a partial answer.
                    if "error" in body.get("remark", "").lower():
                        last = f"{url}: {body['remark'][:200]}"
                        continue
                    path.write_text(r.text)
                    return body["elements"]
                last = f"{url}: HTTP {r.status_code}"
            except (requests.RequestException, ValueError) as e:
                last = f"{url}: {e}"
        time.sleep(10 * 2**attempt)
    raise RuntimeError(f"Overpass failed: {last}")


def tag_filter_query(tags: dict, bbox_wgs84, element_types=("way", "relation")) -> str:
    """Build an Overpass QL union. tags maps key -> True (any value) or list of values."""
    w, s, e, n = (round(v, 4) for v in bbox_wgs84)
    bb = f"({s},{w},{n},{e})"
    parts = []
    for key, val in tags.items():
        sel = f'["{key}"]' if val is True else f'["{key}"~"^({"|".join(val)})$"]'
        parts += [f"{t}{sel}{bb};" for t in element_types]
    return f"[out:json][timeout:240];({''.join(parts)});out geom;"


def _gap_m(a, b, lat) -> float:
    dx = (a[0] - b[0]) * _M_PER_DEG_LAT * np.cos(np.radians(lat))
    dy = (a[1] - b[1]) * _M_PER_DEG_LAT
    return float(np.hypot(dx, dy))


def rings_from_lines(lines: list[LineString], max_gap_m: float = MAX_GAP_M) -> tuple[list[Polygon], list[float]]:
    """Merge member ways into rings. Open chains whose ends are within max_gap_m are closed.

    Returns (polygons, list of gaps closed in metres). Chains that cannot be closed are dropped.
    """
    if not lines:
        return [], []
    # 1. Closed (and touching) rings: polygonize the noded linework.
    faces, cuts, dangles, invalid = polygonize_full(unary_union(lines))
    polys = list(faces.geoms)
    # 2. Whatever did not form a ring: merge into chains and close those with a small end gap.
    leftovers = [g for coll in (cuts, dangles, invalid) for g in getattr(coll, "geoms", [])]
    gaps = []
    if leftovers:
        noded = unary_union(leftovers)
        merged = linemerge(noded) if noded.geom_type == "MultiLineString" else noded
        for ch in getattr(merged, "geoms", [merged]):
            coords = list(ch.coords)
            if len(coords) < 3:
                continue
            gap = 0.0 if ch.is_closed else _gap_m(coords[0], coords[-1], coords[0][1])
            if gap <= max_gap_m:
                polys.append(Polygon(coords if ch.is_closed else coords + [coords[0]]))
                if gap > 0:
                    gaps.append(gap)
    return [p if p.is_valid else p.buffer(0) for p in polys], gaps


def elements_to_polygons(elements: list[dict]) -> tuple[gpd.GeoDataFrame, list[dict]]:
    """Closed ways and multipolygon relations -> GeoDataFrame (EPSG:4326). Also returns repair log."""
    rows, repairs = [], []
    for el in elements:
        tags = el.get("tags", {})
        if el["type"] == "way":
            g = el.get("geometry") or []
            coords = [(p["lon"], p["lat"]) for p in g]
            if len(coords) >= 4 and coords[0] == coords[-1]:
                poly = Polygon(coords)
                rows.append({"osm_type": "way", "osm_id": el["id"], **_keep(tags), "geometry": poly if poly.is_valid else poly.buffer(0)})
        elif el["type"] == "relation" and tags.get("type") in ("multipolygon", "boundary"):
            outer, inner = [], []
            for m in el.get("members", []):
                if m.get("type") != "way" or not m.get("geometry"):
                    continue
                ln = LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                (inner if m.get("role") == "inner" else outer).append(ln)
            outers, g_out = rings_from_lines(outer)
            inners, g_in = rings_from_lines(inner)
            if not outers:
                repairs.append({"osm_id": el["id"], "status": "dropped: rings do not close", **_keep(tags)})
                continue
            if g_out or g_in:
                repairs.append({"osm_id": el["id"], "status": f"closed gaps {[round(x, 1) for x in g_out + g_in]} m", **_keep(tags)})
            geom = unary_union(outers)
            if inners:
                geom = geom.difference(unary_union(inners))
            rows.append({"osm_type": "relation", "osm_id": el["id"], **_keep(tags), "geometry": geom})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326") if rows else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gdf, repairs


def elements_to_lines(elements: list[dict]) -> gpd.GeoDataFrame:
    rows = []
    for el in elements:
        if el["type"] == "way" and el.get("geometry"):
            rows.append({"osm_id": el["id"], "geometry": LineString([(p["lon"], p["lat"]) for p in el["geometry"]])})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


_KEEP = ("name", "natural", "water", "waterway", "landuse", "wetland", "tidal")


def _keep(tags: dict) -> dict:
    return {k: tags.get(k) for k in _KEEP}
