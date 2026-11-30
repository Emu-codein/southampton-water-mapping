"""Download every input and align it to the analysis grid.

    python -m watermap.download

Writes (all EPSG:32630, 10 m, same transform and shape):
    data/s2_stack.tif         float32 surface reflectance, bands blue, green, red, nir, swir1
    data/s2_scl.tif           Sentinel-2 scene classification layer (nearest-neighbour from 20 m)
    data/reference_osm.tif    uint8 OSM water mask (inland water polygons + sea from coastline)
    data/osm_intertidal.tif   uint8 OSM-mapped mud / tidal flat / saltmarsh (for sensitivity analysis)
    data/worldcover_water.tif uint8 ESA WorldCover 2021 class 80 (permanent water bodies)
    data/osm_water.gpkg       the vector layers used above
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from . import config, osm
from .grid import Grid, project_grid
from .masks import rasterize, sea_from_coastline

WATER_TAGS = {
    "natural": ["water"],
    "water": True,
    "waterway": ["riverbank", "dock"],
    "landuse": ["reservoir", "basin"],
}
INTERTIDAL_TAGS = {"natural": ["mud", "wetland"]}
INTERTIDAL_WETLAND = {"tidalflat", "saltmarsh", "mud"}


def _read_to_grid(href: str, grid: Grid, resampling: Resampling) -> np.ndarray:
    with rasterio.open(href) as src:
        with WarpedVRT(
            src,
            crs=grid.crs,
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            resampling=resampling,
        ) as vrt:
            return vrt.read(1)


def _catalog():
    return pystac_client.Client.open(config.STAC_URL, modifier=planetary_computer.sign_inplace)


def download_s2(grid: Grid) -> dict:
    item = _catalog().get_collection("sentinel-2-l2a").get_item(config.SCENE_ID)
    if item is None:
        raise RuntimeError(f"Scene {config.SCENE_ID} not found")
    baseline = float(item.properties.get("s2:processing_baseline", "0"))
    # Processing baseline 04.00+ (from Jan 2022) adds a +1000 offset to L2A digital numbers.
    offset = 1000 if baseline >= 4.0 else 0

    stack = np.zeros((len(config.BANDS), *grid.shape), dtype=np.float32)
    nodata = np.zeros(grid.shape, dtype=bool)
    for i, band in enumerate(config.BANDS):
        rs = Resampling.nearest if band != "B11" else Resampling.bilinear
        dn = _read_to_grid(item.assets[band].href, grid, rs).astype(np.float32)
        nodata |= dn == 0
        stack[i] = (dn - offset) / 10000.0
        print(f"  {band}: done")
    stack[:, nodata] = np.nan

    profile = grid.profile(count=len(config.BANDS), dtype="float32", nodata=np.nan)
    with rasterio.open(config.S2_STACK, "w", **profile) as dst:
        dst.write(stack)
        for i, band in enumerate(config.BANDS, start=1):
            dst.set_band_description(i, config.BAND_NAMES[band])
        dst.update_tags(scene_id=item.id, datetime=str(item.datetime), processing_baseline=str(baseline))

    scl = _read_to_grid(item.assets["SCL"].href, grid, Resampling.nearest)
    with rasterio.open(config.SCL, "w", **grid.profile(1, "uint8", nodata=0)) as dst:
        dst.write(scl, 1)

    return {
        "scene_id": item.id,
        "datetime": str(item.datetime),
        "platform": item.properties.get("platform"),
        "cloud_cover_tile_pct": item.properties.get("eo:cloud_cover"),
        "processing_baseline": baseline,
        "sun_elevation_deg": 90 - float(item.properties.get("s2:mean_solar_zenith", np.nan)),
    }


def download_worldcover(grid: Grid) -> None:
    cat = _catalog()
    items = list(cat.search(collections=["esa-worldcover"], bbox=config.BBOX_WGS84).items())
    items = [it for it in items if "2021" in str(it.properties.get("esa_worldcover:product_version", "")) or "2021" in it.id] or items
    out = np.zeros(grid.shape, dtype=np.uint8)
    for it in items:
        lc = _read_to_grid(it.assets["map"].href, grid, Resampling.nearest)
        out |= (lc == 80).astype(np.uint8)
    with rasterio.open(config.WORLDCOVER, "w", **grid.profile(1, "uint8")) as dst:
        dst.write(out, 1)


def download_osm(grid: Grid) -> dict:
    cache = config.DATA / "osm_cache"
    w, s, e, n = config.BBOX_WGS84
    pad = 0.02  # fetch a little beyond the box so coastline faces close cleanly
    query_bbox = (w - pad, s - pad, e + pad, n + pad)

    water, rep_w = osm.elements_to_polygons(osm.overpass(osm.tag_filter_query(WATER_TAGS, query_bbox), cache))
    water = water.to_crs(grid.crs)

    coast = osm.elements_to_lines(osm.overpass(osm.tag_filter_query({"natural": ["coastline"]}, query_bbox, ("way",)), cache))
    coast = coast.to_crs(grid.crs)
    sea = sea_from_coastline(coast.geometry, grid.bounds)

    tidal, rep_t = osm.elements_to_polygons(osm.overpass(osm.tag_filter_query(INTERTIDAL_TAGS, query_bbox), cache))
    keep = tidal["natural"].eq("mud") | tidal["wetland"].isin(INTERTIDAL_WETLAND)
    tidal = tidal[keep].to_crs(grid.crs)

    if config.OSM_GPKG.exists():
        config.OSM_GPKG.unlink()
    water.to_file(config.OSM_GPKG, layer="inland_water")
    gpd.GeoDataFrame(geometry=sea, crs=grid.crs).to_file(config.OSM_GPKG, layer="sea")
    coast.to_file(config.OSM_GPKG, layer="coastline")
    tidal.to_file(config.OSM_GPKG, layer="intertidal")

    ref = rasterize(list(water.geometry) + list(sea), grid)
    with rasterio.open(config.REF_OSM, "w", **grid.profile(1, "uint8")) as dst:
        dst.write(ref, 1)
    inter = rasterize(list(tidal.geometry), grid)
    with rasterio.open(config.INTERTIDAL, "w", **grid.profile(1, "uint8")) as dst:
        dst.write(inter, 1)
    repairs = rep_w + [r for r in rep_t if r.get("natural") == "mud" or r.get("wetland") in INTERTIDAL_WETLAND]
    print(f"  OSM: {len(water)} water polygons, {len(sea)} sea faces, {len(tidal)} intertidal polygons")
    for r in repairs:
        print(f"  repaired relation {r['osm_id']} ({r.get('name') or r.get('water') or r.get('wetland')}): {r['status']}")
    return {"osm_repairs": repairs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["s2", "worldcover", "osm"], action="append", help="run only these steps (repeatable)")
    steps = set(parser.parse_args().only or ["s2", "worldcover", "osm"])

    config.DATA.mkdir(exist_ok=True)
    meta_path = config.DATA / "scene_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    grid = project_grid()
    print(f"Grid {grid.width} x {grid.height} px at {config.RES} m, {grid.crs}, bounds {grid.bounds}", flush=True)
    if "s2" in steps:
        print("Sentinel-2 ...", flush=True)
        meta.update(download_s2(grid))
    if "worldcover" in steps:
        print("ESA WorldCover ...", flush=True)
        download_worldcover(grid)
    if "osm" in steps:
        print("OpenStreetMap (Overpass; cached in data/osm_cache) ...", flush=True)
        meta.update(download_osm(grid))
        meta["osm_downloaded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
