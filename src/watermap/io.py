"""Load the aligned rasters and check they share one grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio

from . import config


@dataclass
class Scene:
    stack: np.ndarray  # (5, H, W) float32 reflectance: blue, green, red, nir, swir1
    scl: np.ndarray  # (H, W) Sentinel-2 scene classification
    ref: np.ndarray  # (H, W) bool OSM water
    intertidal: np.ndarray  # (H, W) bool OSM mud / tidal flat / saltmarsh
    worldcover: np.ndarray  # (H, W) bool ESA WorldCover permanent water
    profile: dict

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.stack).all(axis=0)

    def band(self, name: str) -> np.ndarray:
        return self.stack[list(config.BAND_NAMES.values()).index(name)]


def check_aligned(*datasets) -> None:
    """Raise if any raster differs from the first in CRS, transform or shape."""
    first = datasets[0]
    for ds in datasets[1:]:
        if ds.crs != first.crs or ds.transform != first.transform or ds.shape != first.shape:
            raise ValueError(f"{ds.name} is not aligned with {first.name}")


def load_scene() -> Scene:
    paths = [config.S2_STACK, config.SCL, config.REF_OSM, config.INTERTIDAL, config.WORLDCOVER]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing}. Run `python -m watermap.download` first.")
    dss = [rasterio.open(p) for p in paths]
    try:
        check_aligned(*dss)
        s2, scl, ref, inter, wc = dss
        return Scene(
            stack=s2.read().astype(np.float32),
            scl=scl.read(1),
            ref=ref.read(1).astype(bool),
            intertidal=inter.read(1).astype(bool),
            worldcover=wc.read(1).astype(bool),
            profile=s2.profile,
        )
    finally:
        for d in dss:
            d.close()
