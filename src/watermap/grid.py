"""The single analysis grid that every raster in the project is aligned to."""

from dataclasses import dataclass
import math

from affine import Affine
from rasterio.warp import transform_bounds


@dataclass(frozen=True)
class Grid:
    crs: str
    transform: Affine
    width: int
    height: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        left, top = self.transform.c, self.transform.f
        return (left, top + self.transform.e * self.height, left + self.transform.a * self.width, top)

    def profile(self, count: int, dtype: str, nodata=None) -> dict:
        return {
            "driver": "GTiff",
            "crs": self.crs,
            "transform": self.transform,
            "width": self.width,
            "height": self.height,
            "count": count,
            "dtype": dtype,
            "nodata": nodata,
            "compress": "deflate",
            "tiled": True,
        }


def make_grid(bbox_wgs84, crs: str, res: float) -> Grid:
    """Project a lon/lat bbox to `crs` and snap it outwards to multiples of `res`.

    Snapping to whole multiples of 10 m keeps the grid aligned with Sentinel-2's own pixel grid,
    so the 10 m bands are read without resampling.
    """
    west, south, east, north = transform_bounds("EPSG:4326", crs, *bbox_wgs84, densify_pts=21)
    left = math.floor(west / res) * res
    bottom = math.floor(south / res) * res
    right = math.ceil(east / res) * res
    top = math.ceil(north / res) * res
    width = int(round((right - left) / res))
    height = int(round((top - bottom) / res))
    return Grid(crs, Affine(res, 0.0, left, 0.0, -res, top), width, height)


def project_grid() -> Grid:
    from . import config

    return make_grid(config.BBOX_WGS84, config.CRS, config.RES)
