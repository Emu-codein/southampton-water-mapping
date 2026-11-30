"""Fixed project settings. Change nothing here mid-analysis: the bbox, scene and seed define the experiment."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# Area of interest: Southampton, the Test and Itchen estuaries and Southampton Water (WGS84 lon/lat).
BBOX_WGS84 = (-1.50, 50.83, -1.30, 50.94)  # (west, south, east, north)

# Analysis CRS: UTM zone 30N. Sentinel-2 tile 30UXB is natively in this CRS, so 10 m bands need no resampling.
CRS = "EPSG:32630"
RES = 10.0  # metres

# One low-cloud Sentinel-2 L2A scene (Microsoft Planetary Computer STAC id).
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
SCENE_ID = "S2C_MSIL2A_20250430T110641_R137_T30UXB_20250430T151423"

# Bands kept in the stack, in this order. B11 (SWIR, 20 m) is bilinearly resampled to the 10 m grid.
BANDS = ["B02", "B03", "B04", "B08", "B11"]
BAND_NAMES = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "B11": "swir1"}

SEED = 42

# Spatial split: the grid is cut into N_BLOCKS x N_BLOCKS blocks; a fixed set of blocks is held out for testing.
N_BLOCKS = 4

# Paths written by `python -m watermap.download`.
S2_STACK = DATA / "s2_stack.tif"
SCL = DATA / "s2_scl.tif"
OSM_GPKG = DATA / "osm_water.gpkg"
REF_OSM = DATA / "reference_osm.tif"
INTERTIDAL = DATA / "osm_intertidal.tif"
WORLDCOVER = DATA / "worldcover_water.tif"
