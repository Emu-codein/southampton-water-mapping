# Mapping surface water around Southampton Water from Sentinel-2

A simple index threshold (NDWI) and a random forest, compared on held-out areas of one Sentinel-2 scene. Includes an honest account of where each one fails.

![Scene and reference](figures/overview.png)

## 60-second summary

> I mapped surface water around Southampton Water from one cloud-free Sentinel-2 image and compared two methods: a classic water index, NDWI with a threshold, and a random forest trained on the bands plus two indices. The reference was OpenStreetMap water, rasterised onto the same 10 m grid. I held out whole blocks of the map for testing, so neighbouring pixels could not leak between training and test, and I scored with IoU, F1, precision and recall rather than accuracy, because a map that says "no water anywhere" already gets 88% accuracy here.
>
> Both methods are good on open water, with IoU around 0.92. The random forest is about one point better against OpenStreetMap, but about two points worse against a second reference, ESA WorldCover, and it loses in one of the four test blocks. So I can't claim it is better. Most of the remaining error is at edges: saltmarsh, piers, marinas, and places where the reference itself is out of date.
>
> The most useful lesson came from the data. My first run said the random forest was clearly worse. The cause was a missing river in my reference: the library I used had silently dropped the River Itchen. Fixing the reference changed the ranking. It's the same discipline as my Lifelight ROI work: define the regions, compare against a control with a clear metric, test honestly, and check the ground truth before trusting a result.

## Problem

Engineers working on flood risk, coastal schemes and port infrastructure need to know where water is. Satellite imagery gives frequent, wide coverage, but a water mask is only useful if you know how accurate it is and where it goes wrong. This project builds that kind of evidence for one area and one scene, kept small so that it could be finished.

## Data

| Item | Detail |
|---|---|
| Area | Southampton, the Test and Itchen estuaries and Southampton Water. Bbox (WGS84) `-1.50, 50.83, -1.30, 50.94`, about 14 x 12.5 km |
| CRS | **EPSG:32630** (WGS 84 / UTM zone 30N), 10 m pixels, grid 1435 x 1254. Everything is reprojected to this grid |
| Imagery | Sentinel-2C L2A, `S2C_MSIL2A_20250430T110641_R137_T30UXB_20250430T151423` (30 Apr 2025, 11:06 UTC, 0.006% tile cloud), from Microsoft Planetary Computer. Bands B02, B03, B04, B08 at native 10 m. B11 (SWIR, 20 m) bilinearly resampled to 10 m. The tile is natively UTM 30N, so the 10 m bands are not resampled |
| Reference | OpenStreetMap water polygons (`natural=water`, `water=*`, `waterway=riverbank/dock`, `landuse=reservoir/basin`) plus sea built from `natural=coastline`, rasterised by pixel centre |
| Cross-check | ESA WorldCover 2021, class 80 (permanent water). It agrees with the OSM reference at **IoU 0.917** over the whole map |
| Intertidal layer | OSM `natural=mud` and `wetland=tidalflat/saltmarsh`, used only for a sensitivity check |

**The reference is not ground truth.** It is crowd-sourced vector data, not a hand-labelled mask of this image. OSM water edges follow roughly mean high water, so they include mudflats and some saltmarsh. The tide in the image will not match that. In this scene 92% of the tidal flats mapped inside OSM water are wet (NDWI > 0), so the image was taken near high tide.

## Method

1. **Grid.** The bbox is projected to UTM 30N and snapped outwards to whole 10 m pixels, so every layer shares one transform. `io.check_aligned` refuses to run if any raster differs in CRS, transform or shape.
2. **Method 1: NDWI baseline.** `NDWI = (Green - NIR) / (Green + NIR)`. A pixel is water if NDWI is above (a) a fixed threshold of 0, or (b) an Otsu threshold computed on the training area only (0.004). This method uses no labels at all.
3. **Method 2: random forest.** Seven features per pixel: blue, green, red, NIR, SWIR1, NDWI, MNDWI (`(Green - SWIR1) / (Green + SWIR1)`). 200 trees, `min_samples_leaf=5`, trained on 200,000 randomly sampled training-area pixels. These settings were fixed before training and never tuned.
4. **Spatial split.** The map is cut into 4 x 4 blocks. Four blocks are held out, one drawn at random (seed 42) from each quartile of block water fraction, so the test area contains both water and land. Training pixels within 100 m of a test block are dropped. A random pixel split would put near-copies of test pixels into training and inflate the scores.
5. **Metrics.** IoU, F1, precision and recall for the water class, plus the predicted and reference water fractions. **Accuracy is not used to compare methods.** Water is 12% of the test area, so "all land" scores 88% accuracy while finding nothing (see the trivial row below).

## Results (held-out blocks 3, 5, 9, 14; 25% of the map)

**Primary: against the OSM reference.** Reference water fraction is 12.2%.

| Method | IoU | F1 | Precision | Recall | Predicted water fraction |
|---|---:|---:|---:|---:|---:|
| NDWI > 0 | 0.915 | 0.956 | 0.984 | 0.929 | 0.116 |
| NDWI > Otsu (0.004) | 0.916 | 0.956 | 0.985 | 0.929 | 0.115 |
| Random forest | **0.926** | **0.961** | 0.960 | **0.962** | 0.123 |
| All land (trivial; accuracy 0.878) | 0.000 | 0.000 | n/a | 0.000 | 0.000 |

**Same predictions, different reference or scoring:**

| Method | IoU, OSM with intertidal pixels excluded | IoU, ESA WorldCover as reference |
|---|---:|---:|
| NDWI > 0 | 0.904 | 0.937 |
| NDWI > Otsu | 0.905 | **0.938** |
| Random forest | **0.933** | 0.920 |

**IoU per held-out block (OSM reference):**

| Block | What is in it | Water fraction | NDWI > Otsu | Random forest |
|---|---|---:|---:|---:|
| 5 | Western Docks, Test estuary, Marchwood | 0.305 | 0.942 | 0.958 |
| 9 | Hythe shore, fields, ponds | 0.056 | 0.872 | 0.914 |
| 14 | Fawley refinery, Cadland saltmarsh | 0.126 | 0.896 | 0.868 |
| 3 | Industrial estate, suburbs | 0.002 | 0.005 | 0.301 |

Block 3 has almost no water (0.2%), so its IoU swings on a few hundred pixels and should not be read as a score.

**What this shows**

- Both methods map open water well. Their differences are about one or two IoU points and sit almost entirely at edges.
- The two NDWI thresholds are practically the same. The histogram is strongly bimodal and Otsu lands on 0.004, so the "obvious" threshold of 0 was already right for this scene.
- The random forest beats NDWI against OSM, loses against WorldCover, and loses on the saltmarsh block. **The evidence does not support calling it the better method.** It looks better partly because it learns the reference's own conventions (see failure 1), and it costs labels and training.
- Random forest feature importance: NDWI 0.27, NIR 0.24, SWIR1 0.24, MNDWI 0.21, visible bands 0.05 in total. The model mostly relearns the water indices, and SWIR adds the ability to reject bright roofs (failure 4).

![Error maps on held-out blocks](figures/error_maps_test.png)

## Failure analysis

All four crops are inside the held-out blocks, so the random forest panels are out-of-sample. Colours: blue = agrees with OSM water, orange = false water, magenta = missed water.

### 1. Saltmarsh and creeks on the Cadland / Fawley shore
![Saltmarsh](figures/failure_1_fawley_saltmarsh.png)

NDWI misses the vegetated marsh edge and the narrow creeks (magenta). The random forest goes the other way and paints patches of saltmarsh as water (orange). The likely reason is that in the training area OSM labels some vegetated marsh as water, because it lies seaward of the mean-high-water coastline (for example at Calshot). 4.2% of training-area OSM water pixels have NDWI below -0.3, which means they are clearly not open water in this image. A threshold never sees labels, so it cannot copy this. **For an engineer:** neither map gives a reliable edge at the marsh. Treat the shoreline as uncertain within about 2 to 3 pixels (20 to 30 m), and do not use the map to measure marsh loss or erosion.

### 2. Western Docks and Marchwood: piers, ships and dock basins
![Docks](figures/failure_2_western_docks.png)

OSM draws the water under piers and jetties, but the satellite sees decks, cranes and moored ships, so those show as missed water. A small basin that OSM maps as water shows no open water in this image. It may have been filled in or covered since it was mapped. **For an engineer:** port structures narrower than a few pixels are invisible at 10 m, and the water area around quays is under-counted. Do not use these maps to check berth clearances or structure footprints.

### 3. Hythe marina and inland ponds
![Marina and ponds](figures/failure_3_hythe_marina_ponds.png)

The marina canals are 10 to 20 m wide and full of boats and pontoons. Each pixel is a mix of water and something else (mixed pixels), so NDWI misses most of them and the random forest recovers some. A pond that OSM maps (top left) looks dry or bare in this April image, so the reference may be out of date or the pond seasonal. **For an engineer:** water bodies under about 30 m across are unreliable at this resolution. A "missed" pond can mean the map is right and the reference is wrong.

### 4. Pale roof mistaken for water
![Roof](figures/failure_4_urban_roof.png)

A large pale-blue industrial roof has slightly more green than near-infrared reflectance, so NDWI is just above 0 (0.06) and both thresholds call it water. The random forest rejects it because the roof is bright in SWIR, which water never is. **For an engineer:** an index threshold alone gives scattered false water in industrial areas. Use a SWIR-based check (MNDWI or a classifier) or a building mask before counting small water bodies in towns.

## Limitations

- **Imperfect reference.** OSM is not a labelled truth for this image. It contains mapping conventions (mean high water, water under piers), gaps and out-of-date features. Every metric here is agreement with OSM, not accuracy against reality. The OSM and WorldCover disagreement (IoU 0.917) is about the same size as the gaps between methods.
- **Tidal water line.** The scene is near high tide. At low tide the mapped mudflats would be exposed, and both methods would "miss" large areas that the reference calls water. The intertidal-excluded scores are a partial check, not a fix.
- **One scene, one area.** One date (30 Apr 2025), one estuary and four test blocks. Season, sun angle, turbidity, glint and tide will all change the numbers. Nothing here shows the methods generalise.
- **10 m pixels.** Anything under about 20 to 30 m wide (creeks, marina channels, small ponds, piers) becomes mixed pixels. The 20 m SWIR band is resampled, so it is effectively coarser than the other features.
- **Small number of test blocks.** Four blocks give a rough sense of spread, not a confidence interval. A proper comparison would use more blocks, scenes and dates.
- **OSM changes over time.** The download pulls current OSM. The run reported here used data fetched on 30 Nov 2026 (recorded in `data/scene_metadata.json`). Results can shift slightly if OSM is edited.

## How the work changed along the way

This is recorded because the changes affected the conclusions.

1. **Split rule.** The first rule held out one block per row. With seed 42 it picked the dry diagonal, giving a test set with 2.7% water, so the comparison would have been meaningless. Before any model was evaluated, I replaced it with one block per water-fraction quartile.
2. **Missing river.** My first full run used `osmnx` and showed the random forest clearly worse (IoU 0.67 against 0.73). The error maps showed the whole tidal River Itchen as "false water" for every method. `osmnx` had silently dropped the Itchen water relation, so the reference called the river land, and the random forest had learned that label in its training blocks. I replaced `osmnx` with a small Overpass client (`src/watermap/osm.py`) that assembles multipolygons itself and logs anything it repairs or drops. Agreement with WorldCover rose from IoU 0.857 to 0.917. The test blocks were re-drawn by the same fixed rule, because the block water fractions changed, and the method ranking changed. Nothing was tuned on test results at any point.

## How to run

Requires Python 3.11+.

```bash
git clone https://github.com/Emu-codein/southampton-water-mapping.git
cd southampton-water-mapping
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python -m watermap.download   # Sentinel-2, WorldCover and OSM into data/ (about 35 MB)
python -m watermap.pipeline   # metrics -> results/, figures -> figures/
pytest                        # 18 tests: indices, metrics, alignment, split, OSM ring repair
```

`watermap.download --only osm` (or `s2`, `worldcover`) reruns one step. Overpass responses are cached in `data/osm_cache/`. The public Overpass servers can be slow, and the first OSM fetch has taken from minutes to two hours. The seed is fixed (42), and rerunning the pipeline on the same data reproduces `results/metrics.csv` exactly. `notebooks/results.ipynb` only displays the saved outputs.

## Repository layout

```
src/watermap/
  config.py    bbox, scene id, CRS, seed: the fixed experiment definition
  grid.py      the single 10 m UTM 30N grid
  download.py  fetch and align Sentinel-2, WorldCover, OSM
  osm.py       Overpass client and multipolygon assembly
  masks.py     rasterisation, sea-from-coastline
  indices.py   NDWI, MNDWI, Otsu
  split.py     stratified spatial block split
  models.py    random forest features, training, prediction
  metrics.py   IoU, F1, precision, recall
  pipeline.py  end-to-end run, tables and figures
  plots.py     figures
tests/         unit tests on tiny synthetic arrays
notebooks/     results.ipynb (display only)
results/       metrics.csv, metrics.md, per_block.csv, run_info.json
figures/       PNGs used in this README
data/          not committed; created by the download step
```

## Next steps (not done)

- Several scenes across tide states and seasons, scored per date, to test whether either method generalises.
- Tide-aware labels, for example scoring the intertidal zone against tide gauge height at Southampton at the image time.
- More, smaller test blocks with block-bootstrap confidence intervals.
- Moving the pipeline to Azure ML: the download and pipeline steps map onto pipeline components, with data in Blob Storage as COGs and the random forest registered as a model. This was out of scope here.
