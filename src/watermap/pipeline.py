"""Run the whole experiment on the downloaded data.

    python -m watermap.pipeline

Writes results/metrics.csv, results/metrics.md, results/run_info.json and figures/*.png.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import rasterio

from . import config, plots
from .indices import ndwi, otsu_threshold, threshold
from .io import load_scene
from .masks import iou_masks
from .metrics import scores
from .models import FEATURES, RF_PARAMS, N_TRAIN_SAMPLES, build_features, predict, train_rf
from .split import block_ids, make_split

# Failure-analysis windows (row0, row1, col0, col1) on the analysis grid, chosen by inspecting the error maps.
# All four lie inside the held-out test blocks, so the random forest panels are out-of-sample.
FAILURE_CROPS: dict[str, tuple[str, tuple[int, int, int, int]]] = {
    "1_fawley_saltmarsh": ("Cadland / Fawley shore: saltmarsh, creeks and mudflat edge", (950, 1130, 880, 1076)),
    "2_western_docks": ("Western Docks and Marchwood: piers, ships and dock basins", (440, 627, 450, 717)),
    "3_hythe_marina_ponds": ("Hythe marina and inland ponds: mixed pixels and vegetated water", (650, 800, 520, 717)),
    "4_urban_roof": ("Industrial estate: pale roof mistaken for water", (145, 265, 1281, 1435)),
}


def label_noise(nd: np.ndarray, ref: np.ndarray, mask: np.ndarray, margin: float = 0.3) -> dict:
    """How often the reference disagrees with spectrally unambiguous pixels (|NDWI| > margin)."""
    clear_water = mask & (nd > margin)
    clear_land = mask & (nd < -margin)
    return {
        "clear_water_labelled_land_frac": round(float((clear_water & ~ref).sum() / max(clear_water.sum(), 1)), 4),
        "clear_land_labelled_water_frac_of_ref_water": round(float((clear_land & ref).sum() / max((mask & ref).sum(), 1)), 4),
    }


def main() -> None:
    config.FIGURES.mkdir(exist_ok=True)
    config.RESULTS.mkdir(exist_ok=True)

    sc = load_scene()
    valid = sc.valid
    train, test, test_blocks = make_split(sc.ref.shape, config.N_BLOCKS, config.SEED, labels=sc.ref)
    ids = block_ids(sc.ref.shape, config.N_BLOCKS)

    # Method 1: NDWI with a fixed and an Otsu threshold. Otsu is fitted on the training area only.
    nd = ndwi(sc.band("green"), sc.band("nir"))
    t_otsu = otsu_threshold(nd[train & valid])
    preds = {
        "NDWI > 0": threshold(nd, 0.0),
        f"NDWI > Otsu ({t_otsu:.3f})": threshold(nd, t_otsu),
    }

    # Method 2: random forest on bands + indices, trained on the training blocks only.
    feats = build_features(sc.stack)
    rf = train_rf(feats, sc.ref, train & valid, config.SEED)
    rf_water, rf_prob = predict(rf, feats)
    preds["Random forest"] = rf_water

    # Evaluation on the held-out blocks.
    rows = []
    eval_sets = {
        "primary: OSM water, test blocks": test & valid,
        "sensitivity: OSM intertidal pixels excluded": test & valid & ~sc.intertidal,
    }
    for setting, mask in eval_sets.items():
        for name, pred in preds.items():
            rows.append({"evaluation": setting, "method": name, **scores(pred, sc.ref, mask)})
        rows.append({"evaluation": setting, "method": "All land (trivial)", **scores(np.zeros_like(sc.ref), sc.ref, mask)})
    for name, pred in preds.items():
        rows.append({"evaluation": "alt reference: ESA WorldCover water, test blocks", "method": name, **scores(pred, sc.worldcover, test & valid)})
    df = pd.DataFrame(rows)

    # Spread across held-out blocks: a single pooled number hides how much results vary by place.
    per_block = []
    for b in test_blocks:
        m = (ids == b) & valid
        for name, pred in preds.items():
            s = scores(pred, sc.ref, m)
            per_block.append({"block": b, "method": name, "iou": s["iou"], "f1": s["f1"], "ref_water_frac": s["ref_water_frac"]})
    pb = pd.DataFrame(per_block)
    pb.to_csv(config.RESULTS / "per_block.csv", index=False, float_format="%.4f")
    df.to_csv(config.RESULTS / "metrics.csv", index=False, float_format="%.4f")

    cols = ["method", "iou", "f1", "precision", "recall", "pred_water_frac", "ref_water_frac", "accuracy"]
    with open(config.RESULTS / "metrics.md", "w") as f:
        for setting, g in df.groupby("evaluation", sort=False):
            f.write(f"### {setting}\n\n{g[cols].to_markdown(index=False, floatfmt='.3f')}\n\n")
        wide = pb.pivot(index="block", columns="method", values="iou").join(pb.groupby("block")["ref_water_frac"].first())
        f.write(f"### IoU per held-out block (OSM reference)\n\n{wide.to_markdown(floatfmt='.3f')}\n\n")

    imp = dict(zip(FEATURES, rf.feature_importances_.round(4).tolist()))
    with rasterio.open(config.S2_STACK) as src:
        tags = src.tags()
    info = {
        "scene_id": tags.get("scene_id"),
        "scene_datetime": tags.get("datetime"),
        "crs": config.CRS,
        "grid_shape": list(sc.ref.shape),
        "seed": config.SEED,
        "test_blocks": test_blocks,
        "n_blocks": config.N_BLOCKS,
        "test_fraction_of_map": round(float(test.mean()), 4),
        "train_fraction_of_map": round(float(train.mean()), 4),
        "water_fraction_map": round(float(sc.ref[valid].mean()), 4),
        "water_fraction_train": round(float(sc.ref[train & valid].mean()), 4),
        "water_fraction_test": round(float(sc.ref[test & valid].mean()), 4),
        "otsu_threshold": round(t_otsu, 4),
        "rf_params": RF_PARAMS,
        "rf_train_samples": N_TRAIN_SAMPLES,
        "rf_feature_importance": imp,
        "osm_vs_worldcover_iou_map": round(iou_masks(sc.ref, sc.worldcover, valid), 4),
        "osm_vs_worldcover_iou_test": round(iou_masks(sc.ref, sc.worldcover, valid & test), 4),
        "intertidal_fraction_map": round(float(sc.intertidal.mean()), 4),
        "label_noise_train": label_noise(nd, sc.ref, train & valid),
        "label_noise_test": label_noise(nd, sc.ref, test & valid),
    }
    (config.RESULTS / "run_info.json").write_text(json.dumps(info, indent=2))

    # Save predictions (not committed) for the notebook.
    prof = sc.profile.copy()
    prof.update(count=4, dtype="float32", nodata=np.nan)
    with rasterio.open(config.DATA / "predictions.tif", "w", **prof) as dst:
        dst.write(np.stack([nd, preds[list(preds)[0]], preds[list(preds)[1]], rf_prob]).astype(np.float32))
        for i, d in enumerate(["ndwi", "ndwi_gt_0", "ndwi_gt_otsu", "rf_water_prob"], start=1):
            dst.set_band_description(i, d)

    # Figures.
    plots.overview(sc.stack, sc.ref, sc.intertidal, test, test_blocks, ids, config.FIGURES / "overview.png")
    plots.ndwi_histogram(nd, sc.ref, train & valid, t_otsu, config.FIGURES / "ndwi_histogram.png")
    plots.method_maps(sc.stack, {k: v & test for k, v in preds.items()}, sc.ref & test, valid & test, config.FIGURES / "error_maps_test.png")
    for old in config.FIGURES.glob("failure_*.png"):
        old.unlink()
    for key, (title, window) in FAILURE_CROPS.items():
        r0, r1, c0, c1 = window
        if not test[r0:r1, c0:c1].all():
            print(f"WARNING: failure crop {key} is not entirely inside the held-out blocks; RF panel is partly in-sample")
        plots.failure_crop(sc.stack, preds, sc.ref, sc.intertidal, window, title, config.FIGURES / f"failure_{key}.png")

    print(open(config.RESULTS / "metrics.md").read())
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
