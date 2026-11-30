"""Figures. Colours: TP blue, FP orange, FN magenta (colour-blind safe), TN transparent over greyscale."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

TP, FP, FN = "#1f77b4", "#ff7f0e", "#d62ad6"


def rgb(stack: np.ndarray, scale: float = 0.15) -> np.ndarray:
    img = np.dstack([stack[2], stack[1], stack[0]]) / scale
    return np.clip(np.nan_to_num(img), 0, 1)


def error_overlay(ax, stack, pred, truth, valid=None, alpha=0.75):
    grey = rgb(stack).mean(axis=2)
    ax.imshow(grey, cmap="gray", vmin=0, vmax=1)
    cls = np.zeros(pred.shape, dtype=np.uint8)
    cls[pred & truth] = 1
    cls[pred & ~truth] = 2
    cls[~pred & truth] = 3
    if valid is not None:
        cls[~valid] = 0
    masked = np.ma.masked_equal(cls, 0)
    ax.imshow(masked, cmap=ListedColormap([TP, FP, FN]), vmin=1, vmax=3, alpha=alpha, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def error_legend(fig_or_ax, **kw):
    handles = [Patch(color=TP, label="Water, agrees with OSM (TP)"), Patch(color=FP, label="False water (FP)"), Patch(color=FN, label="Missed water (FN)")]
    fig_or_ax.legend(handles=handles, **kw)


def overview(stack, ref, intertidal, test_mask, test_blocks, block_ids, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8))
    axes[0].imshow(rgb(stack))
    axes[0].set_title("Sentinel-2 true colour, 30 Apr 2025")
    axes[1].imshow(rgb(stack).mean(axis=2), cmap="gray", vmin=0, vmax=1)
    layer = np.zeros(ref.shape, dtype=np.uint8)
    layer[ref] = 1
    layer[intertidal & ~ref] = 2
    layer[intertidal & ref] = 3
    axes[1].imshow(np.ma.masked_equal(layer, 0), cmap=ListedColormap(["#2b6cb0", "#c9a227", "#38a169"]), vmin=1, vmax=3, alpha=0.8, interpolation="nearest")
    h, w = ref.shape
    n = int(np.sqrt(block_ids.max() + 1))
    for b in test_blocks:
        r, c = divmod(b, n)
        y0, y1 = r * h // n, (r + 1) * h // n
        x0, x1 = c * w // n, (c + 1) * w // n
        axes[1].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=2))
    axes[1].set_title("OSM reference and held-out test blocks (red)")
    axes[1].legend(
        handles=[Patch(color="#2b6cb0", label="OSM water"), Patch(color="#38a169", label="OSM water, also mapped intertidal"), Patch(color="#c9a227", label="OSM intertidal only (not in reference)")],
        loc="lower left",
        fontsize=8,
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def ndwi_histogram(ndwi, ref, valid, t_otsu, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.linspace(-0.8, 1.0, 181)
    ax.hist(ndwi[valid & ~ref], bins=bins, alpha=0.6, label="OSM land", color="#8c6d31", density=True)
    ax.hist(ndwi[valid & ref], bins=bins, alpha=0.6, label="OSM water", color="#2b6cb0", density=True)
    ax.axvline(0, color="k", ls="--", lw=1, label="Fixed threshold 0")
    ax.axvline(t_otsu, color="red", ls="-", lw=1, label=f"Otsu threshold {t_otsu:.3f}")
    ax.set_xlabel("NDWI")
    ax.set_ylabel("Density")
    ax.set_title("NDWI by reference class (training area)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def method_maps(stack, preds: dict, ref, valid, path):
    fig, axes = plt.subplots(1, len(preds), figsize=(6 * len(preds), 5.6))
    for ax, (name, pred) in zip(np.atleast_1d(axes), preds.items()):
        error_overlay(ax, stack, pred, ref, valid)
        ax.set_title(name)
    error_legend(fig, loc="lower center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def failure_crop(stack, preds: dict, ref, intertidal, window, title, path):
    """Window is (row0, row1, col0, col1). Shows true colour, reference and each method's errors."""
    r0, r1, c0, c1 = window
    sl = (slice(r0, r1), slice(c0, c1))
    sub = stack[:, sl[0], sl[1]]
    n = 2 + len(preds)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.9))
    axes[0].imshow(rgb(sub, scale=0.2))
    axes[0].set_title("True colour")
    axes[1].imshow(rgb(sub, scale=0.2).mean(axis=2), cmap="gray", vmin=0, vmax=1)
    lay = np.zeros(ref[sl].shape, dtype=np.uint8)
    lay[ref[sl]] = 1
    lay[intertidal[sl] & ~ref[sl]] = 2
    lay[intertidal[sl] & ref[sl]] = 3
    axes[1].imshow(np.ma.masked_equal(lay, 0), cmap=ListedColormap(["#2b6cb0", "#c9a227", "#38a169"]), vmin=1, vmax=3, alpha=0.75, interpolation="nearest")
    axes[1].set_title("OSM reference")
    for ax, (name, pred) in zip(axes[2:], preds.items()):
        error_overlay(ax, sub, pred[sl], ref[sl])
        ax.set_title(name)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    km = (c1 - c0) * 10 / 1000
    fig.suptitle(f"{title}  ({km:.1f} km wide)", fontsize=11)
    error_legend(fig, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)
