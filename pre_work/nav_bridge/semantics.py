"""Attach semantic labels (and derived cost) to point-cloud points.

Offroad-Nav's elevation mapper consumes ``PointCloud2`` and can consume an
``rgb`` channel; it has no notion of "semantic class".  The bridge therefore
encodes the navigation cost of each pixel into the RGB channel, which is the
least invasive way to hand our segmentation to a stack we do not want to modify.

Encoding
--------
``cost`` is a 0-255 value (0 = preferred, 255 = impassable) produced by the
project's existing :mod:`navigation` package.  It is written into all three
channels (grey) so that any downstream consumer -- including RViz, which
colourises by RGB directly -- shows a readable "darker is better" cost map.

Keeping the encoding grey rather than packing class ids into separate channels
means a stale ``emc_setup.yaml`` that forwards ``rgb: 'color'`` still produces a
sensible visualisation instead of psychedelic colours.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def costs_for_pixels(
    cost_map: np.ndarray,
    pixel_index: np.ndarray,
    fallback: int = 255,
) -> np.ndarray:
    """Look up the navigation cost of every point from its source pixel.

    Args:
        cost_map: ``(H, W)`` uint8 cost image in the *depth map's* resolution.
        pixel_index: ``(N, 2)`` int32 ``(v, u)`` indices produced by
            :func:`nav_bridge.pointcloud.depth_to_points`.
        fallback: Cost used when an index falls outside the map (should not
            happen, but a hard crash during a live run is worse than a
            conservative default).

    Returns:
        ``(N,)`` uint8 cost values.
    """
    cost_map = np.asarray(cost_map)
    pixel_index = np.asarray(pixel_index)
    if cost_map.ndim != 2:
        raise ValueError(f"cost_map must be 2D, got {cost_map.shape}")
    if pixel_index.ndim != 2 or pixel_index.shape[1] != 2:
        raise ValueError(f"pixel_index must be (N, 2), got {pixel_index.shape}")

    height, width = cost_map.shape
    v = pixel_index[:, 0]
    u = pixel_index[:, 1]
    in_bounds = (v >= 0) & (v < height) & (u >= 0) & (u < width)

    costs = np.full(pixel_index.shape[0], fill_value=int(fallback), dtype=np.uint8)
    if np.any(in_bounds):
        costs[in_bounds] = cost_map[v[in_bounds], u[in_bounds]].astype(np.uint8)
    return costs


def costs_to_rgb(costs: np.ndarray) -> np.ndarray:
    """Pack per-point costs into an ``(N, 3)`` uint8 RGB array (grey-encoded)."""
    costs = np.asarray(costs, dtype=np.uint8).reshape(-1)
    return np.stack([costs, costs, costs], axis=1)


def resize_cost_map(cost_map: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a cost map to the depth map's resolution.

    The segmentation model runs at its own input size (512x512 by default) while
    the depth map arrives at the sensor resolution, so the two must be aligned
    before the per-pixel lookup.  Nearest neighbour is deliberate: interpolating
    cost values across an obstacle boundary invents drivable pixels exactly
    where the robot must not go.
    """
    cost_map = np.asarray(cost_map)
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if cost_map.shape == (target_h, target_w):
        return cost_map.astype(np.uint8, copy=False)

    src_h, src_w = cost_map.shape
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"empty cost map with shape {cost_map.shape}")

    rows = (np.arange(target_h) * src_h // target_h).clip(0, src_h - 1)
    cols = (np.arange(target_w) * src_w // target_w).clip(0, src_w - 1)
    return cost_map[np.ix_(rows, cols)].astype(np.uint8, copy=False)


def summarize_costs(costs: np.ndarray) -> dict:
    """Return a small statistics dict for logging / debugging."""
    costs = np.asarray(costs, dtype=np.int32).reshape(-1)
    if costs.size == 0:
        return {"n": 0}
    return {
        "n": int(costs.size),
        "mean": float(costs.mean()),
        "blocked_ratio": float((costs >= 250).mean()),
        "preferred_ratio": float((costs <= 50).mean()),
    }


def segmented_cost_histogram(cost_map: np.ndarray, max_bins: int = 16) -> Optional[np.ndarray]:
    """Histogram of a cost map, primarily for offline inspection scripts."""
    cost_map = np.asarray(cost_map)
    if cost_map.size == 0:
        return None
    counts = np.bincount(cost_map.reshape(-1).astype(np.int64), minlength=256)
    return counts[: min(256, max_bins * 16)]
