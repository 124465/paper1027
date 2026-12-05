"""Project a visible semantic object from image pixels into camera coordinates."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from nav_bridge.pointcloud import PinholeIntrinsics
from nav_bridge.semantics import resize_cost_map
from nav_bridge.semantic_tasks import class_ids_for_name


def detect_target_point(
    raw_classes: np.ndarray,
    depth: np.ndarray,
    intrinsics: PinholeIntrinsics,
    navigation_config: dict,
    target_name: str = "building",
    min_depth: float = 0.5,
    max_depth: float = 20.0,
    min_component_pixels: int = 12,
) -> Optional[Tuple[np.ndarray, int, float]]:
    """Return ``(median_xyz, pixel_count, median_depth)`` for a visible object.

    Connected image components prevent multiple distant objects from being
    averaged into one fictitious target. The selected component favors nearby,
    sufficiently large detections.
    """
    depth = np.asarray(depth, dtype=np.float32)
    classes = resize_cost_map(np.asarray(raw_classes, dtype=np.uint8), depth.shape)
    target_ids = class_ids_for_name(navigation_config, target_name)
    if not target_ids:
        return None

    valid_depth = np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)
    mask = (np.isin(classes, target_ids) & valid_depth).astype(np.uint8)
    components = []
    try:
        import cv2

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        component_pixels = (
            np.where(labels == component_id)
            for component_id in range(1, count)
            if int(stats[component_id, cv2.CC_STAT_AREA]) >= min_component_pixels
        )
    except ImportError:
        component_pixels = _python_components(mask, min_component_pixels)

    for vs, us in component_pixels:
        zs = depth[vs, us]
        if zs.size == 0:
            continue
        area = int(zs.size)
        median_depth = float(np.median(zs))
        # Favor a clear nearby component while avoiding tiny close fragments.
        score = float(area) / max(median_depth, 0.1)
        components.append((score, vs, us, zs, median_depth))

    if not components:
        return None
    _, vs, us, zs, median_depth = max(components, key=lambda item: item[0])

    xs = (us.astype(np.float32) - intrinsics.cx) * zs / intrinsics.fx
    ys = (vs.astype(np.float32) - intrinsics.cy) * zs / intrinsics.fy
    xyz = np.array(
        [np.median(xs), np.median(ys), median_depth],
        dtype=np.float32,
    )
    return xyz, int(vs.size), median_depth


def _python_components(mask: np.ndarray, min_pixels: int):
    """Small dependency-free fallback for offline tests and minimal installs."""
    remaining = set(map(tuple, np.argwhere(mask)))
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        pixels = [seed]
        while stack:
            v, u = stack.pop()
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    if dv == 0 and du == 0:
                        continue
                    neighbor = (v + dv, u + du)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
                        pixels.append(neighbor)
        if len(pixels) >= min_pixels:
            coords = np.asarray(pixels, dtype=np.int32)
            yield coords[:, 0], coords[:, 1]
