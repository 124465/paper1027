"""Pure-NumPy camera geometry: depth map -> dense XYZ point cloud.

This mirrors the convention used by Offroad-Nav's own monocular pipeline
(``mono_depth/.../utils.py::DepthToPointCloud.depth_to_pointcloud``) so that the
point clouds this bridge publishes are drop-in compatible with
``elevation_mapping_cupy``:

    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    Z = Z

Frame convention matters here: Isaac Sim's camera looks down **+Z** in the ROS
optical frame, and Offroad-Nav's ``ROS1CameraHelper`` publishes images already in
that optical frame.  Keep the arithmetic identical to theirs and the points land
in the right place without any extra rotation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PinholeIntrinsics:
    """Pinhole camera intrinsics (ROS ``CameraInfo`` subset)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 0
    height: int = 0

    @classmethod
    def from_camera_info(cls, msg) -> "PinholeIntrinsics":
        """Build from a ``sensor_msgs/CameraInfo`` message.

        ``P`` (3x4 projection) is preferred over ``K`` because it carries the
        rectified intrinsics, which is what the depth map is expressed in.
        """
        p = list(getattr(msg, "P", []))
        if len(p) == 12 and p[0] > 0.0:
            fx, fy, cx, cy = p[0], p[5], p[2], p[6]
        else:
            k = list(msg.K)
            fx, fy, cx, cy = k[0], k[4], k[2], k[5]
        return cls(
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            width=int(getattr(msg, "width", 0)),
            height=int(getattr(msg, "height", 0)),
        )

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float) -> "PinholeIntrinsics":
        """Fallback when no ``CameraInfo`` is available.

        Isaac Sim's ``Camera`` prim defaults to a focal length of 18.1 mm on a
        20.955 mm horizontal aperture, but rather than guess prim values this
        helper takes an explicit horizontal FOV so the user can read it off the
        USD stage.  Used only when ``/cam2/camera_info`` is missing.
        """
        hfov = np.deg2rad(float(hfov_deg))
        fx = (width / 2.0) / np.tan(hfov / 2.0)
        return cls(
            fx=float(fx),
            fy=float(fx),
            cx=width / 2.0,
            cy=height / 2.0,
            width=int(width),
            height=int(height),
        )

    def is_valid(self) -> bool:
        return self.fx > 0.0 and self.fy > 0.0


def depth_to_points(
    depth: np.ndarray,
    intrinsics: PinholeIntrinsics,
    min_depth: float = 0.1,
    max_depth: float = 20.0,
    stride: int = 1,
    drop_ceiling: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project a depth map into a dense ``(N, 3)`` point cloud.

    Args:
        depth: ``(H, W)`` metric depth. Non-finite and non-positive values are
            treated as invalid.
        intrinsics: Camera model for the depth map's resolution.
        min_depth / max_depth: Range filter, matching ``max_depth_pcl`` in
            Offroad-Nav's configs (20 m for the navigation profile).
        stride: Pixel subsampling (``stride=2`` uses every other row/column).
            A 550x688 frame at stride 1 is ~378k points; stride 2 cuts that to
            ~94k, which is what keeps the 4 GB card and the elevation mapper
            comfortable in real time.
        drop_ceiling: Points above ``-drop_ceiling`` in camera Y are dropped.
            The camera looks along +Z with +Y pointing *down*, so ``Y < 0`` is
            above the optical axis.  Removing sky/tree canopy avoids feeding the
            elevation map points it can never place on the ground.

    Returns:
        ``(points, pixel_index)`` where ``points`` is ``(N, 3)`` float32 and
        ``pixel_index`` is ``(N, 2)`` int32 ``(v, u)`` so callers can look up the
        semantic class of every surviving point.
    """
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"expected a 2D depth map, got shape {depth.shape}")
    if not intrinsics.is_valid():
        raise ValueError("intrinsics are invalid (fx/fy must be > 0)")

    height, width = depth.shape
    if stride > 1:
        v_grid = np.arange(0, height, stride, dtype=np.int32)
        u_grid = np.arange(0, width, stride, dtype=np.int32)
    else:
        v_grid = np.arange(height, dtype=np.int32)
        u_grid = np.arange(width, dtype=np.int32)
    uu, vv = np.meshgrid(u_grid, v_grid)

    z = depth[vv, uu]
    valid = np.isfinite(z) & (z > min_depth) & (z <= max_depth)

    # Zero out invalid depths before the arithmetic so ``inf``/``nan`` never
    # enters the multiplication (that used to emit RuntimeWarnings and could
    # poison the subsequent comparisons).
    z_safe = np.where(valid, z, 0.0).astype(np.float32)
    x = (uu.astype(np.float32) - intrinsics.cx) * z_safe / intrinsics.fx
    y = (vv.astype(np.float32) - intrinsics.cy) * z_safe / intrinsics.fy

    if drop_ceiling is not None:
        # +Y points down in the optical frame, so keep only Y >= -ceiling.
        valid &= y >= -float(drop_ceiling)

    points = np.stack([x[valid], y[valid], z[valid]], axis=1).astype(np.float32)
    pixel_index = np.stack([vv[valid], uu[valid]], axis=1).astype(np.int32)
    return points, pixel_index


def points_to_grid_index(
    points: np.ndarray,
    resolution: float,
    origin: Tuple[float, float] = (0.0, 0.0),
    max_range: Optional[float] = None,
) -> np.ndarray:
    """Project XYZ points onto a top-down (X-Y) grid index.

    Returns ``(N, 2)`` int32 ``(col, row)`` indices.  Points outside
    ``max_range`` (ground-plane distance) are marked ``-1``.  This is the
    "flatten to 2.5D" step: it is exactly what the elevation mapper needs a
    semantic label per grid cell for.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"expected (N, 3) points, got {points.shape}")
    if resolution <= 0.0:
        raise ValueError("resolution must be positive")

    col = np.floor((points[:, 0] - origin[0]) / resolution).astype(np.int32)
    row = np.floor((points[:, 1] - origin[1]) / resolution).astype(np.int32)

    if max_range is not None:
        radius = np.hypot(points[:, 0], points[:, 1])
        outside = radius > float(max_range)
        col[outside] = -1
        row[outside] = -1

    return np.stack([col, row], axis=1)


def validate_point_cloud(points: np.ndarray, min_points: int = 100) -> Tuple[bool, str]:
    """Cheap sanity gate before publishing a point cloud.

    Publishing a near-empty cloud makes the elevation mapper's initialiser
    succeed on garbage and then fail much later with a confusing message, so the
    bridge refuses to publish anything implausible.

    Note: a perfectly flat wall/ground legitimately produces a constant depth,
    so only a *degenerate spatial extent* is rejected -- not a constant Z.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        return False, f"bad shape {points.shape}"
    if points.shape[0] < min_points:
        return False, f"only {points.shape[0]} points (< {min_points})"
    if not np.all(np.isfinite(points)):
        return False, "contains NaN/Inf"
    extent = np.ptp(points, axis=0)
    if float(np.linalg.norm(extent)) < 1e-3:
        return False, "degenerate (all points coincide)"
    return True, "ok"
