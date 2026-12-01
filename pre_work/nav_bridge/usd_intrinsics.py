"""Read camera intrinsics directly from an Isaac Sim USD stage.

Why this exists
---------------
Offroad-Nav's Isaac stage publishes ``/cam2/rgb`` but no ``/cam2/camera_info``:
the ``SensorGraph`` ActionGraph has no ``ROS1CameraInfoHelper`` node.  That blocks
back-projection, and the obvious fixes (edit the ActionGraph, or guess a field of
view) are unattractive: one requires Isaac to be running, the other silently
introduces a scale error into every point cloud.

A USD ``Camera`` prim carries the full pinhole model already::

    focalLength        = 2.208      # millimetres
    horizontalAperture = 5.76       # millimetres
    verticalAperture   = 3.24       # millimetres

so ``fx = focalLength / horizontalAperture * width_px`` (and likewise for
``fy``) recover the exact intrinsics the renderer uses, with the principal point
at ``(horizontalApertureOffset, verticalApertureOffset)`` scaled the same way.
Isaac Sim renders with a centred principal point when offsets are zero.

This module needs only ``usd-core`` (a ~30 MB pip package), not Isaac Sim, so the
intrinsics can be extracted and unit-tested on the development laptop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np


@dataclass(frozen=True)
class UsdCameraInfo:
    prim_path: str
    focal_length_mm: float
    horizontal_aperture_mm: float
    vertical_aperture_mm: float
    horizontal_offset_mm: float = 0.0
    vertical_offset_mm: float = 0.0
    clipping_near: float = 0.0
    clipping_far: float = 0.0

    @property
    def hfov_deg(self) -> float:
        """Horizontal field of view implied by the aperture and focal length."""
        return float(np.degrees(2.0 * np.arctan(self.horizontal_aperture_mm
                                                / (2.0 * self.focal_length_mm))))

    @property
    def vfov_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan(self.vertical_aperture_mm
                                                / (2.0 * self.focal_length_mm))))

    def to_intrinsics(self, width: int, height: int):
        """Convert to the project's :class:`PinholeIntrinsics` at a given resolution.

        Uses the conventional USD camera model:

            fx = f/2   (focalLength in scene units)
            ...
            fx_mm = focalLength / horizontalAperture * width

        The offset terms shift the principal point away from the image centre.
        """
        from nav_bridge.pointcloud import PinholeIntrinsics

        if width <= 0 or height <= 0:
            raise ValueError("width/height must be positive")

        fx = self.focal_length_mm / self.horizontal_aperture_mm * width
        fy = fx  # Isaac renders square pixels
        cx = width / 2.0 + self.horizontal_offset_mm / self.horizontal_aperture_mm * width
        cy = height / 2.0 - self.vertical_offset_mm / self.vertical_aperture_mm * height
        return PinholeIntrinsics(fx=float(fx), fy=float(fy),
                                 cx=float(cx), cy=float(cy),
                                 width=int(width), height=int(height))


def _require_pxr():
    try:
        from pxr import Usd, UsdGeom  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "usd-core is required to read intrinsics from a USD stage:\n"
            "    pip install usd-core"
        ) from exc
    return Usd, UsdGeom


def list_cameras(stage_path: str | Path) -> List[str]:
    """Return every ``Camera`` prim path in the stage."""
    Usd, UsdGeom = _require_pxr()
    stage = Usd.Stage.Open(str(stage_path))
    if not stage:
        raise RuntimeError(f"could not open stage: {stage_path}")
    return [str(prim.GetPath()) for prim in stage.Traverse()
            if prim.GetTypeName() == "Camera"]


def find_camera(stage_path: str | Path, name: str, exclude: Optional[Iterable[str]] = None) -> str:
    """Find a camera prim whose leaf name equals ``name``.

    Raises with the list of available names when there is no match, because a
    silent fallback here would produce a point cloud with the wrong geometry.
    """
    exclude = set(exclude or ())
    cameras = [c for c in list_cameras(stage_path) if c.split("/")[-1] not in exclude]
    matches = [c for c in cameras if c.split("/")[-1] == name]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        available = sorted({c.split("/")[-1] for c in cameras})
        raise KeyError(f"no camera named {name!r}; available: {available}")
    raise KeyError(f"multiple cameras named {name!r}: {matches}")


def read_camera(stage_path: str | Path, prim_path: str) -> UsdCameraInfo:
    """Read the pinhole parameters of one ``Camera`` prim."""
    Usd, UsdGeom = _require_pxr()
    stage = Usd.Stage.Open(str(stage_path))
    if not stage:
        raise RuntimeError(f"could not open stage: {stage_path}")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or prim.GetTypeName() != "Camera":
        raise KeyError(f"{prim_path} is not a Camera prim")

    def num(attr, default=None):
        a = prim.GetAttribute(attr)
        if a and a.Get() is not None:
            return float(a.Get())
        if default is None:
            raise KeyError(f"{prim_path} has no {attr}")
        return float(default)

    clip = prim.GetAttribute("clippingRange")
    clip_val = clip.Get() if clip and clip.Get() is not None else (0.0, 0.0)

    return UsdCameraInfo(
        prim_path=prim_path,
        focal_length_mm=num("focalLength"),
        horizontal_aperture_mm=num("horizontalAperture"),
        vertical_aperture_mm=num("verticalAperture"),
        horizontal_offset_mm=num("horizontalApertureOffset", 0.0),
        vertical_offset_mm=num("verticalApertureOffset", 0.0),
        clipping_near=float(clip_val[0]),
        clipping_far=float(clip_val[1]),
    )


def intrinsics_for(stage_path: str | Path,
                   width: int,
                   height: int,
                   camera_name: str = "CameraLeft2",
                   exclude_names: Optional[Iterable[str]] = None):
    """Convenience: resolve a camera by name and return ``PinholeIntrinsics``.

    ``CameraLeft2`` is the middle camera of Offroad-Nav's three-camera rig and is
    the one published as ``/cam2/rgb``.
    """
    prim = find_camera(stage_path, camera_name, exclude=exclude_names)
    info = read_camera(stage_path, prim)
    return info, info.to_intrinsics(width, height)
