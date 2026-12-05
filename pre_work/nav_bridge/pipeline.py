"""ROS-free pipeline: RGB -> semantic cost -> depth -> coloured point cloud.

This is the part of the bridge that can be developed and tested on a machine
without ROS.  The ROS node (:mod:`nav_bridge.bridge_node`) is a thin wrapper that
feeds it ROS messages and publishes the result, so all the interesting logic is
covered by tests that run locally.

Pipeline
--------
1. run the segmentation model on the RGB frame -> ``(H, W)`` class ids
2. map class ids through ``configs/navigation_label_map.json`` -> cost map
3. back-project the depth map (from the depth sensor or a monocular estimator)
4. look up each point's cost from its source pixel -> RGB (grey = cost)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nav_bridge.pointcloud import (
    PinholeIntrinsics,
    depth_to_points,
    validate_point_cloud,
)
from nav_bridge.semantics import (
    costs_for_pixels,
    costs_to_rgb,
    resize_cost_map,
    summarize_costs,
)
from nav_bridge.semantic_tasks import apply_surface_preference


@dataclass
class FrameResult:
    """Everything produced from one RGB/depth pair."""

    points: np.ndarray          # (N, 3) float32
    rgb: np.ndarray             # (N, 3) uint8
    cost_map: np.ndarray        # (Hd, Wd) uint8, aligned to depth resolution
    raw_classes: np.ndarray     # (Hs, Ws) uint8, model output space
    ok: bool
    reason: str
    stats: dict


class SemanticCostPipeline:
    """Turns an RGB frame plus a depth map into a coloured point cloud.

    The segmentation model is injected rather than constructed here so tests can
    pass a stub and so the node can decide the device/checkpoint.
    """

    def __init__(
        self,
        model,
        label_values,
        navigation_config: dict,
        device: str = "cuda",
        image_size: int = 512,
        stride: int = 2,
        min_depth: float = 0.1,
        max_depth: float = 20.0,
        drop_ceiling: Optional[float] = 2.0,
        min_points: int = 100,
    ):
        self.model = model
        self.label_values = list(label_values)
        self.config = navigation_config
        self.device = device
        self.image_size = int(image_size)
        self.stride = int(stride)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.drop_ceiling = drop_ceiling
        self.min_points = int(min_points)

        # Reuse the project's existing mapping machinery so the bridge and the
        # offline evaluation can never disagree about what a class costs.
        from navigation.cost_map import build_navigation_targets
        from navigation.label_mapping import build_navigation_lookups

        self._build_targets = build_navigation_targets
        self._lookups = build_navigation_lookups(
            navigation_config, label_values=self.label_values
        )
        self._raw_lookup = None

    # -- model ---------------------------------------------------------------
    def _prepare_model_input(self, image_rgb: np.ndarray) -> np.ndarray:
        """PIL-free resize + ImageNet normalise, returning ``(1,3,S,S)``."""
        import torch

        height, width = image_rgb.shape[:2]
        size = self.image_size
        rows = (np.arange(size) * height // size).clip(0, height - 1)
        cols = (np.arange(size) * width // size).clip(0, width - 1)
        resized = image_rgb[np.ix_(rows, cols)].astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        resized = (resized - mean) / std
        tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def predict_classes(self, image_rgb: np.ndarray) -> np.ndarray:
        """Run the segmentation model and return raw RUGD class ids ``(S, S)``."""
        import torch
        from utils.segmentation import unwrap_model_output

        if self._raw_lookup is None:
            self._raw_lookup = torch.tensor(self.label_values, dtype=torch.long)

        tensor = self._prepare_model_input(image_rgb)
        with torch.inference_mode():
            logits = unwrap_model_output(self.model(tensor))
            indices = torch.argmax(logits, dim=1)[0].cpu()

        raw = self._raw_lookup[indices].numpy().astype(np.uint8)
        return raw

    # -- pipeline ------------------------------------------------------------
    def run(
        self,
        image_rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: PinholeIntrinsics,
        preferred_surface: Optional[str] = None,
    ) -> FrameResult:
        """Full pipeline for one frame.

        ``depth`` must already be in metres and aligned with ``intrinsics``.
        When a monocular depth model is used instead of an Isaac depth camera,
        the caller is responsible for rescaling it -- the bridge intentionally
        does not guess a scale factor.
        """
        raw_classes = self.predict_classes(image_rgb)
        targets = self._build_targets(raw_classes, self._lookups, self.config)
        cost_small = np.asarray(targets["cost"], dtype=np.uint8)

        depth = np.asarray(depth, dtype=np.float32)
        cost_map = resize_cost_map(cost_small, depth.shape)
        if preferred_surface:
            classes_aligned = resize_cost_map(raw_classes, depth.shape)
            cost_map = apply_surface_preference(
                classes_aligned,
                cost_map,
                self.config,
                preferred_surface,
            )

        points, pixel_index = depth_to_points(
            depth,
            intrinsics,
            min_depth=self.min_depth,
            max_depth=self.max_depth,
            stride=self.stride,
            drop_ceiling=self.drop_ceiling,
        )

        ok, reason = validate_point_cloud(points, min_points=self.min_points)
        stats = summarize_costs(costs_for_pixels(cost_map, pixel_index)) if ok else {}

        if not ok:
            empty_rgb = np.zeros((points.shape[0], 3), dtype=np.uint8)
            return FrameResult(
                points=points,
                rgb=empty_rgb,
                cost_map=cost_map,
                raw_classes=raw_classes,
                ok=False,
                reason=reason,
                stats=stats,
            )

        costs = costs_for_pixels(cost_map, pixel_index)
        return FrameResult(
            points=points,
            rgb=costs_to_rgb(costs),
            cost_map=cost_map,
            raw_classes=raw_classes,
            ok=True,
            reason="ok",
            stats=stats,
        )


def load_model_from_checkpoint(checkpoint_path, device: str = "cuda"):
    """Rebuild the trained segmentation model described by a checkpoint.

    Kept in this module (not in the node) so the offline smoke test
    ``scripts/test_bridge_offline.py`` exercises exactly the same loading path
    the robot will use.
    """
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = ckpt["model_name"]
    label_values = ckpt["label_values"]

    from scripts.train import build_model  # single source of truth

    model = build_model(model_name, num_classes=len(label_values))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)
    return model, label_values, ckpt
