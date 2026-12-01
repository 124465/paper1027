"""Offline smoke test for the nav_bridge pipeline (no ROS required).

Runs the exact code path the ROS node will use -- checkpoint loading, semantic
cost mapping, depth back-projection, cost-to-RGB encoding -- against real RUGD
frames, using a *synthetic* depth map because RUGD ships no metric depth.

Purpose
-------
Catch integration mistakes on the development laptop instead of on a rented GPU:
if this script prints a valid point cloud and a sane cost distribution, the only
remaining risk when connecting to Isaac Sim is the ROS plumbing itself.

Usage
-----
    python scripts/test_bridge_offline.py
    python scripts/test_bridge_offline.py --frame data/RUGD/images/creek/creek_00001.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from nav_bridge.config import BridgeConfig
from nav_bridge.pipeline import SemanticCostPipeline, load_model_from_checkpoint
from nav_bridge.pointcloud import PinholeIntrinsics
from navigation.label_mapping import load_navigation_config


def synthetic_ground_depth(height, width, intrinsics, camera_height=1.5, max_range=20.0):
    """Depth map of a flat ground plane seen by a forward-looking camera.

    For a plane at height ``h`` below the camera, a ray through pixel ``(u, v)``
    hits it at distance ``h * f / (v - cy)`` (for ``v > cy``).  This produces a
    physically plausible depth gradient -- near at the bottom of the image, far
    towards the horizon -- which is enough to exercise the geometry without a
    metric depth model.
    """
    depth = np.full((height, width), np.inf, dtype=np.float32)
    v = np.arange(height, dtype=np.float32)[:, None]
    below_horizon = v > (intrinsics.cy + 1.0)
    if not np.any(below_horizon):
        return depth
    dist = camera_height * intrinsics.fy / np.maximum(v - intrinsics.cy, 1e-3)
    dist = np.where(below_horizon, dist, np.inf)
    depth[:, :] = dist
    depth[depth > max_range] = np.inf
    return depth


def main():
    parser = argparse.ArgumentParser(description="Offline smoke test for nav_bridge")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "segmentation_baseline" / "best_model.pt",
    )
    parser.add_argument(
        "--frame",
        type=Path,
        default=PROJECT_ROOT / "data" / "RUGD" / "images" / "creek" / "creek_00001.png",
    )
    parser.add_argument(
        "--navigation-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "navigation_label_map.json",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--hfov", type=float, default=90.0)
    parser.add_argument("--save-cost", type=Path, default=None,
                        help="Optional path to dump the produced cost map as PNG")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    if not args.frame.exists():
        raise SystemExit(f"frame not found: {args.frame}")

    print(f"[bridge-test] checkpoint: {args.checkpoint}")
    model, label_values, ckpt = load_model_from_checkpoint(args.checkpoint, device=args.device)
    print(f"[bridge-test] model={ckpt['model_name']} classes={len(label_values)} "
          f"image_size={ckpt.get('image_size')}")

    nav_config = load_navigation_config(args.navigation_config)
    bridge_cfg = BridgeConfig()

    pipeline = SemanticCostPipeline(
        model=model,
        label_values=label_values,
        navigation_config=nav_config,
        device=args.device,
        image_size=int(ckpt.get("image_size", 512)),
        stride=args.stride,
        min_depth=bridge_cfg.min_depth,
        max_depth=bridge_cfg.max_depth,
        drop_ceiling=bridge_cfg.drop_ceiling,
        min_points=bridge_cfg.min_points,
    )

    image = np.array(Image.open(args.frame).convert("RGB"))
    height, width = image.shape[:2]
    intrinsics = PinholeIntrinsics.from_fov(width, height, args.hfov)
    depth = synthetic_ground_depth(height, width, intrinsics)

    result = pipeline.run(image, depth, intrinsics)

    print(f"[bridge-test] image {image.shape}  intrinsics fx={intrinsics.fx:.1f} "
          f"cx={intrinsics.cx:.1f} cy={intrinsics.cy:.1f}")
    print(f"[bridge-test] raw classes shape={result.raw_classes.shape} "
          f"unique={np.unique(result.raw_classes)[:12].tolist()}")
    print(f"[bridge-test] cost map shape={result.cost_map.shape} "
          f"unique={np.unique(result.cost_map).tolist()[:12]}")
    print(f"[bridge-test] points={result.points.shape} rgb={result.rgb.shape} "
          f"dtype={result.points.dtype}/{result.rgb.dtype}")
    print(f"[bridge-test] ok={result.ok} reason={result.reason}")
    print(f"[bridge-test] cost stats={result.stats}")

    if not result.ok:
        raise SystemExit("[bridge-test] FAILED: pipeline rejected the frame")

    if args.save_cost is not None:
        args.save_cost.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result.cost_map).save(args.save_cost)
        print(f"[bridge-test] cost map saved to {args.save_cost}")

    # Sanity assertions that would otherwise silently degrade the demo.
    assert result.points.shape[0] > 1000, "too few points for a usable cloud"
    assert result.points.shape[0] == result.rgb.shape[0], "points/rgb mismatch"
    assert np.all(result.points[:, 2] > 0), "non-positive depth leaked through"
    assert result.cost_map.shape == depth.shape, "cost map not aligned with depth"
    assert not np.all(result.rgb == 255), "every point is impassable"

    print("[bridge-test] PASSED")


if __name__ == "__main__":
    main()
