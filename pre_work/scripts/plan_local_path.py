import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from navigation.cost_map import load_mask
from navigation.decision_policy import decide_action
from navigation.local_planner import plan_local_path


def parse_args():
    parser = argparse.ArgumentParser(description="Plan a local path from a cost map")
    parser.add_argument("--cost-map", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "local_planner")
    parser.add_argument("--start-x", type=int, default=None)
    parser.add_argument("--start-y", type=int, default=None)
    parser.add_argument("--goal-x", type=int, default=None)
    parser.add_argument("--goal-y", type=int, default=None)
    parser.add_argument("--obstacle-threshold", type=int, default=250)
    return parser.parse_args()


def normalize_cost_to_rgb(cost_map):
    cost = np.asarray(cost_map, dtype=np.float32)
    finite_mask = np.isfinite(cost)
    if not np.any(finite_mask):
        base = np.zeros(cost.shape, dtype=np.uint8)
    else:
        finite_values = cost[finite_mask]
        low = float(np.min(finite_values))
        high = float(np.max(finite_values))
        scale = max(high - low, 1.0)
        normalized = ((cost - low) / scale * 255.0).clip(0, 255)
        base = normalized.astype(np.uint8)
    return Image.fromarray(base, mode="L").convert("RGB")


def draw_path_overlay(base_image, plan_result, action_result):
    canvas = base_image.copy()
    draw = ImageDraw.Draw(canvas)

    dense_points = [tuple(point) for point in plan_result["dense_path_points"]]
    sparse_points = [tuple(point) for point in plan_result["path_points"]]
    start = tuple(plan_result["start"])
    goal = tuple(plan_result["goal"])

    if len(dense_points) >= 2:
        draw.line(dense_points, fill=(255, 80, 80), width=2)
    for x, y in sparse_points:
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 220, 0))
    draw.ellipse((start[0] - 4, start[1] - 4, start[0] + 4, start[1] + 4), fill=(0, 220, 0))
    draw.ellipse((goal[0] - 4, goal[1] - 4, goal[0] + 4, goal[1] + 4), fill=(0, 120, 255))
    draw.text((10, 10), f"action: {action_result['action']}", fill=(255, 255, 255))
    draw.text((10, 28), f"heading: {action_result['heading_deg']:.1f}", fill=(255, 255, 255))
    return canvas


def main():
    args = parse_args()
    cost_map = load_mask(args.cost_map)

    start = None
    goal = None
    if args.start_x is not None and args.start_y is not None:
        start = (args.start_x, args.start_y)
    if args.goal_x is not None and args.goal_y is not None:
        goal = (args.goal_x, args.goal_y)

    plan_result = plan_local_path(
        cost_map,
        start=start,
        goal=goal,
        obstacle_threshold=args.obstacle_threshold,
    )
    action_result = decide_action(plan_result["path_points"])

    if args.image is not None:
        base_image = Image.open(args.image).convert("RGB")
    else:
        base_image = normalize_cost_to_rgb(cost_map)

    overlay = draw_path_overlay(base_image, plan_result, action_result)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.cost_map.stem
    overlay_path = args.output_dir / f"{stem}_path.png"
    result_path = args.output_dir / f"{stem}_path.json"

    overlay.save(overlay_path)
    with open(result_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "cost_map": str(args.cost_map),
                "image": str(args.image) if args.image is not None else None,
                "plan": plan_result,
                "action": action_result,
            },
            fp,
            indent=2,
        )

    print(f"Saved overlay: {overlay_path}")
    print(f"Saved result: {result_path}")


if __name__ == "__main__":
    main()
