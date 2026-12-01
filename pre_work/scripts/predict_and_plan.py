import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw
from torchvision.models.segmentation import (
    deeplabv3_mobilenet_v3_large,
    lraspp_mobilenet_v3_large,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from navigation.cost_map import build_navigation_targets, save_png
from navigation.decision_policy import decide_action
from navigation.high_level_planner import build_high_level_plan
from navigation.label_mapping import build_navigation_lookups, load_navigation_config
from navigation.local_planner import plan_local_path
from utils.segmentation import unwrap_model_output


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict segmentation from an image and generate a local path"
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "segmentation_baseline" / "best_model.pt",
    )
    parser.add_argument(
        "--navigation-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "navigation_label_map.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "predict_and_plan",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--obstacle-threshold", type=int, default=250)
    parser.add_argument("--start-x", type=int, default=None)
    parser.add_argument("--start-y", type=int, default=None)
    parser.add_argument("--goal-x", type=int, default=None)
    parser.add_argument("--goal-y", type=int, default=None)
    parser.add_argument("--high-level-goal", type=str, default=None)
    parser.add_argument(
        "--high-level-backend",
        type=str,
        default="none",
        choices=["none", "heuristic", "api", "local"],
    )
    parser.add_argument("--high-level-max-subgoals", type=int, default=3)
    parser.add_argument("--planner-api-url", type=str, default=None)
    parser.add_argument("--planner-api-key", type=str, default=None)
    parser.add_argument("--planner-model", type=str, default=None)
    return parser.parse_args()


def build_model(model_name, num_classes):
    if model_name == "deeplabv3":
        return deeplabv3_mobilenet_v3_large(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes,
        )

    return lraspp_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes,
    )


def normalize_size(image_size):
    if isinstance(image_size, int):
        return (image_size, image_size)
    return tuple(image_size)


def build_transform(image_size):
    return T.Compose(
        [
            T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
        ]
    )


def colorize_mask(mask, color_map):
    height, width = mask.shape
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for value, color in color_map.items():
        canvas[mask == value] = color
    return Image.fromarray(canvas, mode="RGB")


def navigation_color_maps(config):
    nav_class_ids = config["nav_class_ids"]
    risk_level_ids = config["risk_level_ids"]
    return {
        "nav_class": {
            nav_class_ids["obstacle"]: (220, 60, 60),
            nav_class_ids["traversable"]: (60, 200, 80),
            nav_class_ids["risky"]: (240, 200, 60),
            nav_class_ids["unknown"]: (90, 90, 90),
        },
        "risk_level": {
            risk_level_ids["low"]: (60, 200, 80),
            risk_level_ids["medium"]: (240, 200, 60),
            risk_level_ids["high"]: (220, 60, 60),
            risk_level_ids["unknown"]: (90, 90, 90),
        },
        "traversable": {
            0: (220, 60, 60),
            1: (60, 200, 80),
            255: (90, 90, 90),
        },
    }


def normalize_cost_to_rgb(cost_map):
    cost = np.asarray(cost_map, dtype=np.float32)
    valid = cost < 255
    base = np.zeros(cost.shape, dtype=np.uint8)
    if np.any(valid):
        values = cost[valid]
        low = float(np.min(values))
        high = float(np.max(values))
        scale = max(high - low, 1.0)
        base[valid] = ((cost[valid] - low) / scale * 255.0).clip(0, 255).astype(np.uint8)
    base[~valid] = 255
    return Image.fromarray(base, mode="L").convert("RGB")


def draw_path_overlay(base_image, plan_result, action_result):
    canvas = base_image.copy()
    draw = ImageDraw.Draw(canvas)
    dense_points = [tuple(point) for point in plan_result["dense_path_points"]]
    sparse_points = [tuple(point) for point in plan_result["path_points"]]
    start = tuple(plan_result["start"])
    goal = tuple(plan_result["goal"])

    if len(dense_points) >= 2:
        draw.line(dense_points, fill=(255, 80, 80), width=3)
    for x, y in sparse_points:
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 220, 0))
    draw.ellipse((start[0] - 4, start[1] - 4, start[0] + 4, start[1] + 4), fill=(0, 220, 0))
    draw.ellipse((goal[0] - 4, goal[1] - 4, goal[0] + 4, goal[1] + 4), fill=(0, 120, 255))
    draw.text((10, 10), f"action: {action_result['action']}", fill=(255, 255, 255))
    draw.text((10, 28), f"heading: {action_result['heading_deg']:.1f}", fill=(255, 255, 255))
    return canvas


def save_json(file_path, payload):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def _merge_plan_segments(segments):
    if not segments:
        raise ValueError("No plan segments to merge")
    merged_dense = []
    merged_sparse = []
    total_cost = 0.0
    total_length = 0
    start = segments[0]["start"]
    goal = segments[-1]["goal"]
    for idx, segment in enumerate(segments):
        dense = segment["dense_path_points"]
        sparse = segment["path_points"]
        if idx > 0 and dense:
            dense = dense[1:]
        if idx > 0 and sparse:
            sparse = sparse[1:]
        merged_dense.extend(dense)
        merged_sparse.extend(sparse)
        total_cost += float(segment.get("path_cost", 0.0))
        total_length += int(segment.get("path_length", 0))
    return {
        "start": start,
        "goal": goal,
        "path_points": merged_sparse,
        "dense_path_points": merged_dense,
        "path_cost": total_cost,
        "path_length": total_length,
        "segments": segments,
    }


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    navigation_config = load_navigation_config(args.navigation_config)

    model_name = checkpoint["model_name"]
    label_values = checkpoint["label_values"]
    image_size = normalize_size(checkpoint.get("image_size", 512))
    num_classes = len(label_values)

    model = build_model(model_name, num_classes=num_classes).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    raw_lookup = torch.tensor(label_values, dtype=torch.long)
    nav_lookups = build_navigation_lookups(navigation_config, label_values=label_values)

    transform = build_transform(image_size)
    image = Image.open(args.image).convert("RGB")
    resized_image = image.resize(image_size, resample=Image.BILINEAR)
    image_tensor = transform(image).unsqueeze(0).to(args.device)

    with torch.inference_mode():
        logits = unwrap_model_output(model(image_tensor))
        pred_indices = torch.argmax(logits, dim=1)[0].cpu()

    raw_prediction = raw_lookup[pred_indices].numpy().astype(np.uint8)
    navigation_targets = build_navigation_targets(raw_prediction, nav_lookups, navigation_config)

    start = None
    goal = None
    if args.start_x is not None and args.start_y is not None:
        start = (args.start_x, args.start_y)
    if args.goal_x is not None and args.goal_y is not None:
        goal = (args.goal_x, args.goal_y)

    high_level_plan = None
    plan_result = None
    if args.high_level_backend != "none":
        goal_text = args.high_level_goal or "move forward safely"
        high_level_plan = build_high_level_plan(
            backend=args.high_level_backend,
            cost_map=navigation_targets["cost"],
            goal_text=goal_text,
            image_path=args.image,
            obstacle_threshold=args.obstacle_threshold,
            max_subgoals=args.high_level_max_subgoals,
            start=start,
            api_url=args.planner_api_url,
            api_key=args.planner_api_key,
            model=args.planner_model,
        )
        segments = []
        start_point = start
        if start_point is None:
            for item in high_level_plan.subgoals:
                if item.get("name") == "start":
                    candidate = item.get("goal")
                    if isinstance(candidate, list) and len(candidate) == 2:
                        start_point = (int(candidate[0]), int(candidate[1]))
                        break

        subgoals = [item for item in high_level_plan.subgoals if item.get("name") != "start"]
        if goal is not None:
            subgoals.append({"name": "manual_goal", "goal": [int(goal[0]), int(goal[1])]})

        if start_point is None:
            start_point = start

        current_start = start_point
        for item in subgoals:
            target = item.get("goal")
            if not (isinstance(target, list) and len(target) == 2):
                continue
            if current_start is None:
                break
            try:
                segment = plan_local_path(
                    navigation_targets["cost"],
                    start=tuple(current_start),
                    goal=(int(target[0]), int(target[1])),
                    obstacle_threshold=args.obstacle_threshold,
                )
            except Exception:
                segments = []
                break
            segment["subgoal_name"] = item.get("name")
            segments.append(segment)
            current_start = (segment["goal"][0], segment["goal"][1])
        if segments:
            plan_result = _merge_plan_segments(segments)

    if plan_result is None:
        plan_result = plan_local_path(
            navigation_targets["cost"],
            start=start,
            goal=goal,
            obstacle_threshold=args.obstacle_threshold,
        )
    action_result = decide_action(plan_result["path_points"])

    stem = args.image.stem
    output_root = args.output_dir / stem
    output_root.mkdir(parents=True, exist_ok=True)

    save_png(output_root / "pred_raw_labels.png", raw_prediction)
    save_png(output_root / "nav_class.png", navigation_targets["nav_class"])
    save_png(output_root / "risk_level.png", navigation_targets["risk_level"])
    save_png(output_root / "cost.png", navigation_targets["cost"])
    save_png(output_root / "traversable.png", navigation_targets["traversable"])

    nav_colors = navigation_color_maps(navigation_config)
    colorize_mask(raw_prediction, {value: (value * 9 % 255, value * 17 % 255, value * 31 % 255) for value in label_values}).save(
        output_root / "pred_raw_labels_color.png"
    )
    colorize_mask(navigation_targets["nav_class"], nav_colors["nav_class"]).save(
        output_root / "nav_class_color.png"
    )
    colorize_mask(navigation_targets["risk_level"], nav_colors["risk_level"]).save(
        output_root / "risk_level_color.png"
    )
    colorize_mask(navigation_targets["traversable"], nav_colors["traversable"]).save(
        output_root / "traversable_color.png"
    )
    normalize_cost_to_rgb(navigation_targets["cost"]).save(output_root / "cost_color.png")

    path_overlay = draw_path_overlay(resized_image, plan_result, action_result)
    path_overlay.save(output_root / "path_overlay.png")

    result = {
        "image": str(args.image),
        "checkpoint": str(args.checkpoint),
        "navigation_config": str(args.navigation_config),
        "model": model_name,
        "image_size": list(image_size),
        "label_values": label_values,
        "high_level_plan": None
        if high_level_plan is None
        else {
            "backend": args.high_level_backend,
            "goal_text": high_level_plan.goal_text,
            "subgoals": high_level_plan.subgoals,
            "raw_response": high_level_plan.raw_response,
        },
        "plan": plan_result,
        "action": action_result,
        "outputs": {
            "pred_raw_labels": str(output_root / "pred_raw_labels.png"),
            "nav_class": str(output_root / "nav_class.png"),
            "risk_level": str(output_root / "risk_level.png"),
            "cost": str(output_root / "cost.png"),
            "traversable": str(output_root / "traversable.png"),
            "path_overlay": str(output_root / "path_overlay.png"),
        },
    }
    save_json(output_root / "result.json", result)

    print(f"Saved planning result to: {output_root}")
    print(f"Action: {action_result['action']}, heading={action_result['heading_deg']:.1f}")


if __name__ == "__main__":
    main()
