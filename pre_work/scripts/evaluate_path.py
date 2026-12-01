import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from navigation.cost_map import load_mask
from navigation.path_metrics import evaluate_path


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the quality of a planned path")
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--cost-map", type=Path, default=None)
    parser.add_argument("--obstacle-threshold", type=int, default=250)
    parser.add_argument("--output-file", type=Path, default=None)
    return parser.parse_args()


def load_result(result_json):
    with open(result_json, "r", encoding="utf-8") as fp:
        return json.load(fp)


def resolve_path_points(payload):
    if "plan" in payload:
        plan = payload["plan"]
        return plan.get("dense_path_points") or plan.get("path_points") or []
    return payload.get("dense_path_points") or payload.get("path_points") or []


def resolve_cost_map_path(payload, explicit_cost_map):
    if explicit_cost_map is not None:
        return explicit_cost_map
    if "cost_map" in payload:
        return Path(payload["cost_map"])
    if "outputs" in payload and "cost" in payload["outputs"]:
        return Path(payload["outputs"]["cost"])
    raise ValueError("Unable to resolve cost map path, please pass --cost-map")


def resolve_action(payload):
    return payload.get("action")


def save_json(file_path, payload):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def main():
    args = parse_args()
    payload = load_result(args.result_json)
    cost_map_path = resolve_cost_map_path(payload, args.cost_map)
    path_points = resolve_path_points(payload)
    action = resolve_action(payload)

    cost_map = load_mask(cost_map_path)
    metrics = evaluate_path(
        cost_map,
        path_points,
        obstacle_threshold=args.obstacle_threshold,
    )

    result = {
        "result_json": str(args.result_json),
        "cost_map": str(cost_map_path),
        "action": action,
        "metrics": metrics,
    }

    print(
        f"collision_free={metrics['is_collision_free']}, "
        f"path_length_px={metrics['path_length_px']:.2f}, "
        f"mean_cost={metrics['path_cost_mean']:.2f}, "
        f"max_cost={metrics['path_cost_max']:.2f}, "
        f"collision_ratio={metrics['collision_ratio']:.4f}"
    )

    output_file = args.output_file or args.result_json.with_name(f"{args.result_json.stem}_eval.json")
    save_json(output_file, result)


if __name__ == "__main__":
    main()
