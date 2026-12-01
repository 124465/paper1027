import math

import numpy as np


def to_path_tuples(path_points):
    return [tuple(map(int, point)) for point in path_points]


def euclidean_length(path_points):
    path = to_path_tuples(path_points)
    if len(path) < 2:
        return 0.0

    total = 0.0
    for (x1, y1), (x2, y2) in zip(path[:-1], path[1:]):
        total += math.hypot(x2 - x1, y2 - y1)
    return total


def heading_changes_deg(path_points):
    path = to_path_tuples(path_points)
    if len(path) < 3:
        return []

    changes = []
    for a, b, c in zip(path[:-2], path[1:-1], path[2:]):
        v1 = (b[0] - a[0], b[1] - a[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        angle1 = math.atan2(v1[1], v1[0])
        angle2 = math.atan2(v2[1], v2[0])
        delta = math.degrees(angle2 - angle1)
        while delta > 180.0:
            delta -= 360.0
        while delta < -180.0:
            delta += 360.0
        changes.append(abs(delta))
    return changes


def sample_costs_on_path(cost_map, path_points):
    cost = np.asarray(cost_map, dtype=np.float32)
    height, width = cost.shape
    samples = []
    out_of_bounds = 0

    for x, y in to_path_tuples(path_points):
        if 0 <= x < width and 0 <= y < height:
            samples.append(float(cost[y, x]))
        else:
            out_of_bounds += 1
    return samples, out_of_bounds


def evaluate_path(cost_map, path_points, obstacle_threshold=250):
    samples, out_of_bounds = sample_costs_on_path(cost_map, path_points)
    heading_changes = heading_changes_deg(path_points)
    path_len_px = euclidean_length(path_points)

    if samples:
        cost_array = np.asarray(samples, dtype=np.float32)
        collision_count = int(np.sum(cost_array >= obstacle_threshold))
        metrics = {
            "num_points": len(path_points),
            "path_length_px": path_len_px,
            "path_cost_sum": float(np.sum(cost_array)),
            "path_cost_mean": float(np.mean(cost_array)),
            "path_cost_max": float(np.max(cost_array)),
            "collision_count": collision_count,
            "collision_ratio": float(collision_count / max(len(samples), 1)),
            "out_of_bounds_count": int(out_of_bounds),
            "heading_change_mean_deg": float(np.mean(heading_changes)) if heading_changes else 0.0,
            "heading_change_max_deg": float(np.max(heading_changes)) if heading_changes else 0.0,
            "is_collision_free": collision_count == 0 and out_of_bounds == 0,
        }
    else:
        metrics = {
            "num_points": len(path_points),
            "path_length_px": path_len_px,
            "path_cost_sum": 0.0,
            "path_cost_mean": 0.0,
            "path_cost_max": 0.0,
            "collision_count": 0,
            "collision_ratio": 0.0,
            "out_of_bounds_count": int(out_of_bounds),
            "heading_change_mean_deg": float(np.mean(heading_changes)) if heading_changes else 0.0,
            "heading_change_max_deg": float(np.max(heading_changes)) if heading_changes else 0.0,
            "is_collision_free": out_of_bounds == 0,
        }

    return metrics
