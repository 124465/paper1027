import math


def heading_from_path(path_points, lookahead_steps=2):
    if len(path_points) < 2:
        return {
            "heading_deg": 0.0,
            "dx": 0.0,
            "dy": 0.0,
        }

    start = path_points[0]
    target_index = min(max(1, lookahead_steps), len(path_points) - 1)
    target = path_points[target_index]

    dx = float(target[0] - start[0])
    dy = float(start[1] - target[1])
    heading_deg = math.degrees(math.atan2(dx, max(dy, 1e-6)))

    return {
        "heading_deg": heading_deg,
        "dx": dx,
        "dy": dy,
    }


def decide_action(path_points, stop_threshold=2, turn_threshold_deg=12.0):
    if len(path_points) <= stop_threshold:
        return {
            "action": "stop",
            "reason": "path_too_short",
            "heading_deg": 0.0,
        }

    heading = heading_from_path(path_points)
    angle = heading["heading_deg"]

    if angle <= -turn_threshold_deg:
        action = "turn_left"
        reason = "path_bends_to_left"
    elif angle >= turn_threshold_deg:
        action = "turn_right"
        reason = "path_bends_to_right"
    else:
        action = "forward"
        reason = "path_is_centered"

    return {
        "action": action,
        "reason": reason,
        "heading_deg": angle,
        "path_dx": heading["dx"],
        "path_dy": heading["dy"],
    }
