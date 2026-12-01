import heapq
import math

import numpy as np


def sanitize_cost_map(cost_map, obstacle_threshold=250):
    cost = np.asarray(cost_map, dtype=np.float32)
    blocked = cost >= float(obstacle_threshold)
    sanitized = cost.copy()
    sanitized[blocked] = np.inf
    return sanitized


def find_start_point(cost_map, obstacle_threshold=250, bottom_rows=120, search_radius_ratio=0.35):
    """Find a plausible robot start pixel near the bottom-centre of the frame.

    RUGD is a vehicle-mounted dataset: the bottom of each frame is the ego
    vehicle's hood/bonnet, which the annotation correctly marks as impassable.
    Searching only the very bottom band therefore always fails, so the search
    window widens upward until a free pixel is found.  ``search_radius_ratio``
    widens the lateral search from 1/8 to 35% of the image width, because the
    drivable corridor is not always centred once the hood columns are excluded.
    """
    cost = np.asarray(cost_map, dtype=np.float32)
    height, width = cost.shape
    center_x = width // 2
    search_radius = max(10, int(width * search_radius_ratio))

    def scan(row_range):
        best_point = None
        best_score = None
        for y in row_range:
            for dx in range(-search_radius, search_radius + 1):
                x = center_x + dx
                if x < 0 or x >= width:
                    continue
                cell_cost = cost[y, x]
                if cell_cost >= obstacle_threshold:
                    continue
                # Prefer low cost, centred, and as close to the bottom as possible.
                score = float(cell_cost) + abs(dx) * 0.5 + (height - 1 - y) * 0.1
                if best_score is None or score < best_score:
                    best_score = score
                    best_point = (x, y)
        return best_point

    # Pass 1: the configured bottom band (normal case).
    best_point = scan(range(height - 1, max(height - bottom_rows, -1), -1))
    if best_point is not None:
        return best_point

    # Pass 2: the ego-hood case. Widen upward until something is free.
    band = bottom_rows
    while band < height:
        lo = height - band
        hi = height - band // 2
        best_point = scan(range(hi, lo - 1, -1))
        if best_point is not None:
            return best_point
        band *= 2

    raise RuntimeError(
        "Failed to find a valid start point: no non-obstacle pixel found in "
        "the lower half of the cost map (is the whole image blocked?)"
    )


def select_goal_point(cost_map, obstacle_threshold=250, top_band_ratio=0.35, target_col=None):
    """Pick a far-away, low-cost goal near the top of the frame.

    The goal band is widened progressively (35% -> 50% -> 70% of the height)
    because some RUGD frames have no drivable pixel in the top third at all:
    the upper part of the image is sky and tree canopy, which is correctly
    marked impassable.  Returning a reachable goal matters more than keeping the
    goal at a fixed distance from the horizon.

    ``target_col`` (image x in pixels) anchors the lateral term to a specific
    column instead of the image centre.  The reactive driver sets it to the
    bearing of a map-frame waypoint, which turns the purely reactive planner
    into a goal-seeking one.
    """
    cost = np.asarray(cost_map, dtype=np.float32)
    height, width = cost.shape
    anchor_x = width / 2.0 if target_col is None else float(target_col)

    for band_ratio in (top_band_ratio, 0.5, 0.7, 0.9):
        top_limit = max(1, int(height * band_ratio))
        best_point = None
        best_score = None

        for y in range(top_limit):
            row = cost[y]
            valid_x = np.where(row < obstacle_threshold)[0]
            if len(valid_x) == 0:
                continue
            for x in valid_x:
                # Prefer rows near the top of the band, low cost, centred.
                goal_bias = (top_limit - y) * 0.8
                lateral_penalty = abs(x - anchor_x) / max(width, 1)
                score = float(cost[y, x]) - goal_bias + lateral_penalty
                if best_score is None or score < best_score:
                    best_score = score
                    best_point = (int(x), int(y))

        if best_point is not None:
            return best_point

    raise RuntimeError(
        "Failed to find a valid goal point: the whole cost map is blocked "
        "(nothing below the obstacle threshold)"
    )


def heuristic(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def get_neighbors(x, y, width, height):
    for dx, dy, step_cost in (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    ):
        nx = x + dx
        ny = y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield nx, ny, step_cost


def reconstruct_path(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar_path(cost_map, start, goal, obstacle_threshold=250):
    cost = sanitize_cost_map(cost_map, obstacle_threshold=obstacle_threshold)
    height, width = cost.shape
    sx, sy = start
    gx, gy = goal

    if not (0 <= sx < width and 0 <= sy < height):
        raise ValueError("Start point is out of bounds")
    if not (0 <= gx < width and 0 <= gy < height):
        raise ValueError("Goal point is out of bounds")
    if not np.isfinite(cost[sy, sx]):
        raise ValueError("Start point is blocked")
    if not np.isfinite(cost[gy, gx]):
        raise ValueError("Goal point is blocked")

    frontier = []
    heapq.heappush(frontier, (0.0, start))
    came_from = {}
    g_score = {start: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            return reconstruct_path(came_from, current)

        cx, cy = current
        for nx, ny, step_weight in get_neighbors(cx, cy, width, height):
            cell_cost = cost[ny, nx]
            if not np.isfinite(cell_cost):
                continue

            move_cost = step_weight * (1.0 + float(cell_cost) / 50.0)
            tentative = g_score[current] + move_cost
            neighbor = (nx, ny)

            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                priority = tentative + heuristic(neighbor, goal)
                heapq.heappush(frontier, (priority, neighbor))

    raise RuntimeError("Failed to plan a path with A* on the provided cost map")


def simplify_path(path, min_distance=8.0):
    if len(path) <= 2:
        return path

    simplified = [path[0]]
    last_point = path[0]

    for point in path[1:-1]:
        if heuristic(point, last_point) >= min_distance:
            simplified.append(point)
            last_point = point

    if simplified[-1] != path[-1]:
        simplified.append(path[-1])
    return simplified


def compute_path_cost(cost_map, path):
    cost = np.asarray(cost_map, dtype=np.float32)
    total = 0.0
    for x, y in path:
        total += float(cost[y, x])
    return total


def reachable_fallback_goal(cost_map, start, obstacle_threshold=250, step=4):
    """Return the farthest cost-map point that is actually reachable from ``start``.

    Some RUGD scenes are genuinely blocked straight ahead (``creek`` has water,
    ``trail-10`` is obstructed), so the heuristic "far and centred" goal lands in
    a different connected component and A* legitimately fails.  Instead of
    erroring out, pick the reachable pixel with the largest Euclidean distance
    from the start, which yields a meaningful (if shorter) navigation target.
    """
    free = np.asarray(cost_map, dtype=np.float32) < float(obstacle_threshold)
    height, width = free.shape

    seen = np.zeros((height, width), dtype=bool)
    stack = [tuple(start)]
    seen[start[1], start[0]] = True
    best = tuple(start)
    best_dist = -1.0
    sx, sy = start

    while stack:
        x, y = stack.pop()
        dist = (x - sx) ** 2 + (y - sy) ** 2
        if dist > best_dist:
            best_dist = dist
            best = (x, y)
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if seen[ny, nx] or not free[ny, nx]:
                continue
            seen[ny, nx] = True
            stack.append((nx, ny))

    return best


def plan_local_path(cost_map, start=None, goal=None, obstacle_threshold=250, simplify=True, target_col=None):
    start = start or find_start_point(cost_map, obstacle_threshold=obstacle_threshold)
    explicit_goal = goal is not None
    goal = goal or select_goal_point(
        cost_map, obstacle_threshold=obstacle_threshold, target_col=target_col
    )
    try:
        dense_path = astar_path(
            cost_map,
            start=start,
            goal=goal,
            obstacle_threshold=obstacle_threshold,
        )
    except RuntimeError:
        if explicit_goal:
            raise
        # Heuristic goal is unreachable (blocked corridor / different component):
        # fall back to the farthest point inside the start's connected component.
        goal = reachable_fallback_goal(
            cost_map, start, obstacle_threshold=obstacle_threshold
        )
        dense_path = astar_path(
            cost_map,
            start=start,
            goal=goal,
            obstacle_threshold=obstacle_threshold,
        )
    final_path = simplify_path(dense_path) if simplify else dense_path

    return {
        "start": [int(start[0]), int(start[1])],
        "goal": [int(goal[0]), int(goal[1])],
        "path_points": [[int(x), int(y)] for x, y in final_path],
        "dense_path_points": [[int(x), int(y)] for x, y in dense_path],
        "path_cost": compute_path_cost(cost_map, dense_path),
        "path_length": len(dense_path),
    }
