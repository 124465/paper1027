import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib import request

import numpy as np
import torch

from navigation.local_planner import find_start_point


@dataclass
class HighLevelPlan:
    goal_text: str
    subgoals: List[Dict[str, Any]]
    raw_response: Optional[str] = None


def _encode_image_base64(image_path: Path) -> str:
    payload = image_path.read_bytes()
    return base64.b64encode(payload).decode("utf-8")


def _summarize_cost_map(cost_map: np.ndarray, obstacle_threshold: int) -> Dict[str, Any]:
    cost = np.asarray(cost_map, dtype=np.float32)
    valid_mask = np.isfinite(cost) & (cost < float(obstacle_threshold))
    summary: Dict[str, Any] = {
        "height": int(cost.shape[0]),
        "width": int(cost.shape[1]),
        "obstacle_threshold": int(obstacle_threshold),
    }
    if np.any(valid_mask):
        values = cost[valid_mask]
        summary.update(
            {
                "valid_ratio": float(np.mean(valid_mask)),
                "min_cost": float(np.min(values)),
                "mean_cost": float(np.mean(values)),
                "max_cost": float(np.max(values)),
            }
        )
    else:
        summary.update({"valid_ratio": 0.0})
    return summary


def _select_low_cost_point_in_band(
    cost_map: np.ndarray,
    y_min: int,
    y_max: int,
    obstacle_threshold: int,
    center_bias: float = 0.3,
) -> Tuple[int, int]:
    cost = np.asarray(cost_map, dtype=np.float32)
    height, width = cost.shape
    y_min = max(0, min(height - 1, int(y_min)))
    y_max = max(0, min(height - 1, int(y_max)))
    if y_min > y_max:
        y_min, y_max = y_max, y_min

    center_x = width / 2.0
    best_point = None
    best_score = None
    for y in range(y_min, y_max + 1):
        row = cost[y]
        valid_x = np.where(row < obstacle_threshold)[0]
        if len(valid_x) == 0:
            continue
        for x in valid_x:
            score = float(row[x]) + abs(float(x) - center_x) * center_bias
            if best_score is None or score < best_score:
                best_score = score
                best_point = (int(x), int(y))
    if best_point is None:
        raise RuntimeError("Failed to select a subgoal point from the provided cost band")
    return best_point


def heuristic_high_level_plan(
    cost_map: np.ndarray,
    goal_text: str,
    obstacle_threshold: int,
    max_subgoals: int = 3,
    start: Optional[Tuple[int, int]] = None,
) -> HighLevelPlan:
    cost = np.asarray(cost_map, dtype=np.float32)
    height = int(cost.shape[0])
    width = int(cost.shape[1])
    start_point = start or find_start_point(cost, obstacle_threshold=obstacle_threshold)

    bands = []
    if max_subgoals >= 2:
        bands.append((int(height * 0.55), int(height * 0.75)))
    bands.append((0, int(height * 0.25)))
    bands = bands[: max_subgoals]

    subgoals: List[Dict[str, Any]] = []
    for idx, (y_min, y_max) in enumerate(bands):
        x, y = _select_low_cost_point_in_band(
            cost,
            y_min=y_min,
            y_max=y_max,
            obstacle_threshold=obstacle_threshold,
            center_bias=0.15 if idx == 0 else 0.35,
        )
        subgoals.append(
            {
                "name": f"subgoal_{idx+1}",
                "goal": [int(x), int(y)],
            }
        )

    return HighLevelPlan(
        goal_text=goal_text,
        subgoals=[
            {"name": "start", "goal": [int(start_point[0]), int(start_point[1])]}
        ]
        + subgoals
    )


def _build_planner_prompt(
    goal_text: str,
    cost_summary: Dict[str, Any],
    start: Tuple[int, int],
    max_subgoals: int,
) -> str:
    payload = {
        "goal_text": goal_text,
        "start": [int(start[0]), int(start[1])],
        "cost_summary": cost_summary,
        "requirements": {
            "max_subgoals": int(max_subgoals),
            "output_json_only": True,
            "schema": {
                "subgoals": [
                    {
                        "name": "string",
                        "goal": [0, 0],
                    }
                ]
            },
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> str:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(url, data=raw, headers=headers, method="POST")
    with request.urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8")


def api_high_level_plan(
    cost_map: np.ndarray,
    goal_text: str,
    image_path: Optional[Path],
    obstacle_threshold: int,
    max_subgoals: int = 3,
    start: Optional[Tuple[int, int]] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> HighLevelPlan:
    api_url = api_url or os.getenv("PLANNER_API_URL")
    if not api_url:
        raise ValueError("Planner api_url is required (PLANNER_API_URL or --planner-api-url)")

    start_point = start or find_start_point(cost_map, obstacle_threshold=obstacle_threshold)
    prompt = _build_planner_prompt(
        goal_text=goal_text,
        cost_summary=_summarize_cost_map(cost_map, obstacle_threshold=obstacle_threshold),
        start=start_point,
        max_subgoals=max_subgoals,
    )

    image_b64 = None
    if image_path is not None and image_path.exists():
        image_b64 = _encode_image_base64(image_path)

    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a navigation high-level planner. Return JSON only.",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]
    if image_b64 is not None:
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {"image_base64": image_b64, "image_format": image_path.suffix.lstrip(".")},
                    ensure_ascii=False,
                ),
            }
        )

    payload: Dict[str, Any] = {"messages": messages}
    if model is not None:
        payload["model"] = model

    headers = {"Content-Type": "application/json"}
    api_key = api_key or os.getenv("PLANNER_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    raw_response = _post_json(api_url, payload=payload, headers=headers)

    try:
        decoded = json.loads(raw_response)
        if isinstance(decoded, dict) and "choices" in decoded:
            content = decoded["choices"][0]["message"]["content"]
        else:
            content = raw_response
    except Exception:
        content = raw_response

    try:
        parsed = json.loads(content)
        subgoals = parsed.get("subgoals", [])
        if not isinstance(subgoals, list):
            raise ValueError("Invalid subgoals field")
        normalized: List[Dict[str, Any]] = []
        normalized.append(
            {
                "name": "start",
                "goal": [int(start_point[0]), int(start_point[1])],
            }
        )
        for item in subgoals[:max_subgoals]:
            goal = item.get("goal")
            if (
                isinstance(goal, list)
                and len(goal) == 2
                and all(isinstance(v, (int, float)) for v in goal)
            ):
                normalized.append(
                    {
                        "name": str(item.get("name", "subgoal")),
                        "goal": [int(goal[0]), int(goal[1])],
                    }
                )
        if len(normalized) <= 1:
            raise ValueError("No valid subgoals produced")
        return HighLevelPlan(goal_text=goal_text, subgoals=normalized, raw_response=content)
    except Exception:
        fallback = heuristic_high_level_plan(
            cost_map=cost_map,
            goal_text=goal_text,
            obstacle_threshold=obstacle_threshold,
            max_subgoals=max_subgoals,
            start=start_point,
        )
        fallback.raw_response = content
        return fallback


def local_high_level_plan(
    cost_map: np.ndarray,
    goal_text: str,
    image_path: Optional[Path],
    obstacle_threshold: int,
    max_subgoals: int = 3,
    start: Optional[Tuple[int, int]] = None,
    model: Optional[str] = None,
) -> HighLevelPlan:
    if model is None:
        raise ValueError("Local planner model is required (--planner-model)")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    start_point = start or find_start_point(cost_map, obstacle_threshold=obstacle_threshold)
    prompt = _build_planner_prompt(
        goal_text=goal_text,
        cost_summary=_summarize_cost_map(cost_map, obstacle_threshold=obstacle_threshold),
        start=start_point,
        max_subgoals=max_subgoals,
    )

    tokenizer = AutoTokenizer.from_pretrained(model)
    model_obj = AutoModelForCausalLM.from_pretrained(model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_obj = model_obj.to(device)

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    output_ids = model_obj.generate(
        input_ids,
        max_new_tokens=256,
        do_sample=False,
    )[0]
    text = tokenizer.decode(output_ids, skip_special_tokens=True)

    try:
        parsed = json.loads(text)
    except Exception:
        start_idx = text.find("{")
        end_idx = text.rfind("}")
        if start_idx >= 0 and end_idx >= start_idx:
            parsed = json.loads(text[start_idx : end_idx + 1])
        else:
            parsed = {}

    subgoals = parsed.get("subgoals", [])
    if not isinstance(subgoals, list):
        subgoals = []

    normalized: List[Dict[str, Any]] = []
    normalized.append({"name": "start", "goal": [int(start_point[0]), int(start_point[1])]})
    for item in subgoals[:max_subgoals]:
        goal = item.get("goal")
        if (
            isinstance(goal, list)
            and len(goal) == 2
            and all(isinstance(v, (int, float)) for v in goal)
        ):
            normalized.append({"name": str(item.get("name", "subgoal")), "goal": [int(goal[0]), int(goal[1])]})
    if len(normalized) <= 1:
        return heuristic_high_level_plan(
            cost_map=cost_map,
            goal_text=goal_text,
            obstacle_threshold=obstacle_threshold,
            max_subgoals=max_subgoals,
            start=start_point,
        )

    return HighLevelPlan(goal_text=goal_text, subgoals=normalized, raw_response=text)


def build_high_level_plan(
    backend: str,
    cost_map: np.ndarray,
    goal_text: str,
    image_path: Optional[Path],
    obstacle_threshold: int,
    max_subgoals: int,
    start: Optional[Tuple[int, int]] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> HighLevelPlan:
    backend = (backend or "heuristic").lower()
    if backend == "api":
        return api_high_level_plan(
            cost_map=cost_map,
            goal_text=goal_text,
            image_path=image_path,
            obstacle_threshold=obstacle_threshold,
            max_subgoals=max_subgoals,
            start=start,
            api_url=api_url,
            api_key=api_key,
            model=model,
        )
    if backend == "local":
        return local_high_level_plan(
            cost_map=cost_map,
            goal_text=goal_text,
            image_path=image_path,
            obstacle_threshold=obstacle_threshold,
            max_subgoals=max_subgoals,
            start=start,
            model=model,
        )
    return heuristic_high_level_plan(
        cost_map=cost_map,
        goal_text=goal_text,
        obstacle_threshold=obstacle_threshold,
        max_subgoals=max_subgoals,
        start=start,
    )

