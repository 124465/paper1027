"""Language-independent intent parsing and semantic navigation preferences."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class NavigationIntent:
    action: str
    target: Optional[str] = None
    preferred_surface: Optional[str] = None


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"[^\w\s-]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def parse_navigation_command(text: str) -> NavigationIntent:
    """Parse the supported Chinese, English, and Russian command vocabulary.

    This deliberately uses a small explicit vocabulary instead of sending
    unconstrained model output to the robot. Unsupported or ambiguous commands
    fail closed and do not issue a navigation goal.
    """
    normalized = _normalize(text)
    if not normalized:
        raise ValueError("指令为空")

    stop_phrases = (
        "停止", "停下", "取消任务", "stop", "cancel", "abort",
        "стоп", "остановись", "отмени",
    )
    if any(phrase in normalized for phrase in stop_phrases):
        return NavigationIntent(action="stop")

    target_terms = (
        "房子", "房屋", "房子附近", "建筑", "房",
        "house", "building", "home",
        "дом", "дома", "домик", "здание",
    )
    target_found = any(term in normalized for term in target_terms)
    if not target_found:
        raise ValueError("未识别目标。当前支持房子/建筑（house/building, дом/здание）")

    grass_terms = (
        "草地", "草地上", "沿草地", "草地行驶",
        "grass", "grassy", "lawn",
        "трава", "траве", "траву", "травой",
    )
    preferred_surface = "grass" if any(term in normalized for term in grass_terms) else None
    return NavigationIntent(
        action="navigate",
        target="building",
        preferred_surface=preferred_surface,
    )


def class_ids_for_name(navigation_config: dict, class_name: str) -> list:
    """Return raw segmentation IDs whose configured name matches class_name."""
    wanted = _normalize(class_name)
    matches = []
    for raw_id, rule in navigation_config.get("label_rules", {}).items():
        name = _normalize(rule.get("name", ""))
        if name == wanted or (wanted == "building" and name in ("house", "building")):
            matches.append(int(raw_id))
    return sorted(matches)


def apply_surface_preference(
    raw_classes: np.ndarray,
    cost_map: np.ndarray,
    navigation_config: dict,
    preferred_surface: Optional[str],
    preferred_cost: int = 5,
) -> np.ndarray:
    """Return a cost map with the requested surface temporarily preferred.

    Obstacles are not changed. Only the named surface's navigation cost is
    lowered, preserving the existing obstacle and elevation safety layers.
    """
    costs = np.asarray(cost_map, dtype=np.uint8).copy()
    if not preferred_surface:
        return costs

    classes = np.asarray(raw_classes)
    if classes.shape != costs.shape:
        raise ValueError(
            f"class/cost shape mismatch: {classes.shape} != {costs.shape}"
        )

    target_ids = class_ids_for_name(navigation_config, preferred_surface)
    if not target_ids:
        raise ValueError(f"no segmentation labels configured for {preferred_surface!r}")

    rules = navigation_config.get("label_rules", {})
    obstacle_ids = {
        int(raw_id)
        for raw_id, rule in rules.items()
        if rule.get("nav_class") == "obstacle"
    }
    mask = np.isin(classes, target_ids) & ~np.isin(classes, list(obstacle_ids))
    costs[mask] = np.uint8(np.clip(int(preferred_cost), 0, 254))
    return costs
