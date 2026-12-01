from pathlib import Path
import numpy as np
from PIL import Image

from navigation.label_mapping import apply_lookup, get_binary_traversable_map
from navigation.rugd_labels import load_annotation


def load_mask(file_path):
    """Load an RUGD annotation as an ``(H, W)`` class-id map.

    RUGD annotations are **RGB colormap PNGs**. ``np.array(Image.open(...))``
    returns ``(H, W, 3)`` colours, and feeding that into a 25-entry label lookup
    leaves every pixel on the "unknown" default (cost 255), which blocks the
    whole cost map and makes path planning fail.  Decoding must go through
    :func:`navigation.rugd_labels.load_annotation`.
    """
    return load_annotation(file_path)


def save_png(file_path, array):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(file_path)


def build_navigation_targets(mask, lookups, config):
    nav_class_map = apply_lookup(
        mask,
        lookups["nav_class"],
        fallback_value=config["nav_class_ids"].get("unknown", 3),
    )
    risk_level_map = apply_lookup(
        mask,
        lookups["risk_level"],
        fallback_value=config["risk_level_ids"].get("unknown", 3),
    )
    cost_map = apply_lookup(
        mask,
        lookups["cost"],
        fallback_value=config.get("defaults", {}).get("cost", 255),
    )
    traversable_map = get_binary_traversable_map(nav_class_map, config)

    return {
        "nav_class": np.asarray(nav_class_map, dtype=np.uint8),
        "risk_level": np.asarray(risk_level_map, dtype=np.uint8),
        "cost": np.asarray(cost_map, dtype=np.uint8),
        "traversable": np.asarray(traversable_map, dtype=np.uint8),
    }
