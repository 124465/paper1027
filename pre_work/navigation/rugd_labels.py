"""RUGD annotation decoding.

RUGD ships its semantic annotations as **RGB colormap PNGs**, not as indexed
(label-id) PNGs.  Every pixel is an RGB triple that encodes a class according to
``RUGD_annotation-colormap.txt``, e.g.::

    grass   0 102 0
    dirt  108  64 20
    tree    0 255 0

Reading such a file with ``np.array(Image.open(path))`` therefore yields an
``(H, W, 3)`` array of *colour channel values* rather than an ``(H, W)`` array of
class ids.  Feeding that tri-channel array into a 256-entry label lookup (as the
original pipeline did) silently produces a meaningless class map: only raw
values that happen to coincide with a valid label id (< 25) ever match, and the
rest fall through to the "unknown"/blocked default.

This module performs the correct conversion and is the single source of truth
for RUGD label semantics in this project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from PIL import Image

# Official RUGD colormap (id -> (R, G, B)), transcribed from
# RUGD_annotation-colormap.txt shipped with the dataset.
RUGD_COLORMAP: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),        # void
    1: (108, 64, 20),    # dirt
    2: (255, 229, 204),  # sand
    3: (0, 102, 0),      # grass
    4: (0, 255, 0),      # tree
    5: (0, 153, 153),    # pole
    6: (0, 128, 255),    # water
    7: (0, 0, 255),      # sky
    8: (255, 255, 0),    # vehicle
    9: (255, 0, 127),    # container/generic-object
    10: (64, 64, 64),    # asphalt
    11: (255, 128, 0),   # gravel
    12: (255, 0, 0),     # building
    13: (153, 76, 0),    # mulch
    14: (102, 102, 0),   # rock-bed
    15: (102, 0, 0),     # log
    16: (0, 255, 128),   # bicycle
    17: (204, 153, 255), # person
    18: (102, 0, 204),   # fence
    19: (255, 153, 204), # bush
    20: (0, 102, 102),   # sign
    21: (153, 204, 255), # rock
    22: (102, 255, 255), # bridge
    23: (101, 101, 11),  # concrete
    24: (114, 85, 47),   # picnic-table
}

RUGD_CLASS_NAMES: Dict[int, str] = {
    0: "void",
    1: "dirt",
    2: "sand",
    3: "grass",
    4: "tree",
    5: "pole",
    6: "water",
    7: "sky",
    8: "vehicle",
    9: "container/generic-object",
    10: "asphalt",
    11: "gravel",
    12: "building",
    13: "mulch",
    14: "rock-bed",
    15: "log",
    16: "bicycle",
    17: "person",
    18: "fence",
    19: "bush",
    20: "sign",
    21: "rock",
    22: "bridge",
    23: "concrete",
    24: "picnic-table",
}

NUM_CLASSES = len(RUGD_COLORMAP)
_IGNORE_INDEX = 255


def parse_colormap_file(path: Path | str) -> Dict[int, Tuple[int, int, int]]:
    """Parse an official ``RUGD_annotation-colormap.txt`` file.

    Lines look like ``<id> <name> <R> <G> <B>``; the name may contain a slash.
    """
    colormap: Dict[int, Tuple[int, int, int]] = {}
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = raw_line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(parts[0])
            rgb = (int(parts[-3]), int(parts[-2]), int(parts[-1]))
        except ValueError:
            continue
        colormap[class_id] = rgb
    return colormap


def build_rgb_to_id_lookup(
    colormap: Optional[Dict[int, Tuple[int, int, int]]] = None,
    ignore_index: int = _IGNORE_INDEX,
) -> np.ndarray:
    """Build a dense ``(256, 256, 256)`` RGB -> class-id lookup table.

    A dense table is ~16.7M entries but only costs 16 MB as ``uint8``, and it
    turns decoding into a single vectorised fancy-index — far faster than a
    per-pixel Python loop over a full 5.3 GB dataset.
    """
    colormap = colormap or RUGD_COLORMAP
    lookup = np.full((256, 256, 256), fill_value=ignore_index, dtype=np.uint8)
    for class_id, (r, g, b) in colormap.items():
        lookup[r, g, b] = class_id
    return lookup


_RGB_TO_ID = build_rgb_to_id_lookup()


def decode_annotation(
    mask: np.ndarray,
    lookup: Optional[np.ndarray] = None,
    ignore_index: int = _IGNORE_INDEX,
) -> np.ndarray:
    """Convert an RUGD annotation array to an ``(H, W)`` class-id map.

    Accepts either the raw ``(H, W, 3)`` RGB array straight from
    ``Image.open`` or an already-decoded ``(H, W)`` index array.  The latter is
    returned (with out-of-range / unmapped values normalised to
    ``ignore_index``) so the function is safe to call on both source formats.
    """
    lookup = _RGB_TO_ID if lookup is None else lookup
    array = np.asarray(mask)

    if array.ndim == 3:
        if array.shape[2] == 4:  # tolerate RGBA
            array = array[:, :, :3]
        if array.shape[2] != 3:
            raise ValueError(f"Unsupported annotation shape: {array.shape}")
        if array.dtype != np.uint8:
            array = array.astype(np.uint8, copy=False)
        return lookup[array[:, :, 0], array[:, :, 1], array[:, :, 2]]

    if array.ndim == 2:
        decoded = array.astype(np.int64, copy=False)
        valid = (decoded >= 0) & (decoded < NUM_CLASSES)
        result = np.full(decoded.shape, fill_value=ignore_index, dtype=np.uint8)
        result[valid] = decoded[valid].astype(np.uint8)
        return result

    raise ValueError(f"Unsupported annotation shape: {array.shape}")


def load_annotation(
    path: Path | str,
    lookup: Optional[np.ndarray] = None,
    ignore_index: int = _IGNORE_INDEX,
) -> np.ndarray:
    """Load an RUGD annotation PNG and return an ``(H, W)`` class-id map."""
    with Image.open(path) as image:
        array = np.array(image)
    return decode_annotation(array, lookup=lookup, ignore_index=ignore_index)


def is_rgb_annotation(path: Path | str) -> bool:
    """Return True when the file on disk is a 3-channel RGB annotation."""
    with Image.open(path) as image:
        return image.mode in ("RGB", "RGBA") or len(image.getbands()) >= 3


def class_ids_to_rgb(class_map: np.ndarray) -> np.ndarray:
    """Render an ``(H, W)`` class-id map back to its RUGD RGB colours.

    Useful for visual sanity checks: a correctly decoded map re-encoded this way
    should look identical to the original annotation.
    """
    class_map = np.asarray(class_map)
    palette = np.zeros((256, 3), dtype=np.uint8)
    for class_id, rgb in RUGD_COLORMAP.items():
        palette[class_id] = rgb
    palette[_IGNORE_INDEX] = (255, 0, 255)  # magenta = unmapped, must not appear
    clamped = np.clip(class_map, 0, 255).astype(np.uint8)
    return palette[clamped]


def class_histogram(class_map: np.ndarray) -> Dict[str, float]:
    """Return per-class pixel fractions for a decoded map (0-24 + ignore)."""
    total = int(np.asarray(class_map).size)
    if total == 0:
        return {}
    values, counts = np.unique(np.asarray(class_map), return_counts=True)
    histogram: Dict[str, float] = {}
    for value, count in zip(values.tolist(), counts.tolist()):
        name = RUGD_CLASS_NAMES.get(int(value), f"ignore({int(value)})")
        histogram[name] = float(count) / float(total)
    return histogram


def validate_roundtrip(path: Path | str) -> Tuple[bool, float]:
    """Check that decoding then re-encoding an annotation reproduces the source.

    Returns ``(ok, mismatch_fraction)``.  A correct decoder gives
    ``mismatch_fraction == 0.0``; any magenta-classified (ignore) pixel means the
    colormap is missing a colour that is actually present in the data.
    """
    with Image.open(path) as image:
        if image.mode not in ("RGB", "RGBA") or len(image.getbands()) < 3:
            return False, 1.0
        original = np.array(image)[:, :, :3]

    decoded = decode_annotation(original)
    reencoded = class_ids_to_rgb(decoded)
    mismatch = float(np.mean(np.any(original != reencoded, axis=2)))
    return mismatch == 0.0, mismatch


def iter_annotation_paths(root: Path | str) -> Iterable[Path]:
    """Yield every ``*.png`` annotation under ``root`` in sorted order."""
    return sorted(Path(root).rglob("*.png"))
