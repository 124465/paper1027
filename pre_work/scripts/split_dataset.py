"""Split the prepared RUGD dataset into train/val by *scene*.

Splitting by scene (not by frame) is essential for this dataset: consecutive
frames inside a scene are near-duplicates, so a frame-level split would leak
almost every validation frame into training.

The split is deterministic given ``--seed`` and is written to plain text files
so every downstream stage reads exactly the same partition.
"""

import argparse
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SEED = 42
VAL_RATIO = 0.2


def parse_args():
    parser = argparse.ArgumentParser(description="Scene-level train/val split for RUGD")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "RUGD",
        help="Prepared dataset root (contains images/ and masks/)",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    return parser.parse_args()


def natural_scene_key(name):
    """Sort 'trail-3' before 'trail-10' (plain string sort would not)."""
    head, _, tail = name.partition("-")
    return (head, int(tail) if tail.isdigit() else 0, name)


def list_scenes(images_root):
    if not images_root.is_dir():
        raise FileNotFoundError(f"Missing prepared dataset directory: {images_root}")
    return sorted(
        (path.name for path in images_root.iterdir() if path.is_dir()),
        key=natural_scene_key,
    )


def list_scene_samples(images_root, scene_name):
    return sorted(
        path.relative_to(images_root).as_posix()
        for path in (images_root / scene_name).glob("*.png")
    )


def write_lines(file_path, items):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("\n".join(items) + ("\n" if items else ""), encoding="utf-8")


def split_scenes(scenes, seed, val_ratio):
    rng = random.Random(seed)
    shuffled = scenes[:]
    rng.shuffle(shuffled)

    if len(shuffled) <= 1:
        return shuffled, []

    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    val_scenes = sorted(shuffled[:val_count], key=natural_scene_key)
    train_scenes = sorted(shuffled[val_count:], key=natural_scene_key)
    return train_scenes, val_scenes


def main():
    args = parse_args()
    data_root = args.data_root
    images_root = data_root / "images"

    scenes = list_scenes(images_root)
    train_scenes, val_scenes = split_scenes(scenes, args.seed, args.val_ratio)

    train_samples = []
    val_samples = []
    for scene_name in train_scenes:
        train_samples.extend(list_scene_samples(images_root, scene_name))
    for scene_name in val_scenes:
        val_samples.extend(list_scene_samples(images_root, scene_name))

    write_lines(data_root / "train_scenes.txt", train_scenes)
    write_lines(data_root / "val_scenes.txt", val_scenes)
    write_lines(data_root / "train.txt", train_samples)
    write_lines(data_root / "val.txt", val_samples)

    print(f"[split_dataset] seed={args.seed} val_ratio={args.val_ratio}")
    print(f"[split_dataset] train scenes: {', '.join(train_scenes)}")
    print(f"[split_dataset] val   scenes: {', '.join(val_scenes)}")
    print(
        f"[split_dataset] finished: {len(train_scenes)} train / {len(val_scenes)} val scenes, "
        f"{len(train_samples)} train images / {len(val_samples)} val images"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
