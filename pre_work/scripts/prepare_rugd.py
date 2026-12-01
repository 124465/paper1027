"""Prepare the RUGD dataset for the offline VLN baseline.

Copies the raw RUGD frames and annotations into a normalised layout under
``data/RUGD/`` and writes the sample/scene indexes used by every later stage.

The raw dataset location is resolved in the following order:

1. ``--raw-root`` command line argument (points at the folder that contains
   ``RUGD_frames-with-annotations`` and ``RUGD_annotations``).
2. ``RUGD_RAW_ROOT`` environment variable (same meaning).
3. ``data/raw_rugd`` inside the project.

Copying is incremental: files that already exist are skipped, so re-running
the script is cheap.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FRAMES_DIRNAME = "RUGD_frames-with-annotations"
ANNOTATIONS_DIRNAME = "RUGD_annotations"



def resolve_raw_root(explicit):
    candidates = []
    if explicit is not None:
        candidates.append(("--raw-root", Path(explicit)))
    if os.environ.get("RUGD_RAW_ROOT"):
        candidates.append(("RUGD_RAW_ROOT", Path(os.environ["RUGD_RAW_ROOT"])))
    candidates.append(("project data/raw_rugd", PROJECT_ROOT / "data" / "raw_rugd"))

    for label, candidate in candidates:
        frames = candidate / FRAMES_DIRNAME
        masks = candidate / ANNOTATIONS_DIRNAME
        if frames.is_dir() and masks.is_dir():
            print(f"[prepare_rugd] raw dataset from {label}: {candidate}")
            return candidate

    message = [
        "[prepare_rugd] could not locate the raw RUGD dataset. Tried:",
        *[f"  - {label}: {path}" for label, path in candidates],
        "",
        "Expected a folder containing both:",
        f"  {FRAMES_DIRNAME}/<scene>/<frame>.png",
        f"  {ANNOTATIONS_DIRNAME}/<scene>/<frame>.png",
        "",
        "Pass --raw-root <dir> or set RUGD_RAW_ROOT.",
    ]
    raise FileNotFoundError("\n".join(message))


def parse_args():
    parser = argparse.ArgumentParser(description="Copy raw RUGD into data/RUGD and build indexes")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="Folder containing RUGD_frames-with-annotations and RUGD_annotations",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "RUGD",
        help="Destination dataset root (default: <project>/data/RUGD)",
    )
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Only build the index files, do not copy pixel data (fast dry run)",
    )
    return parser.parse_args()


def unique_destination(dst_dir, file_name):
    """Return a destination path, adding a suffix when the frame name collides."""
    dst = dst_dir / file_name
    if not dst.exists():
        return dst
    stem = Path(file_name).stem
    suffix = Path(file_name).suffix
    counter = 1
    while True:
        candidate = dst_dir / f"{stem}__dup{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def copy_scene(scene_dir, mask_root, dst_img, dst_mask, copy_pixels):
    scene_name = scene_dir.name
    mask_scene = mask_root / scene_name
    if not mask_scene.is_dir():
        print(f"[prepare_rugd] missing mask scene: {scene_name}")
        return [], 0

    dst_img_scene = dst_img / scene_name
    dst_mask_scene = dst_mask / scene_name
    if copy_pixels:
        dst_img_scene.mkdir(parents=True, exist_ok=True)
        dst_mask_scene.mkdir(parents=True, exist_ok=True)

    samples = []
    collisions = 0
    for img_path in sorted(scene_dir.glob("*.png")):
        mask_path = mask_scene / img_path.name
        if not mask_path.exists():
            print(f"[prepare_rugd] missing mask for {scene_name}/{img_path.name}")
            continue

        if copy_pixels:
            dst_img_path = dst_img_scene / img_path.name
            dst_mask_path = dst_mask_scene / img_path.name
            if not (dst_img_path.exists() and dst_mask_path.exists()):
                dst_img_path = unique_destination(dst_img_scene, img_path.name)
                dst_mask_path = unique_destination(dst_mask_scene, dst_img_path.name)
                if dst_img_path.name != img_path.name:
                    collisions += 1
                    print(
                        f"[prepare_rugd] duplicate frame name in {scene_name}: "
                        f"{img_path.name} -> {dst_img_path.name}"
                    )
                shutil.copy2(img_path, dst_img_path)
                shutil.copy2(mask_path, dst_mask_path)
            rel = Path(scene_name) / dst_img_path.name
        else:
            rel = Path(scene_name) / img_path.name

        samples.append(rel.as_posix())

    return samples, collisions


def write_index(file_path, items):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("\n".join(items) + ("\n" if items else ""), encoding="utf-8")


def main():
    args = parse_args()
    raw_root = resolve_raw_root(args.raw_root)
    frame_root = raw_root / FRAMES_DIRNAME
    mask_root = raw_root / ANNOTATIONS_DIRNAME

    data_root = args.data_root
    dst_img = data_root / "images"
    dst_mask = data_root / "masks"
    metadata_root = data_root / "metadata"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_mask.mkdir(parents=True, exist_ok=True)
    metadata_root.mkdir(parents=True, exist_ok=True)

    scene_dirs = sorted(path for path in frame_root.iterdir() if path.is_dir())
    if not scene_dirs:
        raise FileNotFoundError(f"no scene folders found in {frame_root}")

    all_samples = []
    total_collisions = 0
    for scene_dir in scene_dirs:
        samples, collisions = copy_scene(
            scene_dir,
            mask_root=mask_root,
            dst_img=dst_img,
            dst_mask=dst_mask,
            copy_pixels=not args.no_copy,
        )
        all_samples.extend(samples)
        total_collisions += collisions
        print(f"[prepare_rugd] {scene_dir.name}: {len(samples)} frames")

    scenes = [scene_dir.name for scene_dir in scene_dirs]
    write_index(metadata_root / "scenes.txt", scenes)
    write_index(metadata_root / "samples.txt", all_samples)

    print(
        f"[prepare_rugd] finished: {len(all_samples)} images across {len(scenes)} scenes"
        + (f", {total_collisions} renamed duplicates" if total_collisions else "")
    )
    if args.no_copy:
        print("[prepare_rugd] --no-copy: pixel data was not copied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
