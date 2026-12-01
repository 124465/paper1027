"""Does semantic-boundary masking beat blind edge masking?

Motivation
----------
Offroad-Nav (arXiv 2604.03096) removes "phantom obstacles" by running a Sobel
filter on the disparity map and masking every pixel within a fixed distance of
any detected edge.  Their ablation is strong: enabling edge masking lifts SPL
from 0.48 to 0.58 (+21%).

That filter is *blind*: it cannot tell a spurious depth edge caused by a blurry
object border from a genuine obstacle boundary.  Masking a genuine boundary
erodes the obstacle in the back-projected cloud -- the robot then believes the
obstacle is thinner than it is, or passes behind it too closely.

This script asks a narrow, measurable question before any Isaac work:

    If we mask depth edges *inside* semantic regions but preserve depth edges
    *between* different semantic classes, do we keep Offroad-Nav's phantom
    removal while eroding real obstacles less?

What it does
------------
1. Predicts segmentation for a RUGD frame (your trained model).
2. Builds two synthetic "depth" fields:
   * ``ideal``  -- clean depth: smooth inside each class, jump at class borders
   * ``blurry`` -- the same depth blurred and noised, mimicking Depth Anything
                   V2's soft object borders (the actual cause of phantoms)
3. Applies three masking strategies to ``blurry``:
   * ``sobel``     -- Offroad-Nav: Sobel on depth, mask within `k` px
   * ``canny``     -- the repo's code default: Canny, mask within `k` px
   * ``semantic``  -- ours: mask only edges *within* a class; keep class borders
4. Back-projects every variant and measures, against the ``ideal`` cloud:
   * ``phantom_rate``   -- fraction of points that have no counterpart in ideal
   * ``erosion``        -- how far genuine obstacle borders get eaten away
   * ``border_retention`` -- fraction of true class-border points surviving

Usage
-----
    python scripts/eval_semantic_edge_masking.py --device cuda --limit 40
    python scripts/eval_semantic_edge_masking.py --device cpu --limit 10 --save-dir outputs/edge_eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter

from nav_bridge.pipeline import load_model_from_checkpoint, SemanticCostPipeline
from nav_bridge.pointcloud import PinholeIntrinsics, depth_to_points
from navigation.label_mapping import load_navigation_config
from utils.segmentation import save_json


# --------------------------------------------------------------------------
# synthetic depth construction
# --------------------------------------------------------------------------
def ground_plane_depth(
    height: int,
    width: int,
    intrinsics: "PinholeIntrinsics",
    camera_height: float = 1.5,
    pitch_deg: float = 0.0,
    max_range: float = 20.0,
) -> np.ndarray:
    """Depth of a flat ground plane under a (slightly pitched) camera.

    This is the backbone of the synthetic scene: real outdoor driving is mostly
    a continuous ground plane with objects standing on it.  A per-class constant
    depth (an earlier version of this script) is unphysical -- blurring it
    invents intermediate depths everywhere and swamps the effect we want to
    measure.
    """
    v = np.arange(height, dtype=np.float32)[:, None] - intrinsics.cy
    # Positive pitch tilts the camera down, moving the horizon up the image.
    v = v + np.tan(np.deg2rad(pitch_deg)) * intrinsics.fy
    # +Y points down in the optical frame, so ground pixels satisfy v > 0.
    denom = np.maximum(v, 1e-3)
    depth = camera_height * intrinsics.fy / denom
    depth = np.broadcast_to(depth, (height, width)).astype(np.float32)
    depth = np.where(v > 0, depth, np.inf)
    depth[depth > max_range] = np.inf
    return depth.astype(np.float32)


def compose_scene_depth(classes: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Stand objects on the ground plane at depths closer than the ground.

    ``classes`` decides *what* is there; the object's depth is derived from the
    ground depth at its footprint so the seam between object and ground is a
    genuine occlusion boundary, exactly like a real scene.
    """
    scene = ground.copy()

    object_classes = {
        4: 0.45,   # tree      -- 45% of ground distance
        5: 0.55,   # pole
        8: 0.50,   # vehicle
        9: 0.50,   # container
        12: 0.40,  # building
        15: 0.65,  # log
        16: 0.55,  # bicycle
        17: 0.50,  # person
        18: 0.60,  # fence
        19: 0.70,  # bush
        20: 0.60,  # sign
        21: 0.72,  # rock
        24: 0.55,  # picnic-table
    }
    for class_id, ratio in object_classes.items():
        sel = classes == class_id
        if not np.any(sel):
            continue
        scene[sel] = np.where(
            np.isfinite(ground[sel]), ground[sel] * ratio, np.inf
        )

    # Sky is never a valid depth.
    scene[classes == 7] = np.inf
    return scene.astype(np.float32)


def make_ideal_and_blurry(
    classes: np.ndarray,
    intrinsics: "PinholeIntrinsics",
    blur_sigma: float = 1.5,
    noise_rel: float = 0.01,
    seed: int = 0,
):
    """Return ``(ideal, blurry, valid_mask)`` depth maps for a synthetic scene.

    ``ideal``  -- ground plane + objects standing on it, all seams sharp.
    ``blurry`` -- the same scene convolved with a Gaussian, which is what a
                  monocular model's soft object borders look like.  Masked
                  (``inf``) regions are excluded from the convolution so they do
                  not bleed into valid pixels.
    """
    rng = np.random.default_rng(seed)

    height, width = classes.shape
    ground = ground_plane_depth(height, width, intrinsics)
    ideal = compose_scene_depth(classes, ground)

    finite = np.isfinite(ideal)
    filled = np.where(finite, ideal, 0.0).astype(np.float32)
    weight = finite.astype(np.float32)
    num = gaussian_filter(filled * weight, sigma=blur_sigma)
    den = gaussian_filter(weight, sigma=blur_sigma)
    blurry = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.inf).astype(np.float32)

    noise = rng.normal(0.0, noise_rel, size=blurry.shape).astype(np.float32)
    blurry = np.where(np.isfinite(blurry), blurry * (1.0 + noise), np.inf).astype(np.float32)

    valid = np.isfinite(ideal) & np.isfinite(blurry)
    return ideal.astype(np.float32), blurry, valid


# --------------------------------------------------------------------------
# edge detection / masking strategies
# --------------------------------------------------------------------------
def class_border_mask(classes: np.ndarray, horizontal_only: bool = False) -> np.ndarray:
    """Boolean map of pixels lying on a semantic class boundary."""
    c = classes.astype(np.int16)
    border = np.zeros(c.shape, dtype=bool)
    if c.shape[0] > 1:
        border[:-1, :] |= c[:-1, :] != c[1:, :]
        border[1:, :] |= c[:-1, :] != c[1:, :]
    if not horizontal_only and c.shape[1] > 1:
        border[:, :-1] |= c[:, :-1] != c[:, 1:]
        border[:, 1:] |= c[:, :-1] != c[:, 1:]
    return border


def _depth_for_gradient(depth: np.ndarray) -> np.ndarray:
    """Replace invalid depths so gradient operators see no artificial cliffs."""
    finite = np.isfinite(depth)
    if not np.any(finite):
        return np.zeros_like(depth, dtype=np.float32)
    fill = float(np.median(depth[finite]))
    return np.where(finite, depth, fill).astype(np.float32)


def sobel_edge_mask(depth: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Disparity-domain Sobel edges with a robust, noise-aware threshold.

    The paper thresholds on a relative Sobel magnitude; a naive percentile
    threshold saturates once photometric noise is present (every pixel looks
    like an edge), which would make the comparison meaningless.  We instead use
    the classic robust rule ``median + k * 1.4826 * MAD``, which adapts to the
    noise floor while still firing on genuine discontinuities.
    """
    d = _depth_for_gradient(depth)
    inv = np.where(np.isfinite(depth), 1.0 / np.maximum(d, 1e-3), 0.0).astype(np.float32)
    gx = cv2.Sobel(inv, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inv, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)

    med = float(np.median(mag))
    mad = float(np.median(np.abs(mag - med)))
    sigma = 1.4826 * mad
    if sigma <= 1e-12:
        # No noise floor at all: fall back to a generous absolute fraction.
        return mag > 0.05 * float(mag.max() or 1.0)
    return mag > (med + k * sigma)


def canny_edge_mask(depth: np.ndarray) -> np.ndarray:
    """The repo's code default: Canny on the disparity map."""
    d = _depth_for_gradient(depth)
    inv = np.where(np.isfinite(depth), 1.0 / np.maximum(d, 1e-3), 0.0)
    u8 = cv2.normalize(inv, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.Canny(u8, 50, 150) > 0


def dilate(mask: np.ndarray, k: int) -> np.ndarray:
    """Grow a boolean mask by ``k`` pixels (the paper's 5-pixel rule)."""
    if k <= 0:
        return mask
    kernel = np.ones((2 * k + 1, 2 * k + 1), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def apply_mask(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = depth.copy()
    out[mask] = np.inf
    return out


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------
def cloud_statistics(points: np.ndarray, intrinsics: PinholeIntrinsics) -> dict:
    if points.shape[0] == 0:
        return {"n": 0, "mean_z": 0.0, "z_p90": 0.0, "lateral_spread": 0.0}
    z = points[:, 2]
    return {
        "n": int(points.shape[0]),
        "mean_z": float(z.mean()),
        "z_p90": float(np.percentile(z, 90)),
        "lateral_spread": float(np.ptp(points[:, 0])),
    }


def border_retention(
    depth_used: np.ndarray,
    border_mask: np.ndarray,
    min_border_px: int = 50,
) -> float:
    """Fraction of true semantic-border pixels that still carry valid depth."""
    n_border = int(border_mask.sum())
    if n_border < min_border_px:
        return float("nan")
    kept = np.isfinite(depth_used[border_mask])
    return float(kept.mean())


def phantom_rate(
    points_blurred: np.ndarray,
    points_ideal: np.ndarray,
    tolerance: float = 0.5,
    tolerance_z: float = 1.5,
) -> float:
    """Fraction of blurry-cloud points with no counterpart in the ideal cloud.

    A point counts as *phantom* only when the ideal geometry has nothing within
    ``tolerance`` laterally **and** ``tolerance_z`` in depth.  The asymmetric
    depth tolerance is deliberate: blur legitimately shifts a point by a metre
    or two in Z (it smears an object border), and call that a phantom would
    drown the signal we care about -- the isolated floating blocks the paper
    shows in Fig. 3 -- in ordinary precision loss.
    """
    if points_blurred.shape[0] == 0 or points_ideal.shape[0] == 0:
        return float("nan")
    lat = max(tolerance, 1e-3)
    dep = max(tolerance_z, 1e-3)

    def voxelize(p):
        ix = np.floor(p[:, 0] / lat).astype(np.int64)
        iz = np.floor(p[:, 2] / dep).astype(np.int64)
        return set(zip(ix.tolist(), iz.tolist()))

    ideal_vox = voxelize(points_ideal)
    blur_vox = voxelize(points_blurred)
    if not blur_vox:
        return float("nan")
    return float(len(blur_vox - ideal_vox)) / float(len(blur_vox))


# --------------------------------------------------------------------------
# main evaluation loop
# --------------------------------------------------------------------------
def evaluate_frame(pipeline, image_rgb, intrinsics, stride, mask_px, seed=0) -> dict:
    height, width = image_rgb.shape[:2]
    classes_small = pipeline.predict_classes(image_rgb)
    # Upsample the prediction to sensor resolution so borders line up with depth.
    classes = np.array(
        Image.fromarray(classes_small, mode="L").resize((width, height), Image.NEAREST)
    )

    ideal, blurry, valid = make_ideal_and_blurry(classes, intrinsics, seed=seed)

    true_border = class_border_mask(classes)
    inner_border = true_border

    # Reference cloud: the clean depth, unfiltered.
    pts_ideal, _ = depth_to_points(ideal, intrinsics, stride=stride, drop_ceiling=None)
    pts_blurry_raw, _ = depth_to_points(blurry, intrinsics, stride=stride, drop_ceiling=None)

    variants = {}

    # 1) Offroad-Nav: Sobel + fixed dilation
    sobel = dilate(sobel_edge_mask(blurry), mask_px)
    d_sobel = apply_mask(blurry, sobel)
    pts_sobel, _ = depth_to_points(d_sobel, intrinsics, stride=stride, drop_ceiling=None)

    # 2) repo code default: Canny + dilation
    canny = dilate(canny_edge_mask(blurry), mask_px)
    d_canny = apply_mask(blurry, canny)
    pts_canny, _ = depth_to_points(d_canny, intrinsics, stride=stride, drop_ceiling=None)

    # 3) Ours: only mask edges that are NOT semantic borders.
    #    Edges on a true class border are trustworthy (the scene really jumps
    #    there, and after back-projection those points land on the correct
    #    surface), so they are preserved.
    sem_edge = sobel_edge_mask(blurry)
    sem_only = sem_edge & (~dilate(true_border, 1))
    sem_only = dilate(sem_only, mask_px)
    d_sem = apply_mask(blurry, sem_only)
    pts_sem, _ = depth_to_points(d_sem, intrinsics, stride=stride, drop_ceiling=None)

    variants["blur_raw"] = (blurry, pts_blurry_raw)
    variants["sobel"] = (d_sobel, pts_sobel)
    variants["canny"] = (d_canny, pts_canny)
    variants["semantic"] = (d_sem, pts_sem)

    result = {
        "n_classes": int(len(np.unique(classes))),
        "border_pixels": int(true_border.sum()),
        "ideal": cloud_statistics(pts_ideal, intrinsics),
    }
    for name, (depth_used, pts) in variants.items():
        result[name] = {
            **cloud_statistics(pts, intrinsics),
            "phantom_rate_vs_ideal": phantom_rate(pts, pts_ideal),
            "border_retention": border_retention(depth_used, true_border),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Semantic vs blind edge masking")
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT_ROOT / "outputs" / "segmentation_baseline" / "best_model.pt")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "RUGD")
    parser.add_argument("--split", type=Path, default=None,
                        help="Defaults to <data-root>/val.txt")
    parser.add_argument("--navigation-config", type=Path,
                        default=PROJECT_ROOT / "configs" / "navigation_label_map.json")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--mask-px", type=int, default=5,
                        help="Dilation radius, matching the paper's 5-pixel rule")
    parser.add_argument("--hfov", type=float, default=90.0)
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    split_path = args.split or (args.data_root / "val.txt")
    sample_ids = [l.strip() for l in split_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        sample_ids = sample_ids[: args.limit]
    if not sample_ids:
        raise SystemExit(f"no samples in {split_path}")

    model, label_values, ckpt = load_model_from_checkpoint(args.checkpoint, device=args.device)
    nav_config = load_navigation_config(args.navigation_config)
    pipeline = SemanticCostPipeline(
        model=model,
        label_values=label_values,
        navigation_config=nav_config,
        device=args.device,
        image_size=int(ckpt.get("image_size", 512)),
    )

    records = []
    for idx, sample_id in enumerate(sample_ids, 1):
        img_path = args.data_root / "images" / sample_id
        if not img_path.exists():
            print(f"[skip] missing {img_path}")
            continue
        image = np.array(Image.open(img_path).convert("RGB"))
        height, width = image.shape[:2]
        intrinsics = PinholeIntrinsics.from_fov(width, height, args.hfov)

        try:
            rec = evaluate_frame(
                pipeline, image, intrinsics, args.stride, args.mask_px, seed=idx
            )
        except Exception as exc:
            print(f"[skip] {sample_id}: {type(exc).__name__}: {exc}")
            continue
        rec["sample"] = sample_id
        records.append(rec)
        print(
            f"[{idx}/{len(sample_ids)}] {sample_id} "
            f"border_px={rec['border_pixels']:6d} "
            f"blur_phantom={rec['blur_raw']['phantom_rate_vs_ideal']:.3f} "
            f"sobel_phantom={rec['sobel']['phantom_rate_vs_ideal']:.3f} "
            f"sem_phantom={rec['semantic']['phantom_rate_vs_ideal']:.3f}"
        )

    if not records:
        raise SystemExit("no frame could be evaluated")

    print("\n=== Aggregate over "
          f"{len(records)} frames (mask radius = {args.mask_px} px) ===")
    methods = ["blur_raw", "sobel", "canny", "semantic"]
    print(f"{'method':<10} {'points':>9} {'phantom':>9} {'border_keep':>12} {'z_p90':>8}")
    aggregate = {}
    for m in methods:
        phantoms = [r[m]["phantom_rate_vs_ideal"] for r in records]
        keep = [r[m]["border_retention"] for r in records]
        pts = [r[m]["n"] for r in records]
        zp90 = [r[m]["z_p90"] for r in records]
        phantoms = [v for v in phantoms if not np.isnan(v)]
        keep = [v for v in keep if not np.isnan(v)]
        aggregate[m] = {
            "points_mean": float(np.mean(pts)),
            "phantom_rate_mean": float(np.mean(phantoms)) if phantoms else float("nan"),
            "border_retention_mean": float(np.mean(keep)) if keep else float("nan"),
            "z_p90_mean": float(np.mean(zp90)),
        }
        a = aggregate[m]
        print(f"{m:<10} {a['points_mean']:9.0f} {a['phantom_rate_mean']:9.4f} "
              f"{a['border_retention_mean']:12.4f} {a['z_p90_mean']:8.2f}")

    sobel = aggregate["sobel"]
    sem = aggregate["semantic"]
    d_phantom = sem["phantom_rate_mean"] - sobel["phantom_rate_mean"]
    d_keep = sem["border_retention_mean"] - sobel["border_retention_mean"]
    print(
        f"\nsemantic - sobel:  phantom {d_phantom:+.4f}   border_retention {d_keep:+.4f}"
    )
    verdict = (
        "PROMISING: semantic masking keeps real borders while suppressing phantoms"
        if (d_keep > 0.05 and d_phantom <= 0.01)
        else "INCONCLUSIVE: semantic masking did not clearly beat blind masking"
    )
    print(verdict)

    payload = {
        "config": {
            "checkpoint": str(args.checkpoint),
            "split": str(split_path),
            "num_frames": len(records),
            "mask_px": args.mask_px,
            "stride": args.stride,
            "hfov": args.hfov,
        },
        "aggregate": aggregate,
        "delta_semantic_minus_sobel": {
            "phantom_rate": d_phantom,
            "border_retention": d_keep,
        },
        "verdict": verdict,
        "per_frame": records,
    }
    out_path = (args.save_dir or (PROJECT_ROOT / "outputs" / "edge_eval")) / "semantic_edge_masking.json"
    save_json(out_path, payload)
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
