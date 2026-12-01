"""Is semantic class enough to predict terrain ruggedness?

Motivation
----------
Offroad-Nav (arXiv 2604.03096) turns perception into a costmap with a single
**30 cm height threshold**, so every piece of terrain below that threshold is
equally drivable regardless of what it is made of.  Their own results show the
weakness: the monocular configuration drops to SR 0.10 on the "hard" scene, and
the authors note grass is the hardest case for monocular depth.

The hypothesis tested here is narrower and checkable without any calibration:

    **For a fixed semantic class, the local terrain roughness measured from
    *relative* depth is consistent, and differs systematically between classes
    (mulch < grass < gravel).  Therefore cost should depend on (class,
    roughness) rather than on class alone.**

Why relative depth is enough
----------------------------
Roughness is a *shape* statistic.  Relative depth ``d`` and any globally scaled
``k*d`` have proportional gradients, so a roughness index built from gradients
is invariant to the unknown metric scale -- which is exactly the quantity this
project cannot recover (no extrinsics, no intrinsics, no calibration).

The one correction that *is* required is perspective.  A relative-depth map has a
strong global trend (near at the bottom of the image, far at the top), and a raw
gradient measures that trend rather than the terrain.  Dividing by the row-wise
median removes it, as verified in the exploratory pass.

Usage
-----
    python scripts/validate_terrain_roughness.py --limit 60 --scene-level
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DA_ROOT = PROJECT_ROOT / "third_party" / "Depth-Anything-V2"
if str(DA_ROOT) not in sys.path:
    sys.path.insert(0, str(DA_ROOT))

import cv2
import torch

from navigation.rugd_labels import RUGD_CLASS_NAMES, load_annotation
from utils.segmentation import save_json

# Terrain classes that plausibly differ in roughness but all end up "drivable"
# under a pure height threshold.
TERRAIN_CLASSES = {
    2: "sand",
    3: "grass",
    10: "asphalt",
    11: "gravel",
    13: "mulch",
    23: "concrete",
}
NON_TERRAIN = {4: "tree", 7: "sky", 12: "building"}  # sanity controls


def load_relative_model(device: str):
    from depth_anything_v2.dpt import DepthAnythingV2

    ckpt = DA_ROOT / "checkpoints" / "depth_anything_v2_vits.pth"
    if not ckpt.exists():
        raise SystemExit(f"missing checkpoint: {ckpt}")
    model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval().to(device)
    return model


def detrend(depth: np.ndarray, band: float = 0.5) -> np.ndarray:
    """Remove the global perspective trend by dividing out the row-wise median.

    Only the central band of each row contributes to the median so that side
    clutter (trees, walls) does not bias the reference.
    """
    height, width = depth.shape
    lo = int(width * (0.5 - band / 2))
    hi = int(width * (0.5 + band / 2))
    rows = np.median(depth[:, lo:hi], axis=1).reshape(-1, 1)
    rows = np.maximum(rows, 1e-3)
    return depth / rows


def roughness_map(depth: np.ndarray, detrended: np.ndarray, blur: int = 5) -> np.ndarray:
    """Local roughness = Sobel magnitude of the detrended log-depth.

    Working in log space makes the statistic scale-invariant in the strong
    sense: ``log(k*d) = log k + log d``, so a global scale factor disappears
    from the gradient entirely.
    """
    logd = np.log(np.maximum(detrended, 1e-6)).astype(np.float32)
    if blur > 1:
        logd = cv2.GaussianBlur(logd, (blur, blur), 0)
    gx = cv2.Sobel(logd, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(logd, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def class_roughness_stats(mask: np.ndarray, rough: np.ndarray, classes, min_px: int = 2000) -> dict:
    out = {}
    for cid, name in classes.items():
        sel = mask == cid
        n = int(sel.sum())
        if n < min_px:
            continue
        vals = rough[sel]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        out[name] = {
            "pixels": n,
            "median": float(np.median(vals)),
            "mean": float(np.mean(vals)),
            "p75": float(np.percentile(vals, 75)),
            "p90": float(np.percentile(vals, 90)),
        }
    return out


def collect_samples(args):
    split = args.split or (args.data_root / "val.txt")
    ids = [l.strip() for l in split.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not args.scene_level:
        return ids[: args.limit]
    by_scene = defaultdict(list)
    for sid in ids:
        by_scene[sid.split("/")[0]].append(sid)
    per = max(1, args.limit // max(len(by_scene), 1))
    out = []
    for scene in sorted(by_scene):
        out.extend(by_scene[scene][:per])
    return out[: args.limit]


def parse_args():
    p = argparse.ArgumentParser(description="Terrain roughness consistency per semantic class")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "RUGD")
    p.add_argument("--split", type=Path, default=None)
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--scene-level", action="store_true")
    p.add_argument("--input-size", type=int, default=518)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "outputs" / "terrain_roughness")
    return p.parse_args()


def main():
    args = parse_args()
    samples = collect_samples(args)
    if not samples:
        raise SystemExit("no samples")

    print(f"[rough] loading relative DA-V2 on {args.device}")
    model = load_relative_model(args.device)
    print(f"[rough] {len(samples)} frames")

    terrain_samples = defaultdict(list)   # class -> list of per-frame medians
    control_samples = defaultdict(list)
    records = []

    for i, sid in enumerate(samples, 1):
        img_p = args.data_root / "images" / sid
        msk_p = args.data_root / "masks" / sid
        if not img_p.exists() or not msk_p.exists():
            continue
        img = cv2.imread(str(img_p))
        depth = model.infer_image(img, args.input_size).astype(np.float32)
        mask = load_annotation(msk_p)

        dt = detrend(depth)
        rough = roughness_map(depth, dt)

        terr = class_roughness_stats(mask, rough, TERRAIN_CLASSES)
        ctrl = class_roughness_stats(mask, rough, NON_TERRAIN)
        for name, st in terr.items():
            terrain_samples[name].append(st["median"])
        for name, st in ctrl.items():
            control_samples[name].append(st["median"])

        records.append({"sample": sid, "terrain": terr, "control": ctrl})
        if i <= 4 or i % 15 == 0:
            top = sorted(terr.items(), key=lambda kv: kv[1]["median"])
            desc = " ".join(f"{k}={v['median']:.3f}" for k, v in top[:3])
            print(f"[{i}/{len(samples)}] {sid}: {desc}")

    print("\n=== Per-class roughness (median of per-frame medians) ===")
    print(f"{'class':<12} {'frames':>7} {'median':>8} {'IQR':>8} {'CV':>7}")
    summary = {}
    for name in sorted(terrain_samples, key=lambda n: np.median(terrain_samples[n])):
        vals = np.array(terrain_samples[name])
        q1, q3 = np.percentile(vals, [25, 75])
        cv = float(vals.std() / max(vals.mean(), 1e-9))
        summary[name] = {
            "num_frames": int(vals.size),
            "median": float(np.median(vals)),
            "iqr": float(q3 - q1),
            "cv": cv,
        }
        print(f"{name:<12} {vals.size:7d} {np.median(vals):8.4f} {q3-q1:8.4f} {cv:7.3f}")

    print("\n=== Controls (should be clearly higher / not terrain) ===")
    for name in sorted(control_samples, key=lambda n: np.median(control_samples[n])):
        vals = np.array(control_samples[name])
        print(f"{name:<12} {vals.size:7d} {np.median(vals):8.4f}")

    # ---- hypothesis checks -------------------------------------------------
    print("\n=== Hypothesis checks ===")
    verdicts = []

    order = sorted(summary, key=lambda n: summary[n]["median"])
    print(f"  ordering by roughness: {' < '.join(order)}")

    if len(order) >= 2:
        spread = summary[order[-1]]["median"] / max(summary[order[0]]["median"], 1e-9)
        if spread >= 1.5:
            verdicts.append(("OK", f"classes separate by {spread:.1f}x in roughness"))
        else:
            verdicts.append(("BAD", f"classes barely separate ({spread:.2f}x)"))

    # Within-class reproducibility: CV across scenes should be low.
    cvs = {n: summary[n]["cv"] for n in summary}
    worst = max(cvs, key=cvs.get)
    if cvs[worst] <= 0.6:
        verdicts.append(("OK", f"within-class CV <= 0.6 (worst {worst}={cvs[worst]:.2f})"))
    else:
        verdicts.append(("WEAK", f"within-class CV high (worst {worst}={cvs[worst]:.2f})"))

    # Controls must be rougher than the terrain classes.
    if control_samples:
        ctrl_med = float(np.median([np.median(v) for v in control_samples.values()]))
        terr_med = float(np.median([summary[n]["median"] for n in summary]))
        if ctrl_med > terr_med:
            verdicts.append(("OK", f"non-terrain controls rougher ({ctrl_med:.3f} vs {terr_med:.3f})"))
        else:
            verdicts.append(("WARN", f"controls not clearly rougher ({ctrl_med:.3f} vs {terr_med:.3f})"))

    for tag, msg in verdicts:
        print(f"  [{tag}] {msg}")

    n_bad = sum(1 for t, _ in verdicts if t == "BAD")
    result = "SUPPORTED" if n_bad == 0 else "NOT SUPPORTED"
    print(f"\n  => hypothesis {result}")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.save_dir / "terrain_roughness.json", {
        "config": {"num_frames": len(records), "limit": args.limit,
                   "scene_level": args.scene_level, "input_size": args.input_size},
        "terrain_summary": summary,
        "control_summary": {
            n: {"num_frames": len(v), "median": float(np.median(v))}
            for n, v in control_samples.items()
        },
        "ordering": order,
        "verdicts": verdicts,
        "result": result,
        "per_frame": records,
    })
    print(f"saved: {args.save_dir / 'terrain_roughness.json'}")


if __name__ == "__main__":
    main()
