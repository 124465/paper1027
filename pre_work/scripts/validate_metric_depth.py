"""Validate Depth-Anything-V2 *metric* models on RUGD off-road imagery.

Why this script exists
----------------------
Offroad-Nav (arXiv 2604.03096) recovers metric scale by rescaling a *relative*
depth model with sparse depth from VINS-Mono -- and admits that VINS-Mono does
not work in their own simulation, so they substitute ground-truth depth.

This project has neither camera extrinsics nor intrinsics for RUGD, so the
rescaling route is unavailable.  A metric foundation model needs no calibration
at all, which is why it is the candidate replacement.

The question this script answers: **is a metric model trained on Virtual KITTI 2
(urban, synthetic) able to produce sane metric depth on unstructured off-road
RUGD frames, or is it badly out of distribution?**

How it is judged
----------------
RUGD has no depth ground truth, so absolute accuracy cannot be measured.  What
*can* be measured, and what actually matters for navigation, is:

1. **Plausibility of the range** -- a road scene should be a few metres to a few
   tens of metres, not 0.2 m or 500 m.
2. **Ground-plane consistency** -- under a pinhole camera the ground depth along
   an image column must follow ``d(v) = h * f / (v - c_y)``, i.e. a straight
   line in *inverse* depth vs row.  Fitting that line and reporting the residual
   tells us whether the model respects scene geometry.
3. **Implied horizon** -- the fitted line's asymptote gives the horizon row.  It
   must land above the road region, otherwise the model has rejected gravity.
4. **Cross-scene stability** -- a model that only works on ``park`` scenes is not
   usable.

Usage
-----
    python scripts/validate_metric_depth.py --limit 40
    python scripts/validate_metric_depth.py --encoder vitb --scene-level
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import torch

DA_ROOT = PROJECT_ROOT / "third_party" / "Depth-Anything-V2" / "metric_depth"
if str(DA_ROOT) not in sys.path:
    sys.path.insert(0, str(DA_ROOT))

from utils.segmentation import save_json  # noqa: E402


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
}


def load_metric_model(encoder: str, max_depth: float, device: str):
    from depth_anything_v2.dpt import DepthAnythingV2

    ckpt = DA_ROOT / "checkpoints" / f"depth_anything_v2_metric_vkitti_{encoder}.pth"
    if not ckpt.exists():
        raise SystemExit(
            f"checkpoint missing: {ckpt}\n"
            f"download it with:\n"
            f"  curl -L -o {ckpt} "
            f"https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-"
            f"{'Small' if encoder == 'vits' else 'Base'}/resolve/main/"
            f"depth_anything_v2_metric_vkitti_{encoder}.pth"
        )

    model = DepthAnythingV2(**{**MODEL_CONFIGS[encoder], "max_depth": max_depth})
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval().to(device)
    return model


def ground_plane_fit(depth: np.ndarray, sky_cut_ratio: float = 0.45):
    """Fit ``1/d(v) = a*v + b`` over the lower part of the image.

    Under a pinhole camera looking at a horizontal plane, inverse depth is
    affine in the image row.  The root ``v0 = -b/a`` is the implied horizon row;
    ``R^2`` of the fit measures how "plane-like" the predicted ground is.

    Returns ``(a, b, r2, horizon_row)`` or ``None`` when the fit is degenerate.
    """
    height, width = depth.shape
    rows = np.arange(int(height * sky_cut_ratio), height)
    # Central band avoids the vehicle hood at the very bottom and side clutter.
    cols = np.arange(int(width * 0.25), int(width * 0.75))

    sub = depth[np.ix_(rows, cols)].astype(np.float64)
    valid = np.isfinite(sub) & (sub > 0.1)
    if valid.sum() < 200:
        return None

    inv = 1.0 / sub[valid]
    # Row index for every valid sample.
    rr = np.repeat(rows.astype(np.float64), len(cols)).reshape(len(rows), len(cols))[valid]

    a, b = np.polyfit(rr, inv, 1)
    pred = a * rr + b
    ss_res = float(np.sum((inv - pred) ** 2))
    ss_tot = float(np.sum((inv - inv.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    # 1/d = a*y + b  =>  the depth diverges at y0 = -b/a, i.e. the horizon row.
    horizon = float(-b / a) if abs(a) > 1e-12 else float("nan")
    return float(a), float(b), r2, horizon


def summarize_depth(depth: np.ndarray) -> dict:
    d = depth.astype(np.float64)
    valid = np.isfinite(d) & (d > 0)
    if not np.any(valid):
        return {"valid_ratio": 0.0}
    vals = d[valid]
    return {
        "valid_ratio": float(valid.mean()),
        "min": float(vals.min()),
        "p1": float(np.percentile(vals, 1)),
        "median": float(np.median(vals)),
        "p99": float(np.percentile(vals, 99)),
        "max": float(vals.max()),
    }


def compute_nyu_metrics(pred, gt):
    """Standard delta thresholds -- useful once Isaac depth is available."""
    thresh = np.maximum(pred / gt, gt / pred)
    return {
        "d1": float((thresh < 1.25).mean()),
        "d2": float((thresh < 1.25 ** 2).mean()),
        "d3": float((thresh < 1.25 ** 3).mean()),
        "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
    }


def parse_args():
    p = argparse.ArgumentParser(description="Validate metric depth on RUGD")
    p.add_argument("--encoder", choices=sorted(MODEL_CONFIGS), default="vits")
    p.add_argument("--max-depth", type=float, default=80.0,
                   help="80 for the outdoor (VKITTI) model, 20 for indoor")
    p.add_argument("--input-size", type=int, default=518)
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "RUGD")
    p.add_argument("--split", type=Path, default=None, help="defaults to val.txt")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--scene-level", action="store_true",
                   help="Sample evenly across scenes instead of the first N frames")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "outputs" / "metric_depth")
    return p.parse_args()


def collect_samples(args):
    split = args.split or (args.data_root / "val.txt")
    ids = [l.strip() for l in split.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not args.scene_level:
        return ids[: args.limit]

    by_scene = {}
    for sid in ids:
        by_scene.setdefault(sid.split("/")[0], []).append(sid)
    per = max(1, args.limit // max(len(by_scene), 1))
    out = []
    for scene in sorted(by_scene):
        out.extend(by_scene[scene][:per])
    return out[: args.limit]


def main():
    args = parse_args()
    samples = collect_samples(args)
    if not samples:
        raise SystemExit("no samples selected")

    print(f"[metric] encoder={args.encoder} max_depth={args.max_depth} device={args.device}")
    model = load_metric_model(args.encoder, args.max_depth, args.device)
    print(f"[metric] model loaded; evaluating {len(samples)} frames")

    records = []
    for i, sid in enumerate(samples, 1):
        path = args.data_root / "images" / sid
        img = cv2.imread(str(path))
        if img is None:
            print(f"[skip] {sid}")
            continue

        depth = model.infer_image(img, args.input_size)
        depth = np.asarray(depth, dtype=np.float32)

        st = summarize_depth(depth)
        fit = ground_plane_fit(depth)
        rec = {"sample": sid, **st}
        if fit is not None:
            a, b, r2, horizon = fit
            h = depth.shape[0]
            rec.update({
                "plane_r2": r2,
                "horizon_row": horizon,
                "horizon_ratio": horizon / h if np.isfinite(horizon) else float("nan"),
            })
        records.append(rec)

        if i <= 5 or i % 10 == 0:
            extra = (f" r2={rec.get('plane_r2', float('nan')):.3f} "
                     f"horizon={rec.get('horizon_ratio', float('nan')):.2f}") if fit else ""
            print(f"[{i}/{len(samples)}] {sid} med={st['median']:.1f}m "
                  f"p99={st['p99']:.1f}m valid={st['valid_ratio']:.2f}{extra}")

    if not records:
        raise SystemExit("all frames failed")

    med = np.array([r["median"] for r in records])
    p99 = np.array([r["p99"] for r in records])
    r2 = np.array([r.get("plane_r2", np.nan) for r in records])
    hor = np.array([r.get("horizon_ratio", np.nan) for r in records])

    agg = {
        "num_frames": len(records),
        "median_depth_mean": float(np.nanmean(med)),
        "median_depth_std": float(np.nanstd(med)),
        "p99_depth_mean": float(np.nanmean(p99)),
        "plane_r2_mean": float(np.nanmean(r2)),
        "plane_r2_median": float(np.nanmedian(r2)),
        "horizon_ratio_mean": float(np.nanmean(hor)),
        "horizon_ratio_std": float(np.nanstd(hor)),
    }

    print("\n=== Aggregate ===")
    for k, v in agg.items():
        print(f"  {k:24s} {v:.4f}" if isinstance(v, float) else f"  {k:24s} {v}")

    print("\n=== Interpretation ===")
    verdicts = []
    if 5.0 <= agg["median_depth_mean"] <= 40.0:
        verdicts.append(("OK", f"median depth {agg['median_depth_mean']:.1f} m is road-plausible"))
    else:
        verdicts.append(("BAD", f"median depth {agg['median_depth_mean']:.1f} m is implausible"))

    if agg["plane_r2_median"] >= 0.5:
        verdicts.append(("OK", f"ground plane fits with R^2={agg['plane_r2_median']:.2f}"))
    elif agg["plane_r2_median"] >= 0.2:
        verdicts.append(("WEAK", f"ground plane fit weak (R^2={agg['plane_r2_median']:.2f})"))
    else:
        verdicts.append(("BAD", f"ground plane fit fails (R^2={agg['plane_r2_median']:.2f})"))

    if 0.2 <= agg["horizon_ratio_mean"] <= 0.6:
        verdicts.append(("OK", f"implied horizon at {agg['horizon_ratio_mean']:.2f} of image height"))
    else:
        verdicts.append(("WARN", f"implied horizon at {agg['horizon_ratio_mean']:.2f} of image height"))

    for tag, msg in verdicts:
        print(f"  [{tag}] {msg}")

    n_bad = sum(1 for t, _ in verdicts if t == "BAD")
    agg["verdict"] = "USABLE" if n_bad == 0 else "NOT USABLE AS-IS"
    print(f"\n  => {agg['verdict']}")

    out = {
        "config": vars(args) | {"data_root": str(args.data_root), "split": str(args.split),
                                "save_dir": str(args.save_dir)},
        "aggregate": agg,
        "verdicts": verdicts,
        "per_frame": records,
    }
    save_path = args.save_dir / f"metric_{args.encoder}_rugd.json"
    save_json(save_path, out)
    print(f"\nsaved: {save_path}")


if __name__ == "__main__":
    main()
