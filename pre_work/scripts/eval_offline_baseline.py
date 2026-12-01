"""Full offline baseline for the semantic-cost configuration ("ours").

Establishes the C-configuration numbers *before* any Isaac Sim work, so the
closed-loop experiment has something to be compared against and so that a
regression in the semantic path is caught immediately.

Two variants are reported on purpose:

* ``gt``   -- cost built from the ground-truth annotation.  Upper bound; isolates
              the cost design from segmentation error.
* ``pred`` -- cost built from the model prediction.  The number a real system
              would deliver.

The gap between them is the "perception cost" and belongs in the thesis as a
per-class sensitivity analysis.

Metrics are the ones already used by the project (``evaluate_path.py``):
success, collision-free rate, path length and heading change.

Usage
-----
    python scripts/eval_offline_baseline.py --limit 200 --device cuda
    python scripts/eval_offline_baseline.py --limit 0        # full val split
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from navigation.cost_map import build_navigation_targets, load_mask
from navigation.decision_policy import decide_action
from navigation.label_mapping import build_navigation_lookups, load_navigation_config
from navigation.local_planner import plan_local_path
from nav_bridge.pipeline import load_model_from_checkpoint, SemanticCostPipeline
from utils.segmentation import save_json


def parse_args():
    p = argparse.ArgumentParser(description="Offline baseline for the semantic cost stack")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "RUGD")
    p.add_argument("--split", type=Path, default=None, help="defaults to val.txt")
    p.add_argument("--checkpoint", type=Path,
                   default=PROJECT_ROOT / "outputs" / "segmentation_baseline" / "best_model.pt")
    p.add_argument("--navigation-config", type=Path,
                   default=PROJECT_ROOT / "configs" / "navigation_label_map.json")
    p.add_argument("--limit", type=int, default=200, help="0 = whole split")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--obstacle-threshold", type=int, default=250)
    p.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "outputs" / "offline_baseline")
    return p.parse_args()


def path_metrics(cost_map, plan, obstacle_threshold: int) -> dict:
    """Collision / length / smoothness statistics for one planned path."""
    dense = np.array(plan["dense_path_points"], dtype=np.int32)
    if dense.size == 0:
        return {"collision_free": False, "collision_ratio": 1.0, "path_len": 0, "cost_mean": 0.0}

    ys = np.clip(dense[:, 0], 0, cost_map.shape[1] - 1)
    xs = np.clip(dense[:, 1], 0, cost_map.shape[0] - 1)
    costs = cost_map[xs, ys].astype(np.float32)

    collided = int((costs >= obstacle_threshold).sum())
    return {
        "collision_free": collided == 0,
        "collision_ratio": float(collided) / float(len(costs)),
        "path_len": int(len(dense)),
        "cost_mean": float(costs.mean()),
    }


def action_entropy(actions) -> float:
    if not actions:
        return 0.0
    vals, counts = np.unique(actions, return_counts=True)
    probs = counts / counts.sum()
    return float(-(probs * np.log(probs + 1e-12)).sum())


def run_variant(pipeline, samples, data_root, args, mode: str):
    """``mode`` is ``gt`` (annotation cost) or ``pred`` (model cost)."""
    config = load_navigation_config(args.navigation_config)
    label_values = [c for c in range(1, 25)]
    lookups = build_navigation_lookups(config, label_values=label_values)

    records = []
    t0 = time.time()
    for i, sid in enumerate(samples, 1):
        img_p = data_root / "images" / sid
        msk_p = data_root / "masks" / sid
        if not img_p.exists() or not msk_p.exists():
            continue

        if mode == "gt":
            raw = load_mask(msk_p)
        else:
            import cv2
            rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
            raw = pipeline.predict_classes(rgb)

        targets = build_navigation_targets(raw, lookups, config)
        cost = targets["cost"].astype(np.uint8)

        try:
            plan = plan_local_path(cost, obstacle_threshold=args.obstacle_threshold)
        except Exception as exc:
            records.append({"sample": sid, "ok": False, "reason": str(exc)[:80]})
            continue

        m = path_metrics(cost, plan, args.obstacle_threshold)
        action = decide_action(plan["path_points"])
        records.append({
            "sample": sid, "ok": True, "action": action["action"],
            "heading_deg": float(action["heading_deg"]), **m,
        })

        if i % 50 == 0:
            print(f"    [{mode}] {i}/{len(samples)} ({time.time()-t0:.0f}s)")

    return records


def summarize(records) -> dict:
    ok = [r for r in records if r.get("ok")]
    if not ok:
        return {"num": 0, "success_rate": 0.0}
    return {
        "num": len(records),
        "num_planned": len(ok),
        "success_rate": len(ok) / len(records),
        "collision_free_rate": float(np.mean([r["collision_free"] for r in ok])),
        "collision_ratio_mean": float(np.mean([r["collision_ratio"] for r in ok])),
        "path_len_mean": float(np.mean([r["path_len"] for r in ok])),
        "cost_mean": float(np.mean([r["cost_mean"] for r in ok])),
        "action_entropy": action_entropy([r["action"] for r in ok]),
        "action_counts": {a: sum(1 for r in ok if r["action"] == a)
                          for a in sorted({r["action"] for r in ok})},
    }


def main():
    args = parse_args()
    split = args.split or (args.data_root / "val.txt")
    samples = [l.strip() for l in split.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        samples = samples[: args.limit]
    if not samples:
        raise SystemExit("empty split")

    print(f"[baseline] {len(samples)} frames from {split.name}")


    model, label_values, ckpt = load_model_from_checkpoint(args.checkpoint, device=args.device)
    config = load_navigation_config(args.navigation_config)
    pipeline = SemanticCostPipeline(
        model=model, label_values=label_values, navigation_config=config,
        device=args.device, image_size=int(ckpt.get("image_size", 512)),
    )

    print("[baseline] running variant: gt (upper bound)")
    gt_records = run_variant(None, samples, args.data_root, args, mode="gt")

    print("[baseline] running variant: pred (model output)")
    pred_records = run_variant(pipeline, samples, args.data_root, args, mode="pred")

    gt_sum = summarize(gt_records)
    pred_sum = summarize(pred_records)

    print("\n=== Offline baseline (semantic cost stack) ===")
    keys = ["num", "num_planned", "success_rate", "collision_free_rate",
            "collision_ratio_mean", "path_len_mean", "cost_mean", "action_entropy"]
    print(f"{'metric':<24} {'GT cost':>12} {'Pred cost':>12} {'delta':>10}")
    for k in keys:
        a, b = gt_sum.get(k, 0), pred_sum.get(k, 0)
        print(f"{k:<24} {a:12.4f} {b:12.4f} {b-a:10.4f}")
    print(f"{'action_counts':<24} {str(gt_sum.get('action_counts')):>12} {str(pred_sum.get('action_counts')):>12}")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.save_dir / "offline_baseline.json", {
        "config": {
            "split": str(split), "num_frames": len(samples),
            "checkpoint": str(args.checkpoint),
            "navigation_config": str(args.navigation_config),
            "obstacle_threshold": args.obstacle_threshold,
        },
        "gt": gt_sum,
        "pred": pred_sum,
        "per_frame": {"gt": gt_records, "pred": pred_records},
    })
    print(f"\nsaved: {args.save_dir / 'offline_baseline.json'}")


if __name__ == "__main__":
    main()
