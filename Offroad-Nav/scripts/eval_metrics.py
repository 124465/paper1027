#!/usr/bin/env python3
"""Evaluate navigation performance metrics from trajectory CSVs.

Metrics (matching the paper's definitions):
  - SR  (Success Rate): fraction of runs ending within 2 m of the goal
  - SPL (Success weighted by Path Length): SR * (shortest_dist / actual_dist)
  - DR  (Distance Ratio): actual_path_length / straight_line_distance
  - Final position error (m)
  - Path length (m)
  - Run time (s, estimated from trajectory point count at ~60 Hz)

Usage:
  python3 scripts/eval_metrics.py --runs-root nav_runs --out figs/metrics.json
"""
import argparse
import glob
import json
import os
import numpy as np

GOALS = {10: (10.73, -6.22), 20: (20.48, 13.22), 30: (30.95, -13.47)}
ENVS = ["easy", "medium", "hard"]
SUCCESS_THRESHOLD = 2.0  # metres, per paper
ODOM_HZ = 60.0  # /imu/odometry publish rate


def load_csv(path):
    xs, ys = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a = line.replace(";", ",").split(",")
            xs.append(float(a[0]))
            ys.append(float(a[1]))
    return np.asarray(xs), np.asarray(ys)


def path_length(xs, ys):
    if len(xs) < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))


def evaluate():
    results = {}
    for env in ENVS:
        env_data = {}
        for g in [10, 20, 30]:
            gx, gy = GOALS[g]
            straight = float(np.hypot(gx, gy))  # shortest path from (0,0) to goal
            fs = sorted(glob.glob(os.path.join(args.runs_root, f"{env}_g{g}", "*.csv")))
            runs = []
            for f in fs:
                xs, ys = load_csv(f)
                if len(xs) < 2:
                    continue
                end_x, end_y = xs[-1], ys[-1]
                err = float(np.hypot(end_x - gx, end_y - gy))
                plen = path_length(xs, ys)
                success = err <= SUCCESS_THRESHOLD
                spl = (straight / plen) if success and plen > 0 else 0.0
                # DR (paper Eq. 4): maximum progress towards the goal, 1.0 = reached.
                d_min = float(np.min(np.hypot(xs - gx, ys - gy)))
                dr = (straight - d_min) / straight if straight > 0 else 0.0
                duration = len(xs) / ODOM_HZ
                runs.append({
                    "file": os.path.basename(f),
                    "success": success,
                    "final_error_m": round(err, 3),
                    "path_length_m": round(plen, 2),
                    "straight_dist_m": round(straight, 2),
                    "spl": round(spl, 4),
                    "dr": round(dr, 3),
                    "duration_s": round(duration, 1),
                })
            n = len(runs)
            if n == 0:
                continue
            successes = sum(r["success"] for r in runs)
            env_data[g] = {
                "n_runs": n,
                "n_success": successes,
                "SR": round(successes / n, 3),
                "SPL": round(sum(r["spl"] for r in runs) / n, 4),
                "DR_mean": round(sum(r["dr"] for r in runs) / n, 3),
                "DR_std": round(np.std([r["dr"] for r in runs]), 3),
                "final_error_mean_m": round(np.mean([r["final_error_m"] for r in runs]), 3),
                "final_error_std_m": round(np.std([r["final_error_m"] for r in runs]), 3),
                "path_length_mean_m": round(np.mean([r["path_length_m"] for r in runs]), 2),
                "path_length_std_m": round(np.std([r["path_length_m"] for r in runs]), 2),
                "duration_mean_s": round(np.mean([r["duration_s"] for r in runs]), 1),
                "runs": runs,
            }
        # aggregate across all goals
        all_runs = []
        for g_data in env_data.values():
            all_runs.extend(g_data["runs"])
        n_all = len(all_runs)
        if n_all > 0:
            env_data["aggregate"] = {
                "n_runs": n_all,
                "n_success": sum(r["success"] for r in all_runs),
                "SR": round(sum(r["success"] for r in all_runs) / n_all, 3),
                "SPL": round(sum(r["spl"] for r in all_runs) / n_all, 4),
                "final_error_mean_m": round(np.mean([r["final_error_m"] for r in all_runs]), 3),
                "path_length_mean_m": round(np.mean([r["path_length_m"] for r in all_runs]), 2),
            }
        results[env] = env_data
    return results


def print_table(results):
    print(f"\n{'='*90}")
    print(f"{'Env':<8} {'Goal':<6} {'N':>3} {'SR':>6} {'SPL':>7} {'DR':>6} {'Err(m)':>8} {'Path(m)':>9} {'Time(s)':>8}")
    print(f"{'-'*90}")
    for env in ENVS:
        if env not in results:
            continue
        for g in [10, 20, 30]:
            d = results[env].get(g)
            if not d:
                continue
            print(f"{env:<8} {g:>4}m {d['n_runs']:>3} {d['SR']:>6.1%} {d['SPL']:>7.3f} "
                  f"{d['DR_mean']:>6.2f} {d['final_error_mean_m']:>8.2f} "
                  f"{d['path_length_mean_m']:>9.1f} {d['duration_mean_s']:>8.0f}")
        agg = results[env].get("aggregate")
        if agg:
            print(f"{env:<8} {'ALL':>4}  {agg['n_runs']:>3} {agg['SR']:>6.1%} {agg['SPL']:>7.3f} "
                  f"{'':>6} {agg['final_error_mean_m']:>8.2f} {agg['path_length_mean_m']:>9.1f} {'':>8}")
        print()
    print(f"{'='*90}")
    print(f"Success threshold: {SUCCESS_THRESHOLD} m   |   Odom rate: {ODOM_HZ} Hz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="nav_runs")
    ap.add_argument("--out", default="figs/metrics.json")
    args = ap.parse_args()

    results = evaluate()
    print_table(results)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {args.out}")
