#!/usr/bin/env python3
"""Render a Fig.4-style trajectory figure: top-view basemaps + navigation runs.

Layout matches the paper's Fig. 4: one panel per environment (easy / medium /
hard), each panel is the environment seen from above with the autonomous
trajectories drawn on top.

Style:
  * top-view environment image as background (from capture_topview.py)
  * one solid line per autonomous run
  * start point at (0, 0)
  * goal stars coloured by distance: 10 m = orange, 20 m = blue, 30 m = green

Run CSVs are found either in ``<runs-root>/<env>_g<dist>/`` (organisation used by
the batch runs) or directly in ``<runs-root>/`` (then ``--default-goal`` applies).
Each CSV starts with a ``# Run N`` comment line followed by ``x,y`` rows in
world/map metres.
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GOALS = {10: (10.73, -6.22), 20: (20.48, 13.22), 30: (30.95, -13.47)}
GOAL_COLORS = {10: "orange", 20: "blue", 30: "green"}
ENV_TITLES = {"easy": "Easy", "medium": "Medium", "hard": "Hard"}


def load_meta(topview_dir, env):
    with open(os.path.join(topview_dir, f"{env}_meta.json")) as f:
        return json.load(f)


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


def discover_runs(runs_root, env, default_goal=None):
    """Return [(goal_dist, csv_path), ...] for one environment."""
    found = []
    for d in sorted(glob.glob(os.path.join(runs_root, f"{env}_g*"))):
        tail = os.path.basename(d).split("_g")[-1]
        if not tail.isdigit():
            continue
        g = int(tail)
        for f in sorted(glob.glob(os.path.join(d, f"*{env}*_run*.csv"))):
            found.append((g, f))
    if not found:
        for f in sorted(glob.glob(os.path.join(runs_root, f"*{env}*_run*.csv"))):
            if default_goal is None:
                raise SystemExit(
                    f"found {f} but no goal distance; pass --default-goal")
            found.append((default_goal, f))
    return found


def panel_extent(topview_dir, env):
    meta = load_meta(topview_dir, env)
    cx, cy = meta["center"]
    S = float(meta["size"])
    return [cx - S / 2.0, cx + S / 2.0, cy - S / 2.0, cy + S / 2.0]


def plot_panel(ax, env, topview_dir, runs, xlim, ylim, show_ylab):
    meta = load_meta(topview_dir, env)
    bg = np.asarray(Image.open(os.path.join(topview_dir, meta["bg_image"])).convert("RGB"))
    extent = panel_extent(topview_dir, env)
    ax.imshow(bg, extent=extent, origin="upper", zorder=0)

    # Trajectories are in map frame (spawn = origin, rotated 90° CW from world).
    # Transform: world_x = spawn_x + map_y, world_y = spawn_y - map_x
    sx, sy = meta.get("spawn_world", [0.0, 0.0])

    for g, path in runs:
        xs, ys = load_csv(path)
        wx = sx + ys   # map y -> world x
        wy = sy - xs   # map -x -> world y
        ax.plot(wx, wy, "-", color=GOAL_COLORS[g], lw=1.0, alpha=0.7, zorder=3)

    ax.plot([sx], [sy], marker="o", color="black", ms=7,
            markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    for g, (gx, gy) in GOALS.items():
        ax.plot([sx + gy], [sy - gx], marker="*", color=GOAL_COLORS[g], ms=17,
                markeredgecolor="black", markeredgewidth=0.6, zorder=6)

    ax.set_xlim(*(xlim if xlim else extent[:2]))
    ax.set_ylim(*(ylim if ylim else extent[2:]))
    ax.set_aspect("equal")
    ax.set_title(ENV_TITLES.get(env, env), fontsize=13)
    ax.set_xlabel("x [m]" if show_ylab else "")
    if show_ylab:
        ax.set_ylabel("y [m]")
    ax.tick_params(labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--topview-dir", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--default-goal", type=int, default=None,
                    help="goal distance for CSVs found directly in runs-root")
    ap.add_argument("--xlim", default=None,
                    help="xmin,xmax override; default = full basemap extent per panel")
    ap.add_argument("--ylim", default=None,
                    help="ymin,ymax override; default = full basemap extent per panel")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    xlim = [float(v) for v in args.xlim.split(",")] if args.xlim else None
    ylim = [float(v) for v in args.ylim.split(",")] if args.ylim else None

    envs = args.envs
    e0 = panel_extent(args.topview_dir, envs[0])
    x0, x1 = xlim if xlim else e0[:2]
    y0, y1 = ylim if ylim else e0[2:]
    fig, axes = plt.subplots(1, len(envs),
                             figsize=(5.2 * len(envs), 5.2 * (y1 - y0) / (x1 - x0) + 1.1))
    if len(envs) == 1:
        axes = [axes]

    for ax, env in zip(axes, envs):
        runs = discover_runs(args.runs_root, env, args.default_goal)
        plot_panel(ax, env, args.topview_dir, runs, xlim, ylim, show_ylab=(ax is axes[0]))

    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi)
    print("saved", args.out)


if __name__ == "__main__":
    main()
