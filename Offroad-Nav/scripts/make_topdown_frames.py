#!/usr/bin/env python3
"""Generate top-down map frames for a navigation run.

For each logged pose (map-frame x,y) we draw the robot as a marker on top of the
static top-view map background (from capture_topview.py), so the resulting image
sequence shows how the robot moves over the whole map. This avoids rendering a
second camera inside Isaac Sim (which slowed the simulation ~3.5x).

Frame <-> pose synchronisation is 1:1: record_video.py writes one pose row per
saved camera frame.

Usage:
  make_topdown_frames.py --env easy --topview-dir topviews_fig4 \
      --poses /tmp/video_frames/poses.csv --out /tmp/topdown_frames
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw

# map frame -> world frame (spawn = map origin, rotated 90 deg CW)
#   world_x = spawn_x + map_y ; world_y = spawn_y - map_x
GOALS = {10: (10.73, -6.22), 20: (20.48, 13.22), 30: (30.95, -13.47)}
GOAL_COLORS = {10: (255, 165, 0), 20: (30, 90, 255), 30: (0, 170, 0)}


def load_png_res(path):
    return Image.open(path).size[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--topview-dir", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--marker-radius-m", type=float, default=1.8,
                    help="robot marker radius in metres")
    ap.add_argument("--res", type=int, default=1024,
                    help="output square resolution (basemap is downscaled to this)")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.topview_dir, f"{args.env}_meta.json")))
    cx, cy = meta["center"]
    S = float(meta["size"])
    sx, sy = meta.get("spawn_world", [0.0, 0.0])
    bg_path = os.path.join(args.topview_dir, meta["bg_image"])
    bg = Image.open(bg_path).convert("RGB")
    if bg.size[0] != args.res:
        bg = bg.resize((args.res, args.res), Image.LANCZOS)
    res = args.res

    def to_px(mx, my):
        wx = sx + my
        wy = sy - mx
        px = (wx - cx) / S * res + res / 2.0
        py = res / 2.0 - (wy - cy) / S * res
        return px, py

    poses = []
    with open(args.poses) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a = line.split(",")
            poses.append((float(a[1]), float(a[2])))

    os.makedirs(args.out, exist_ok=True)
    r_px = max(4, int(args.marker_radius_m / S * res))

    # world positions of the goals (for drawing goal stars)
    goal_px = {g: to_px(gx, gy) for g, (gx, gy) in GOALS.items()}

    trail = []
    for i, (mx, my) in enumerate(poses):
        img = bg.copy()
        d = ImageDraw.Draw(img, "RGBA")

        # goal stars
        for g, (px, py) in goal_px.items():
            c = GOAL_COLORS[g]
            d.ellipse([px - 8, py - 8, px + 8, py + 8], fill=c + (200,))

        # start marker
        spx, spy = to_px(0.0, 0.0)
        d.ellipse([spx - 6, spy - 6, spx + 6, spy + 6], fill=(0, 0, 0, 220))

        # trajectory trail
        trail.append(to_px(mx, my))
        if len(trail) > 1:
            d.line(trail, fill=(30, 120, 255, 230), width=max(2, r_px // 3))

        # current robot marker
        px, py = trail[-1]
        d.ellipse([px - r_px, py - r_px, px + r_px, py + r_px],
                  fill=(255, 0, 0, 255), outline=(255, 255, 255, 255),
                  width=2)

        img.save(os.path.join(args.out, f"frame_{i:06d}.png"), compress_level=1)

    print(f"[topdown] generated {len(poses)} frames -> {args.out} (res={res})")


if __name__ == "__main__":
    main()
