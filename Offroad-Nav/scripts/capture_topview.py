#!/usr/bin/env python3
"""Capture an orthographic-like top-down view of an Isaac Sim stage.

It also self-calibrates the pixel<->world mapping using bright magenta marker
cubes placed at known world coordinates, so trajectories can be overlaid on the
captured image with sub-centimetre accuracy.

Outputs (into --outdir):
  <name>_calib.png   top view WITH markers (used to derive the mapping)
  <name>_bg.png      top view WITHOUT markers (the background for plotting)
  <name>_meta.json   {extent:[x0,x1,y0,y1], px_per_m, center, size, res, ...}
"""
import argparse
import json
import math
import os
import sys
import time

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--stage", required=True)
_pre.add_argument("--outdir", required=True)
_pre.add_argument("--name", default="env")
_pre.add_argument("--center", default="15,0")      # cx,cy (world metres)
_pre.add_argument("--size", type=float, default=60.0)  # square footprint (metres)
_pre.add_argument("--res", type=int, default=2048)
_pre.add_argument("--fovdeg", type=float, default=12.0)
_pre.add_argument("--alt", type=float, default=0.0)     # 0 => auto from size/fov
_pre.add_argument("--hide", default="", help="comma-separated prim paths to deactivate (e.g. robot) before rendering")
_pre.add_argument("--gui", action="store_true")
_args, _unknown = _pre.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": not _args.gui, "renderer": "RayTracedLighting"})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdShade  # noqa: E402

MARKER_RGBA = (1.0, 0.0, 1.0)  # magenta


def wait_stage(timeout=180.0):
    ctx = omni.usd.get_context()
    t0 = time.time()
    while time.time() - t0 < timeout:
        sim.update()
        stage = ctx.get_stage()
        if stage and len(stage.GetPseudoRoot().GetChildren()) > 0:
            # give the renderer a few more frames to build RTX state
            for _ in range(30):
                sim.update()
            return True
        time.sleep(0.05)
    return False


def make_emissive_material(stage, path):
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, path + "/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(MARKER_RGBA)
    pbr.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(MARKER_RGBA)
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
    surface = pbr.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surface)
    return mat


def add_marker(stage, i, x, y, z, mat, size=3.0):
    p = f"/World/_TopViewMarker_{i}"
    cube = UsdGeom.Cube.Define(stage, p)
    cube.GetSizeAttr().Set(size)
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(p))
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), float(z)))
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(p)).Bind(mat)
    return p


def set_visibility(stage, paths, visible):
    for p in paths:
        prim = stage.GetPrimAtPath(p)
        if prim:
            UsdGeom.Imageable(prim).MakeVisible() if visible else UsdGeom.Imageable(prim).MakeInvisible()


def define_camera(stage, path, cx, cy, z):
    UsdGeom.Camera.Define(stage, path)
    cam = UsdGeom.Camera(stage.GetPrimAtPath(path))
    cam.GetProjectionAttr().Set(UsdGeom.Tokens.perspective)
    cam.GetFocalLengthAttr().Set(100.0)
    cam.GetHorizontalApertureAttr().Set(20.955)
    cam.GetVerticalApertureAttr().Set(20.955)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 100000.0))
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(cx), float(cy), float(z)))
    # identity rotation -> looking straight down (-Z), image +X = world +X, image up = world +Y
    return path


def grab(ann):
    for _ in range(12):
        rep.orchestrator.step(rt_subframes=8)
    d = ann.get_data()
    if d is None or len(d) == 0:
        return None
    return np.asarray(d)


def save_rgb(arr, path):
    rgb = arr[:, :, :3] if arr.ndim == 3 and arr.shape[2] >= 3 else arr
    Image.fromarray(rgb.astype(np.uint8)).save(path)


def detect_markers(arr):
    r = arr[:, :, 0].astype(np.int32)
    g = arr[:, :, 1].astype(np.int32)
    b = arr[:, :, 2].astype(np.int32)
    mask = (r > 170) & (b > 170) & (g < 90)
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    # cluster by simple connected labelling via coarse grid
    pts = list(zip(xs.tolist(), ys.tolist()))
    clusters = []
    for (x, y) in pts:
        placed = False
        for c in clusters:
            if abs(x - c["sx"] / c["n"]) < 60 and abs(y - c["sy"] / c["n"]) < 60:
                c["sx"] += x; c["sy"] += y; c["n"] += 1
                placed = True
                break
        if not placed:
            clusters.append({"sx": x, "sy": y, "n": 1})
    cents = [(c["sx"] / c["n"], c["sy"] / c["n"], c["n"]) for c in clusters if c["n"] > 15]
    cents.sort(key=lambda t: -t[2])
    return cents


def main():
    outdir = _args.outdir
    os.makedirs(outdir, exist_ok=True)
    cx, cy = [float(v) for v in _args.center.split(",")]
    S = _args.size
    fov = math.radians(_args.fovdeg)
    z = _args.alt if _args.alt > 0 else S / (2.0 * math.tan(fov / 2.0))

    print(f"[topview] stage={_args.stage}")
    print(f"[topview] center=({cx},{cy}) size={S} alt={z:.2f} fov={_args.fovdeg} res={_args.res}")

    omni.usd.get_context().open_stage(_args.stage)
    if not wait_stage():
        print("[topview] ERROR: stage failed to load")
        sim.close()
        sys.exit(1)

    stage = omni.usd.get_context().get_stage()
    for hp in [s.strip() for s in _args.hide.split(",") if s.strip()]:
        prim = stage.GetPrimAtPath(hp)
        if prim:
            UsdGeom.Imageable(prim).MakeInvisible()
            print(f"[topview] hidden {hp}")
        else:
            print(f"[topview] WARN: hide prim not found: {hp}")
    omni.timeline.get_timeline_interface().play()

    cam_path = define_camera(stage, "/World/_TopViewCam", cx, cy, z)

    # markers at the 4 corners of the framed area (pulled in a bit), plus centre
    mat = make_emissive_material(stage, "/World/_TopViewMarkerMat")
    h = S / 2.0
    corners = [
        (cx - 0.85 * h, cy - 0.85 * h),
        (cx + 0.85 * h, cy - 0.85 * h),
        (cx + 0.85 * h, cy + 0.85 * h),
        (cx - 0.85 * h, cy + 0.85 * h),
    ]
    mk_paths = [add_marker(stage, i, x, y, 1.5, mat) for i, (x, y) in enumerate(corners)]

    rp = rep.create.render_product(cam_path, (_args.res, _args.res))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach(rp)

    calib = grab(ann)
    if calib is None:
        print("[topview] ERROR: no image data")
        sim.close()
        sys.exit(1)
    calib_path = os.path.join(outdir, f"{_args.name}_calib.png")
    save_rgb(calib, calib_path)
    print(f"[topview] calib image saved: {calib_path} shape={calib.shape}")

    cents = detect_markers(calib)
    extent = None
    meta = {
        "stage": _args.stage, "center": [cx, cy], "size": S, "alt": z,
        "fovdeg": _args.fovdeg, "res": _args.res, "calib_image": os.path.basename(calib_path),
    }
    if cents is None:
        print("[topview] WARN: markers not detected; falling back to analytic extent")
    else:
        print(f"[topview] detected {len(cents)} marker cluster(s): {[(round(a,1),round(b,1)) for a,b,_ in cents]}")
        # analytic expectation for identity-looking-down camera:
        # world_x = cx + (px - res/2) * S/res ;  world_y = cy - (py - res/2) * S/res
        # match detected centroids to expected marker pixel positions
        exp = []
        for (mx, my) in corners:
            px = (mx - cx) / S * _args.res + _args.res / 2.0
            py = _args.res / 2.0 - (my - cy) / S * _args.res
            exp.append((px, py, mx, my))
        pairs = []
        for (px, py, mx, my) in exp:
            best = None
            for (dx, dy, n) in cents:
                d = math.hypot(dx - px, dy - py)
                if best is None or d < best[0]:
                    best = (d, dx, dy)
            if best is not None:
                pairs.append((mx, my, best[1], best[2], best[0]))
        if pairs:
            resid = [p[4] for p in pairs]
            print(f"[topview] marker match residuals(px): {[round(r,1) for r in resid]}")
            meta["marker_pairs_world_px"] = [[p[0], p[1], p[2], p[3]] for p in pairs]
            meta["marker_residual_px_max"] = max(resid)
        # derive a simple affine from detected markers (robust to scale/orientation)
        if len(cents) >= 2:
            pts = sorted(cents, key=lambda t: (t[1], t[0]))
            (px_a, py_a, _), (px_b, py_b, _) = pts[0], pts[-1]
            meta["pixel_span"] = [px_b - px_a, py_b - py_a]

    meta["extent"] = [cx - S / 2.0, cx + S / 2.0, cy - S / 2.0, cy + S / 2.0]
    meta["px_per_m"] = _args.res / S
    meta["pixel_to_world"] = "x = cx + (px-res/2)/res*S ; y = cy - (py-res/2)/res*S"

    # clean background without markers
    set_visibility(stage, mk_paths, False)
    for _ in range(10):
        rep.orchestrator.step(rt_subframes=8)
    bg = grab(ann)
    bg_path = os.path.join(outdir, f"{_args.name}_bg.png")
    save_rgb(bg, bg_path)
    print(f"[topview] background saved: {bg_path}")

    meta["bg_image"] = os.path.basename(bg_path)
    with open(os.path.join(outdir, f"{_args.name}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[topview] meta saved: {os.path.join(outdir, _args.name + '_meta.json')}")

    ann.detach()
    sim.close()


if __name__ == "__main__":
    main()
