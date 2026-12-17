#!/usr/bin/env python3
"""Render a textured CAD mesh from N viewpoints on a sphere.

Produces RGB + binary mask per view, to be used as CCMP source candidates
(so the source is a synthetic render, not a real annotated camera view).

Uses the vendored nvdiffrast renderer (nvdr_view.NvdrView), which supports
OBJ+MTL+map_Kd textures. Runs on GPU (nvdiffrast/CUDA).

Run in the `ccmp` env from SegSwap/ (needs nvdiffrast + trimesh installed):
  python render_cad_views.py \
      --mesh /path/to/water_cup/water_cup.obj \
      --out_dir ../output/cad_src/water_cup \
      --n_views 16 --image_size 512
"""
import os
import json
import argparse

import numpy as np
import cv2
import torch

from .nvdr_view import NvdrView


def fibonacci_sphere(n):
    """n roughly-even unit directions on a sphere."""
    dirs = []
    phi = np.pi * (3.0 - np.sqrt(5.0))  # golden angle
    for i in range(n):
        y = 1.0 - 2.0 * (i + 0.5) / n
        r = np.sqrt(max(0.0, 1.0 - y * y))
        theta = phi * i
        dirs.append([np.cos(theta) * r, y, np.sin(theta) * r])
    return np.array(dirs, dtype=np.float32)


def look_at(eye, center):
    """OpenCV-convention cam-from-object pose (R_co, t_co). +Z forward, +Y down."""
    z = center - eye
    z = z / (np.linalg.norm(z) + 1e-9)
    up = np.array([0, 1, 0], np.float32)
    if abs(np.dot(z, up)) > 0.95:            # looking near-vertical: swap up
        up = np.array([0, 0, 1], np.float32)
    x = np.cross(up, z); x /= (np.linalg.norm(x) + 1e-9)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)          # world/object -> cam
    t = -R @ eye
    return R.astype(np.float32), t.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", required=True, help="OBJ/PLY path")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_views", type=int, default=16)
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--fill", type=float, default=0.6,
                   help="fraction of the frame the object should span")
    p.add_argument("--mesh_unit_scale", type=float, default=1.0,
                   help="multiply mesh coordinates by this; superseded by "
                        "--target_extent_mm unless that is set to 0")
    p.add_argument("--target_extent_mm", type=float, default=200.0,
                   help="rescale the mesh to this extent, the way "
                        "build_shape_prior does. NvdrView clips at "
                        "z_near=10/z_far=10000 mm, so a mesh authored in metres "
                        "sits inside the near plane and every view renders "
                        "empty -- no error, just blank templates. 0 disables it "
                        "and leaves --mesh_unit_scale in charge.")
    p.add_argument("--no_texture", action="store_true",
                   help="ignore the mesh texture -> uniform 0.7 gray Lambert "
                        "shading (shape/shading only; for e.g. transparent "
                        "objects whose scan texture is garbage)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    os.makedirs(os.path.join(args.out_dir, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "mask"), exist_ok=True)

    view = NvdrView(args.mesh, mesh_unit_scale=args.mesh_unit_scale, device=args.device)
    if args.no_texture and view.has_texture:
        # force NvdrView's no-texture fallback (uniform gray vertex color)
        view.has_texture = False
        view.uv = view.tex = None
        view.vcolor = torch.full((view.verts.shape[0], 3), 0.7,
                                 device=view.verts.device)
    verts = view.verts.detach().cpu().numpy()          # (V,3) mm
    center = (verts.min(0) + verts.max(0)) / 2.0       # bbox center (vertex mean drifts with uneven density)
    extent = float(np.linalg.norm(verts - center, axis=1).max()) * 2.0  # diameter
    if args.target_extent_mm > 0:
        fit = float(args.target_extent_mm) / max(extent, 1e-9)
        if abs(fit - 1.0) > 0.01:
            view.verts = view.verts * fit              # uniform: normals unchanged
            verts = view.verts.detach().cpu().numpy()
            center, extent = center * fit, extent * fit
            print(f"extent {extent / fit:.3g} mm -> rescaled x{fit:.4g} "
                  f"to {extent:.1f} mm (the renderer clips below 10 mm)")
    print(f"center={center}  extent(mm)={extent:.1f}  texture={view.has_texture}")
    if extent < 10.0:
        raise SystemExit(f"extent {extent:.3g} mm is inside the near plane; every "
                         f"view would render empty. Pass --target_extent_mm or "
                         f"--mesh_unit_scale.")

    S = args.image_size
    fx = fy = float(S)                                  # simple pinhole
    cx = cy = S / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
    dist = fx * extent / (args.fill * S)                # object spans ~fill*S px

    dirs = fibonacci_sphere(args.n_views)
    poses = []
    for i, d in enumerate(dirs):
        eye = center + d * dist
        R, t = look_at(eye, center)
        rgb, depth, mask = view.render_torch(R, t, K, S, S)
        rgb = (rgb.clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8)  # (S,S,3) RGB
        mask = mask.detach().cpu().numpy().astype(np.uint8)
        cv2.imwrite(os.path.join(args.out_dir, "rgb", f"{i:03d}.png"),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(args.out_dir, "mask", f"{i:03d}.png"), mask * 255)
        poses.append({"id": i, "R_co": R.tolist(), "t_co": t.tolist(),
                      "eye_obj": eye.tolist(), "npix": int(mask.sum())})
    with open(os.path.join(args.out_dir, "poses.json"), "w") as f:
        json.dump({"mesh": args.mesh, "K": K.tolist(), "image_size": S,
                   "center": center.tolist(), "extent_mm": extent,
                   "dist_mm": dist, "views": poses}, f, indent=2)
    print(f"rendered {args.n_views} views -> {args.out_dir}")


if __name__ == "__main__":
    main()
