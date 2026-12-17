# coding=utf-8
"""Swap some objects' templates in a cad_src root for CNOS's renders.

CNOS (render_templates_mv) renders 42 RGBA views per object at 640 x 480; our
templates are 16 RGB views at 512 x 512 with a mask/ folder. For each object in
--objects, --n of the CNOS views are taken at evenly spaced indices (the rule
infer_multiobj.load_templates uses), cropped to a square around the object so it
fills the same fraction of the frame as in our own templates of that object
(median over them), and written as rgb/NNN.png (grey background) + mask/NNN.png.
Every other object of --old_root is symlinked, so only the renders differ.

  python gen_data/cnos_templates_to_cad_src.py --old_root <cad_src_hocap> \\
      --cnos_root <hocap_eval>/cnos/_templates --new_root <cad_src_hocap_cnos> \\
      --objects G15_4,G04_3
"""
import os
import glob
import argparse

import numpy as np
from PIL import Image

S = 512


def obj_fraction(prior_dir):
    """Median of (longer mask-box side / image side) over our templates."""
    fr = []
    for p in sorted(glob.glob(os.path.join(prior_dir, 'mask', '*.png'))):
        m = np.array(Image.open(p))
        m = m[..., 0] if m.ndim == 3 else m
        ys, xs = np.nonzero(m)
        if len(xs):
            fr.append(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) / m.shape[0])
    return float(np.median(fr))


def crop_square(rgba, frac):
    a = rgba[..., 3]
    ys, xs = np.nonzero(a > 0)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) / frac
    half = int(round(side / 2))
    H, W = a.shape
    out = np.zeros((2 * half, 2 * half, 4), np.uint8)
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + 2 * half, W), min(y0 + 2 * half, H)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgba[sy0:sy1, sx0:sx1]
    return np.array(Image.fromarray(out).resize((S, S), Image.LANCZOS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old_root', required=True)
    ap.add_argument('--cnos_root', required=True)
    ap.add_argument('--new_root', required=True)
    ap.add_argument('--objects', required=True, help='comma-separated object names')
    ap.add_argument('--prior_name', default='shape_prior')
    ap.add_argument('--n', type=int, default=16)
    args = ap.parse_args()

    objs = args.objects.split(',')
    os.makedirs(args.new_root, exist_ok=True)
    for name in sorted(os.listdir(args.old_root)):
        dst = os.path.join(args.new_root, name)
        if name not in objs and not os.path.lexists(dst):
            os.symlink(os.path.join(args.old_root, name), dst)

    for name in objs:
        views = sorted(glob.glob(os.path.join(args.cnos_root, name, '*.png')))
        N = len(views)
        idx = [round(j * (N - 1) / max(args.n - 1, 1)) for j in range(args.n)]
        frac = obj_fraction(os.path.join(args.old_root, name, args.prior_name))
        out = os.path.join(args.new_root, name, args.prior_name)
        os.makedirs(os.path.join(out, 'rgb'), exist_ok=True)
        os.makedirs(os.path.join(out, 'mask'), exist_ok=True)
        for k, i in enumerate(idx):
            sq = crop_square(np.array(Image.open(views[i]).convert('RGBA')), frac)
            m = sq[..., 3] > 127
            rgb = np.where(m[..., None], sq[..., :3], 128).astype(np.uint8)
            Image.fromarray(rgb).save(os.path.join(out, 'rgb', f'{k:03d}.png'))
            Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(out, 'mask', f'{k:03d}.png'))
        print(f'{name}: {N} CNOS views -> {len(idx)} (indices {idx}), object fills {frac:.2f} of the frame')


if __name__ == '__main__':
    main()
