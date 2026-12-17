# coding=utf-8
"""Render GSO template views and cache each object's {P, F} shape prior.

The GSO objects ship a mesh and 16 pre-rendered `model_nvd_view_*.png`, but no
pose metadata -- and without R_co/t_co there is no way to unproject the dense
template features onto the surface. So this re-renders the templates with the
repo's own renderer (fibonacci sphere + look_at, same convention the real-scene
CAD templates use), which gives us the poses, and lifts the features in the same
pass.

Only `poses.json` and a small `.npz` are written: the rendered PNGs would be
~5 GB over 1048 objects on an NFS that is already full, and nothing downstream
needs them (pass --save_images if you want to eyeball them).

The conditioning path is untouched -- training still feeds the backbone the
original nvd renders, so the frozen trunk sees exactly the distribution it was
trained on and there is no regression risk from this.

Run in the `ccmp` env on a GPU node, from CCMP/epi/:
  python gen_data/build_shape_prior_cache.py \
      --objects_root $DATA/gso_nvdr8/objects \
      --ckpt_path ../_ckpt_dl/best_test_miou.pth \
      --limit 100                                  # smoke test first

A real-scene CAD model does not live in the GSO layout, so it gets built one at
a time, into the template dir infer_multiobj.py already reads:
  python gen_data/build_shape_prior_cache.py \
      --mesh .../models/wine_glass/wine_glass.obj \
      --out ../output/cad_src/wine_glass/shape_prior \
      --ckpt_path ../_ckpt_dl/best_test_miou.pth --image_size 512
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import cv2
import torch

from ..constants import NORM_MEAN, NORM_STD
from ..nets.ccmp import build_multiview_ccmp
from ..nets.shape_prior import unproject_to_surface, fps
from .render_cad_views import fibonacci_sphere, look_at
from .nvdr_view import NvdrView


def render_views(mesh_path, n_views, S, fill=0.6, device='cuda', no_texture=False,
                 target_extent_mm=200.0):
    """Render n_views around the mesh. Returns rgb/mask/pose meta plus the unit
    scale applied, which the caller must reuse when sampling surface points.

    The mesh is rescaled so its extent is `target_extent_mm`. NvdrView clips at
    a hard-coded z_near=10, z_far=10000 (millimetres), so a mesh in metres --
    which is how GSO ships -- sits entirely in front of the near plane and every
    render comes back empty. Normalising the extent makes this work whatever
    units the source mesh happens to use.
    """
    view = NvdrView(mesh_path, mesh_unit_scale=1.0, device=device)
    if no_texture and view.has_texture:
        view.has_texture = False
        view.uv = view.tex = None
        view.vcolor = torch.full((view.verts.shape[0], 3), 0.7, device=view.verts.device)

    v0 = view.verts.detach().cpu().numpy()
    c0 = (v0.min(0) + v0.max(0)) / 2.0
    raw = float(np.linalg.norm(v0 - c0, axis=1).max()) * 2.0
    scale = float(target_extent_mm) / max(raw, 1e-9)
    view.verts = view.verts * scale                      # uniform: normals unchanged

    verts = view.verts.detach().cpu().numpy()
    center = (verts.min(0) + verts.max(0)) / 2.0
    extent = float(np.linalg.norm(verts - center, axis=1).max()) * 2.0
    fx = float(S)
    K = np.array([[fx, 0, S / 2.0], [0, fx, S / 2.0], [0, 0, 1]], np.float32)
    dist = fx * extent / (fill * S)

    rgbs, masks, metas = [], [], []
    for i, d in enumerate(fibonacci_sphere(n_views)):
        R, t = look_at(center + d * dist, center)
        rgb, _, m = view.render_torch(R, t, K, S, S)
        rgbs.append((rgb.clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8))
        masks.append(m.detach().cpu().numpy().astype(np.uint8))
        metas.append({'id': i, 'R_co': R.tolist(), 't_co': t.tolist(),
                      'npix': int(masks[-1].sum())})
    masks = np.stack(masks)
    if masks.sum() == 0:
        raise RuntimeError('every render is empty — mesh units or near/far clipping')
    return (np.stack(rgbs), masks, metas, K, center, extent, dist, view, scale)


def norm_batch(rgb_u8, mask, S):
    """[N,S,S,3] uint8 RGB + [N,S,S] mask -> normalised tensor, background blacked
    out exactly the way load_templates does it (the encoder must see the same)."""
    x = rgb_u8.astype(np.float32) / 255.0
    x[mask == 0] = 0.0
    x = (x - NORM_MEAN) / NORM_STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--objects_root', default=None,
                   help='GSO layout: builds <root>/<obj>/<out_name>/prior.npz for every '
                        'object with meshes/model.obj')
    p.add_argument('--mesh', default=None,
                   help='single arbitrary mesh instead of an objects_root scan (a real-scene '
                        'CAD model, e.g. models/wine_glass/wine_glass.obj); needs --out')
    p.add_argument('--out', default=None,
                   help='output dir for --mesh; the decoder finds it as '
                        '<cad_src_dir>/<prior_name>/prior.npz, so point it there')
    p.add_argument('--ckpt_path', required=True, help='base CCMP (for the encoder)')
    p.add_argument('--out_name', default='shape_prior',
                   help='written to <objects_root>/<obj>/<out_name>/')
    p.add_argument('--n_views', type=int, default=16)
    p.add_argument('--image_size', type=int, default=512)
    p.add_argument('--n_pts', type=int, default=4096, help='surface samples before FPS')
    p.add_argument('--n_keep', type=int, default=512, help='FPS output = decoder tokens')
    p.add_argument('--fill', type=float, default=0.6)
    p.add_argument('--target_extent_mm', type=float, default=200.0,
                   help='rescale each mesh to this extent; NvdrView clips at '
                        'z_near=10/z_far=10000 mm, so a mesh in metres renders empty')
    p.add_argument('--no_texture', action='store_true',
                   help='uniform gray Lambert instead of the scan texture')
    p.add_argument('--limit', type=int, default=0, help='first N objects (0 = all)')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shards', type=int, default=1)
    p.add_argument('--save_images', action='store_true', help='also write rgb/ mask/')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    dev = torch.device(args.device)
    S = args.image_size

    # (name, mesh path, output dir) -- one entry per prior to build
    if args.mesh:
        if not args.out:
            p.error('--mesh needs --out')
        jobs = [(os.path.basename(args.mesh), args.mesh, args.out)]
        print(f'single mesh -> {args.out}')
    else:
        if not args.objects_root:
            p.error('pass --objects_root (GSO scan) or --mesh with --out')
        objs = sorted(d for d in os.listdir(args.objects_root)
                      if os.path.exists(os.path.join(args.objects_root, d, 'meshes', 'model.obj')))
        if args.limit:
            objs = objs[:args.limit]
        objs = objs[args.shard::args.n_shards]
        jobs = [(o, os.path.join(args.objects_root, o, 'meshes', 'model.obj'),
                 os.path.join(args.objects_root, o, args.out_name)) for o in objs]
        print(f'{len(jobs)} objects (shard {args.shard}/{args.n_shards})')

    model = build_multiview_ccmp(ckpt_path=args.ckpt_path, image_size=S, device=dev,
                                 freeze_base=True)
    model.eval()
    depth = model.base.extractor_depth

    done = fail = skip = 0
    t0 = time.time()
    for n, (obj, mesh, out) in enumerate(jobs):
        npz = os.path.join(out, 'prior.npz')
        if os.path.exists(npz) and not args.overwrite:
            skip += 1
            continue
        try:
            rgb, mask, metas, K, center, extent, dist, nvv, scale = render_views(
                mesh, args.n_views, S, args.fill, str(dev), args.no_texture,
                args.target_extent_mm)
            with torch.no_grad():
                feat = model.base.encoder(norm_batch(rgb, mask, S).to(dev))[depth]
            P, Fp, cnt = unproject_to_surface(mesh, scale, metas, K, S, feat,
                                              n_pts=args.n_pts, device=str(dev), nvv=nvv)
            sel = fps(P, args.n_keep)
            P, Fp, cnt = P[sel], Fp[sel], cnt[sel]

            os.makedirs(out, exist_ok=True)
            # unit-box normalisation for the decoder's positional encoding;
            # centre/half keep the mm frame recoverable for the grounded variant
            c = (P.min(0) + P.max(0)) / 2.0
            half = float(np.abs(P - c).max()) + 1e-9
            np.savez_compressed(npz, P_mm=P.astype(np.float32),
                                P=((P - c) / half).astype(np.float32),
                                F=Fp.cpu().numpy().astype(np.float16),
                                cnt=cnt.astype(np.int16),
                                center=c.astype(np.float32), half=np.float32(half))
            with open(os.path.join(out, 'poses.json'), 'w') as f:
                json.dump({'mesh': mesh, 'K': K.tolist(), 'image_size': S,
                           'mesh_unit_scale': scale, 'center': center.tolist(),
                           'extent_mm': extent, 'dist_mm': dist, 'views': metas}, f)
            if args.save_images:
                for d_ in ('rgb', 'mask'):
                    os.makedirs(os.path.join(out, d_), exist_ok=True)
                for i in range(len(metas)):
                    cv2.imwrite(os.path.join(out, 'rgb', f'{i:03d}.png'),
                                cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR))
                    cv2.imwrite(os.path.join(out, 'mask', f'{i:03d}.png'), mask[i] * 255)
            done += 1
        except Exception as e:
            fail += 1
            print(f'  FAIL {obj}: {type(e).__name__}: {e}')
        if (n + 1) % 20 == 0 or n + 1 == len(jobs):
            el = time.time() - t0
            print(f'[{n+1}/{len(jobs)}] done={done} skip={skip} fail={fail} '
                  f'{el:.0f}s ({el/max(n+1,1):.2f}s/obj)')

    print(f'\ndone={done} skipped={skip} failed={fail}')
    if done:
        sz = os.path.getsize(npz) / 1e6
        print(f'per-object cache ~{sz:.2f} MB  ->  {sz*len(jobs):.0f} MB for this set')


if __name__ == '__main__':
    main()
