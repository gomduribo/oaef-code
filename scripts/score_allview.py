# coding=utf-8
"""Multi-view consistency of a label-map method: is each object right in EVERY view
it is visible in, not just on average?

score_scenes.py scores each (frame, view, object) unit on its own, so a method that
loses an object in one camera of eight barely moves its mIoU. Here the unit is the
instance (scene, frame, object), over the views where the object is visible
(GT >= --min_px, as score_scenes.py counts a unit), kept when it is visible in at
least --min_views of them. Per instance:

  all-view R@t   1 if the object's IoU >= t in every one of those views, else 0
  min IoU        its IoU in its worst view
  O-IoU          its masks stacked over the views and scored once (SAM-V's object
                 IoU, as score_oiou.py; only the visible views, so a stray mask in
                 a view where the object is absent is not counted here)

A view a method has no label map for counts as IoU 0, as in score_scenes.py.

  python score_allview.py --scene_root ../output/dexycb_scenes \\
      --pred NOCTIS+PP=<noctis_mv_l1> --pred Ours=<run> --workers 16 --out <json>
"""
import os
import glob
import json
import argparse
import collections
from multiprocessing import Pool

import numpy as np
import cv2

from scene_io import load_objects

THR = (0.5, 0.75)


def load_label(p):
    m = cv2.imread(p, cv2.IMREAD_UNCHANGED) if p and os.path.exists(p) else None
    if m is None:
        return None
    return m[..., 0] if m.ndim == 3 else m


def run_dir(root, scene):
    """<root>/<scene> holding masks/, or CNOS's newest <root>/<scene>/run_*/ that does."""
    d = os.path.join(root, scene)
    if os.path.isdir(os.path.join(d, 'masks')):
        return d
    runs = sorted(glob.glob(os.path.join(d, '*', 'masks')))
    return os.path.dirname(runs[-1]) if runs else None


def score_scene(job):
    scene, preds, min_px, min_views, views = job
    name = os.path.basename(scene)
    rd = {m: run_dir(r, name) for m, r in preds.items()}
    if any(d is None for d in rd.values()):
        return name, None
    ids = sorted(load_objects(scene))
    gts = collections.defaultdict(dict)                     # frame -> view -> path
    for p in glob.glob(os.path.join(scene, 'gt', '*', '*.png')):
        v = os.path.basename(os.path.dirname(p))
        if views is None or v in views:
            gts[os.path.basename(p)[:-4]][v] = p
    out = {m: [] for m in rd}                               # per instance: (ious, inter, union)
    for f, vp in sorted(gts.items()):
        g = {v: load_label(p) for v, p in vp.items()}
        pr = {m: {v: load_label(os.path.join(d, 'masks', v, f + '.png')) for v in vp}
              for m, d in rd.items()}
        for o in ids:
            vis = [v for v in vp if g[v] is not None and (g[v] == o).sum() >= min_px]
            if len(vis) < min_views:
                continue
            for m in rd:
                ious, I, U = [], 0, 0
                for v in vis:
                    gm = g[v] == o
                    pm = pr[m][v] == o if pr[m][v] is not None else np.zeros_like(gm)
                    i, u = np.count_nonzero(gm & pm), np.count_nonzero(gm | pm)
                    ious.append(i / u if u else 0.0)
                    I += i; U += u
                out[m].append((ious, I, U))
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_root', required=True)
    ap.add_argument('--pred', action='append', required=True, help='NAME=<run root>, repeatable')
    ap.add_argument('--min_px', type=int, default=50)
    ap.add_argument('--min_views', type=int, default=2)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default=None)
    ap.add_argument('--views', default=None, help='comma-separated camera ids to score (default: all)')
    args = ap.parse_args()

    preds = dict(s.split('=', 1) for s in args.pred)
    scenes = sorted(d for d in glob.glob(os.path.join(args.scene_root, '*'))
                    if os.path.exists(os.path.join(d, 'objects.yaml')))
    inst = {m: [] for m in preds}
    skipped = []
    with Pool(args.workers) as pool:
        for k, (name, out) in enumerate(pool.imap_unordered(
                score_scene, [(s, preds, args.min_px, args.min_views,
                                args.views.split(',') if args.views else None) for s in scenes])):
            if out is None:
                skipped.append(name)
            else:
                for m, v in out.items():
                    inst[m].extend(v)
            if (k + 1) % 20 == 0:
                print(f'  {k + 1}/{len(scenes)} scenes', flush=True)
    if skipped:
        print(f'skipped (not run by every method): {len(skipped)} scenes, e.g. {skipped[:3]}')

    res = {}
    print(f'\n{"method":<14}{"n":>8}' + ''.join(f'{"AV-R@" + str(int(t * 100)):>10}' for t in THR)
          + f'{"min IoU":>10}{"O-IoU":>9}{"view mIoU":>11}')
    print('-' * (22 + 10 * len(THR) + 30))
    for m, rows in inst.items():
        mins = np.array([min(r[0]) for r in rows])
        oiou = np.array([r[1] / r[2] if r[2] else 0.0 for r in rows])
        view = np.concatenate([r[0] for r in rows]) if rows else np.zeros(0)
        res[m] = {'n': len(rows), **{f'allview_R{int(t * 100)}': float((mins >= t).mean()) for t in THR},
                  'min_iou': float(mins.mean()), 'oiou': float(oiou.mean()),
                  'view_miou': float(view.mean()), 'n_views': int(view.size)}
        r = res[m]
        print(f'{m:<14}{r["n"]:>8}' + ''.join(f'{100 * r[f"allview_R{int(t * 100)}"]:>10.1f}' for t in THR)
              + f'{100 * r["min_iou"]:>10.1f}{100 * r["oiou"]:>9.1f}{100 * r["view_miou"]:>11.1f}')
    print(f'\ninstance = (scene, frame, object) visible (>= {args.min_px} px) in >= {args.min_views} '
          f'views; AV-R@t = share with IoU >= t in every such view; view mIoU = the per-view '
          f'mean over the same units (score_scenes.py\'s mIoU on them)')
    if args.out:
        json.dump({'args': vars(args), 'skipped': skipped, 'results': res}, open(args.out, 'w'), indent=1)
        print(f'-> {args.out}')


if __name__ == '__main__':
    main()
