# coding=utf-8
"""HouseCat6D (real, multi-view) as a multi-object training source next to GSO.

HouseCat6D is one handheld camera walking around a static table scene, so any set
of its frames is a calibrated multi-view capture of the same objects. housecat6d_prep.py
writes every scene as

  <root>/<scene>/rgb/<frame>.jpg     <root>/<scene>/label/<frame>.png (0 = bg, k = objects[k-1])
  <root>/<scene>/cameras.json        {"K", "frames": {"<frame>": {"R", "t"}}}  w2c, metres
  <root>/<scene>/objects.json        [{"name", "category"}]

and the CAD templates live in <root>/templates/<name>/{rgb,mask}/*.png (render_cad_views,
50 views, turned 180 deg after rendering, see the .rot180 marker).

A sample is drawn fresh every time: a random scene, then V frames whose optical axes
are at least --min_angle apart (fewer views would mostly be near-duplicates of the
same camera position), then the objects that cover >= min_px in at least one of them
(at most max_objs, random subset). The output dict has the keys and shapes of
GSOMultiObject, so the training loop does not know which source a sample came from.

MixedMultiObject keeps the GSO epoch length and swaps a fraction hc_frac of its
samples for HouseCat6D ones.

  python housecat6d_dataset.py --root <housecat6d_proc> --out_dir <dir> --n 6
checks the geometry: for each sample, the epipolar line of each object's centroid in
view 0 should pass through that object in the other views (the printed hit rate
should be close to 1), and it saves one picture per sample.
"""
import os
import glob
import json
import random
import argparse

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from mv_consistent_mask.constants import NORM_MEAN, NORM_STD  # noqa: E402

UNTEXTURED = ('cutlery', 'glass')     # rendered with --no_texture: a grey silhouette


def _norm(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy((rgb - NORM_MEAN) / NORM_STD).permute(2, 0, 1)


class HouseCat6DMultiObject(Dataset):
    def __init__(self, root, scenes=None, image_size=512, n_templates=16,
                 rand_templates=True, n_views=6, min_angle=20.0, min_px=300,
                 max_objs=6, drop_untextured=False, length=1000, seed=None):
        self.root = root
        self.tdir = os.path.join(root, 'templates')
        self.S, self.Kt, self.rand = image_size, int(n_templates), rand_templates
        self.V, self.min_angle, self.min_px, self.max_objs = n_views, min_angle, min_px, max_objs
        self.length = length
        self.seed, self._pid = seed, None
        self.rng = random.Random(seed)
        names = scenes or sorted(os.path.basename(os.path.dirname(p)) for p in
                                 glob.glob(os.path.join(root, '*', 'cameras.json')))
        self.scenes = []
        for s in names:
            d = os.path.join(root, s)
            cams = json.load(open(os.path.join(d, 'cameras.json')))
            objs = json.load(open(os.path.join(d, 'objects.json')))
            frames = sorted(cams['frames'])
            R = np.stack([np.array(cams['frames'][f]['R'], np.float64) for f in frames])
            t = np.stack([np.array(cams['frames'][f]['t'], np.float64) for f in frames])
            # usable objects: a template dir that rendered, and textured unless allowed
            ok = [k for k, o in enumerate(objs)
                  if os.path.isfile(os.path.join(self.tdir, o['name'], '.rot180'))
                  and not (drop_untextured and o['category'] in UNTEXTURED)]
            self.scenes.append(dict(dir=d, K=np.array(cams['K'], np.float64), frames=frames,
                                    R=R, t=t, axis=R[:, 2, :], objs=objs, ok=set(ok)))
        if not self.scenes:
            raise SystemExit(f'no HouseCat6D scenes (cameras.json) under {root}')
        self._tmpl = {}

    def __len__(self):
        return self.length

    # -- view selection: optical axes >= min_angle apart, greedy over a random order
    def _pick_views(self, sc):
        n = len(sc['frames'])
        order = list(range(n)); self.rng.shuffle(order)
        for ang in (self.min_angle, self.min_angle / 2, 0.0):
            cos = np.cos(np.radians(ang))
            sel = []
            for k in order:
                if all(float(sc['axis'][k] @ sc['axis'][j]) <= cos for j in sel):
                    sel.append(k)
                    if len(sel) == self.V:
                        return sel
        return (sel + order)[:self.V]

    def _templates(self, name):
        if name not in self._tmpl:
            self._tmpl[name] = sorted(glob.glob(os.path.join(self.tdir, name, 'rgb', '*.png')))
        rgbs = self._tmpl[name]
        N = len(rgbs)
        if self.rand:
            idx = self.rng.sample(range(N), min(self.Kt, N))
        else:
            idx = [round(j * (N - 1) / max(self.Kt - 1, 1)) for j in range(self.Kt)]
        idx = (idx + idx[-1:] * self.Kt)[:self.Kt]           # pad by repeating the last
        S, rt, mt = self.S, [], []
        for i in idx:
            p = rgbs[i]
            bgr = cv2.resize(cv2.imread(p), (S, S), interpolation=cv2.INTER_AREA)
            m = cv2.imread(os.path.join(self.tdir, name, 'mask', os.path.basename(p)),
                           cv2.IMREAD_UNCHANGED)
            if m.ndim == 3:
                m = m[..., 0]
            m = cv2.resize((m > 0).astype(np.float32), (S, S), interpolation=cv2.INTER_NEAREST)
            bgr = bgr.copy(); bgr[m == 0] = 0                 # black bg, as infer_multiobj
            rt.append(_norm(bgr)); mt.append(torch.from_numpy(m)[None])
        return torch.stack(rt), torch.stack(mt)

    def _reseed(self):
        # DataLoader workers are forked with the same rng state; without this every
        # worker would draw the same scenes and views
        if self._pid != os.getpid():
            self._pid = os.getpid()
            if self.seed is None:
                self.rng.seed(int.from_bytes(os.urandom(8), 'little'))

    def __getitem__(self, i):
        self._reseed()
        S = self.S
        for _ in range(20):                                   # a draw with >= 1 object
            sc = self.scenes[self.rng.randrange(len(self.scenes))]
            sel = self._pick_views(sc)
            labs = [cv2.imread(os.path.join(sc['dir'], 'label', f'{sc["frames"][k]}.png'),
                               cv2.IMREAD_UNCHANGED) for k in sel]
            area = {}
            for lab in labs:
                ids, cnt = np.unique(lab, return_counts=True)
                for a, c in zip(ids.tolist(), cnt.tolist()):
                    if a and (a - 1) in sc['ok']:
                        area[a] = max(area.get(a, 0), c)
            keep = [a for a, c in area.items() if c >= self.min_px]
            if keep:
                break
        self.rng.shuffle(keep)
        keep = keep[:self.max_objs]
        rgbs, labels, Ks, Rs, ts = [], [], [], [], []
        for k, lab in zip(sel, labs):
            bgr = cv2.imread(os.path.join(sc['dir'], 'rgb', f'{sc["frames"][k]}.jpg'))
            H, W = bgr.shape[:2]
            new = np.zeros(lab.shape, np.uint8)
            for j, a in enumerate(keep):
                new[lab == a] = j + 1                         # 1..M in keep order
            Kc = sc['K'].copy(); Kc[0] *= S / W; Kc[1] *= S / H
            rgbs.append(_norm(cv2.resize(bgr, (S, S), interpolation=cv2.INTER_AREA)))
            labels.append(torch.from_numpy(
                cv2.resize(new, (S, S), interpolation=cv2.INTER_NEAREST)).long())
            Ks.append(torch.from_numpy(Kc).float())
            Rs.append(torch.from_numpy(sc['R'][k]).float())
            ts.append(torch.from_numpy(sc['t'][k]).float())
        names = [sc['objs'][a - 1]['name'] for a in keep]
        cad = [self._templates(n) for n in names]
        return {'rgb': torch.stack(rgbs), 'label': torch.stack(labels),
                'K': torch.stack(Ks), 'R': torch.stack(Rs), 't': torch.stack(ts),
                'image_hw': (S, S),
                'cad_rgb': torch.stack([c[0] for c in cad]),  # [M,Kt,3,S,S]
                'cad_mask': torch.stack([c[1] for c in cad]),
                'objs': names, 'source': 'housecat6d',
                'scene': os.path.basename(sc['dir']),
                'frames': [sc['frames'][k] for k in sel]}


class MixedMultiObject(Dataset):
    """GSO epoch length, a fraction hc_frac of the samples from HouseCat6D instead."""

    def __init__(self, gso, hc, hc_frac):
        self.gso, self.hc, self.frac = gso, hc, float(hc_frac)
        self.rng, self._pid = random.Random(), None

    def __len__(self):
        return len(self.gso)

    def __getitem__(self, i):
        if self._pid != os.getpid():                      # forked worker: fresh stream
            self._pid = os.getpid()
            self.rng.seed(int.from_bytes(os.urandom(8), 'little'))
        if self.rng.random() < self.frac:
            return self.hc[self.rng.randrange(len(self.hc))]
        return self.gso[i]


# ---------------------------------------------------------------- geometry check
def _check(args):
    from mv_consistent_mask.nets.epipolar_fusion import fundamental_matrices
    ds = HouseCat6DMultiObject(args.root, image_size=args.image_size, n_templates=4,
                               n_views=args.views, min_angle=args.min_angle, seed=0)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f'{len(ds.scenes)} scenes: ' + ', '.join(
        f"{os.path.basename(s['dir'])}({len(s['frames'])}f, {len(s['ok'])}/{len(s['objs'])} obj)"
        for s in ds.scenes))
    hits = tot = 0
    for n in range(args.n):
        it = ds[n]
        lab = it['label'].numpy()
        Fm = fundamental_matrices(it['K'], it['R'], it['t']).numpy()
        V, S = lab.shape[0], lab.shape[1]
        mean = np.array(NORM_MEAN, np.float32); std = np.array(NORM_STD, np.float32)
        ims = [cv2.cvtColor(((it['rgb'][v].permute(1, 2, 0).numpy() * std + mean)
                             .clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
               for v in range(V)]
        h_n = t_n = 0
        for m in range(1, len(it['objs']) + 1):
            ys, xs = np.nonzero(lab[0] == m)
            if len(xs) < 50:
                continue
            p = np.array([xs.mean(), ys.mean(), 1.0])
            col = tuple(int(c) for c in np.random.RandomState(m).randint(60, 255, 3))
            cv2.circle(ims[0], (int(p[0]), int(p[1])), 6, col, -1)
            for v in range(1, V):
                g = lab[v] == m
                if g.sum() < 50:
                    continue
                a, b, c = Fm[0, v] @ p
                yy, xx = np.nonzero(g)
                d = np.abs(a * xx + b * yy + c) / (np.hypot(a, b) + 1e-9)
                h_n += int(d.min() <= 2.0); t_n += 1           # the line crosses the object
                if abs(b) > 1e-9:
                    cv2.line(ims[v], (0, int(-c / b)), (S - 1, int(-(c + a * (S - 1)) / b)), col, 2)
                cnt, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ims[v], cnt, -1, col, 1)
        hits += h_n; tot += t_n
        print(f"[{n}] {it['scene']} frames {it['frames']}  objs {len(it['objs'])}  "
              f"line hits object {h_n}/{t_n}")
        T = 256
        cv2.imwrite(os.path.join(args.out_dir, f'check_{n:02d}.jpg'),
                    np.concatenate([cv2.resize(im, (T, T)) for im in ims], 1))
    print(f'epipolar line through the same object: {hits}/{tot} = {hits / max(tot, 1):.3f} '
          '(close to 1 = cameras and labels agree)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--views', type=int, default=6)
    ap.add_argument('--min_angle', type=float, default=20.0)
    ap.add_argument('--image_size', type=int, default=512)
    _check(ap.parse_args())
