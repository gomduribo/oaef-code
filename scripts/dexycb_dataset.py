# coding=utf-8
"""Multi-view DexYCB dataset for training the epipolar CCMP.

Each item = one (capture, frame): all 8 views' RGB + GT object mask + calibration
(K, R, t as WORLD->CAM in the resized pixel space) + a CAD render source
(rgb+mask, precomputed per object by render_cad_views.py).

Build an index first (scans meta.yml files), then train off it:
  python dexycb_dataset.py build --root $DATA/dexycb \
      --subjects 20200709-subject-01 --frame_step 5 --out index_s01.json
  python dexycb_dataset.py test  --root $DATA/dexycb \
      --index index_s01.json --cad_src_root ../output/cad_src_dexycb
"""
import os
import re
import json
import argparse

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from dexycb_adapter import (load_yaml, get_intrinsics, get_extrinsics,
                            as_w2c, YCB_ID2DIR)

# Shared with the deploy runtime so the backbone always sees the same input scale.
from mv_consistent_mask.constants import NORM_MEAN, NORM_STD  # noqa: E402,F401


def build_index(root, subjects, frame_step, out_path):
    """Scan captures -> list of {capture, frame, ycb_id, obj_dir, ext_key, serials}."""
    entries = []
    subs = subjects or sorted(d for d in os.listdir(root) if 'subject' in d)
    for sub in subs:
        sub_dir = os.path.join(root, sub)
        for sess in sorted(os.listdir(sub_dir)):
            meta_p = os.path.join(sub_dir, sess, 'meta.yml')
            if not os.path.exists(meta_p):
                continue
            meta = load_yaml(meta_p)
            ycb_id = meta['ycb_ids'][meta['ycb_grasp_ind']]
            serials = [str(s) for s in meta['serials']]
            for f in range(0, meta['num_frames'], frame_step):
                entries.append({
                    'capture': f'{sub}/{sess}', 'frame': f, 'ycb_id': ycb_id,
                    'obj_dir': YCB_ID2DIR[ycb_id], 'ext_key': str(meta['extrinsics']),
                    'serials': serials,
                })
    json.dump(entries, open(out_path, 'w'))
    print(f'index: {len(entries)} samples -> {out_path}')
    return entries


def build_from_json(root, json_path, out_path, frame_step=1):
    """Build a multi-view index from an OFFICIAL DexYCB s0 split json
    (dex_ycb_s0_{train,test}_data.json). The json is per-(view,frame); we
    stream out the color_file paths (memory-safe, no full parse), collect the
    unique (capture, frame) in the split, then group into 8-view samples using
    meta.yml. This respects the official train/test split (no leakage)."""
    pat = re.compile(rb'"color_file"\s*:\s*"([^"]+)"')
    seen = set()
    with open(json_path, 'rb') as f:
        tail = b''
        while True:
            chunk = f.read(8 << 20)
            if not chunk:
                break
            buf = tail + chunk
            for m in pat.finditer(buf):
                p = m.group(1).decode().split('/')     # sub/sess/serial/color_NNNNNN.jpg
                cap = p[0] + '/' + p[1]
                fr = int(p[3].split('_')[1].split('.')[0])
                seen.add((cap, fr))
            tail = buf[-256:]                          # overlap so matches don't split
    entries, mc = [], {}
    for cap, fr in sorted(seen):
        if frame_step > 1 and (fr % frame_step):
            continue
        if cap not in mc:
            mc[cap] = load_yaml(os.path.join(root, cap, 'meta.yml'))
        meta = mc[cap]
        yid = meta['ycb_ids'][meta['ycb_grasp_ind']]
        entries.append({
            'capture': cap, 'frame': fr, 'ycb_id': yid,
            'obj_dir': YCB_ID2DIR[yid], 'ext_key': str(meta['extrinsics']),
            'serials': [str(s) for s in meta['serials']]})
    json.dump(entries, open(out_path, 'w'))
    print(f'from-json index: {len(entries)} samples, {len(mc)} captures -> {out_path}')
    return entries


class DexYCBMultiView(Dataset):
    def __init__(self, root, index_path, cad_src_root=None, image_size=256,
                 cad_view=0, n_templates=1, rand_templates=False):
        self.root = root
        self.entries = json.load(open(index_path))
        # CAD source: default = DexYCB pre-rendered textured views under
        # models/<obj>/nvd_rgb/ (224x224 RGBA, alpha = object mask). No re-render.
        self.cad_root = cad_src_root or os.path.join(root, 'models')
        self.S = image_size
        self.cad_view = int(cad_view)
        self.n_templates = int(n_templates)      # #CAD templates per sample
        self.rand_templates = rand_templates     # random subset (aug) vs even spread
        self._K_cache = {}
        self._ext_cache = {}
        self._tmpl_cache = {}

    def __len__(self):
        return len(self.entries)

    def _K(self, serial):
        if serial not in self._K_cache:
            self._K_cache[serial] = get_intrinsics(self.root, serial)
        return self._K_cache[serial]

    def _ext(self, key):
        if key not in self._ext_cache:
            self._ext_cache[key] = get_extrinsics(self.root, key)
        return self._ext_cache[key]

    def _load_view(self, cap, serial, frame, ycb_id):
        S = self.S
        rgb = cv2.imread(os.path.join(self.root, cap, serial, f'color_{frame:06d}.jpg'))
        H, W = rgb.shape[:2]
        lab = np.load(os.path.join(self.root, cap, serial, f'labels_{frame:06d}.npz'))
        gt = (lab['seg'] == ycb_id).astype(np.uint8)

        rgb_r = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA)
        gt_r = cv2.resize(gt, (S, S), interpolation=cv2.INTER_NEAREST)
        rgb_t = cv2.cvtColor(rgb_r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_t = (rgb_t - NORM_MEAN) / NORM_STD
        rgb_t = torch.from_numpy(rgb_t).permute(2, 0, 1)              # [3,S,S]
        gt_t = torch.from_numpy(gt_r)[None].float()                  # [1,S,S]

        # K in resized pixel space (non-uniform scale W->S, H->S)
        K = self._K(serial).copy()
        K[0] *= S / W; K[1] *= S / H
        return rgb_t, gt_t, torch.from_numpy(K).float()

    def _tmpl_indices(self, obj_dir):
        """Available nvd_rgb view indices for an object (cached)."""
        if obj_dir not in self._tmpl_cache:
            d = os.path.join(self.cad_root, obj_dir, 'nvd_rgb')
            ids = []
            for f in os.listdir(d):
                if f.startswith('textured_nvd_view_'):
                    s = f.split('_')[-1].split('.')[0]
                    if s.isdigit():
                        ids.append(int(s))
            self._tmpl_cache[obj_dir] = sorted(ids)
        return self._tmpl_cache[obj_dir]

    def _load_one_cad(self, obj_dir, idx):
        p = os.path.join(self.cad_root, obj_dir, 'nvd_rgb', f'textured_nvd_view_{idx}.png')
        rgba = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            return None, None
        S = self.S
        rgb = cv2.resize(rgba[:, :, :3], (S, S), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(rgba[:, :, 3], (S, S), interpolation=cv2.INTER_NEAREST)
        rgb_t = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_t = torch.from_numpy((rgb_t - NORM_MEAN) / NORM_STD).permute(2, 0, 1)
        m_t = torch.from_numpy((alpha > 0).astype(np.float32))[None]
        return rgb_t, m_t

    def _load_cad(self, obj_dir):
        """Return K templates: cad_rgb [K,3,S,S], cad_mask [K,1,S,S]."""
        ids = self._tmpl_indices(obj_dir)
        if not ids:
            return None, None
        K = self.n_templates
        if K <= 1:
            chosen = [self.cad_view if self.cad_view in ids else ids[0]]
        elif self.rand_templates:
            import random
            chosen = random.sample(ids, min(K, len(ids)))
        else:                                    # even spread over the sphere views
            chosen = [ids[int(round(j * (len(ids) - 1) / max(K - 1, 1)))] for j in range(K)]
        rgbs, masks = [], []
        for idx in chosen:
            r, m = self._load_one_cad(obj_dir, idx)
            if r is not None:
                rgbs.append(r); masks.append(m)
        if not rgbs:
            return None, None
        return torch.stack(rgbs), torch.stack(masks)   # [K,3,S,S],[K,1,S,S]

    def __getitem__(self, idx):
        e = self.entries[idx]
        cap, frame, ycb_id = e['capture'], e['frame'], e['ycb_id']
        serials = e['serials']
        ext = self._ext(e['ext_key'])

        rgbs, gts, Ks, Rs, ts = [], [], [], [], []
        for s in serials:
            rgb_t, gt_t, K = self._load_view(cap, s, frame, ycb_id)
            R_s, t_s = ext[s]
            R_w2c, t_w2c = as_w2c(R_s, t_s, invert=True)   # stored is cam->world
            rgbs.append(rgb_t); gts.append(gt_t); Ks.append(K)
            Rs.append(torch.from_numpy(R_w2c).float())
            ts.append(torch.from_numpy(t_w2c).float())

        out = {
            'rgb': torch.stack(rgbs), 'gt': torch.stack(gts),         # [V,3,S,S],[V,1,S,S]
            'K': torch.stack(Ks), 'R': torch.stack(Rs), 't': torch.stack(ts),
            'image_hw': (self.S, self.S),
            'ycb_id': ycb_id, 'capture': cap, 'frame': frame,
        }
        cad_rgb, cad_m = self._load_cad(e['obj_dir'])
        if cad_rgb is not None:
            out['cad_rgb'] = cad_rgb; out['cad_mask'] = cad_m            # [3,S,S],[1,S,S]
        return out


# ---------------------------------------------------------------- CLI / self-test
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--root', required=True); b.add_argument('--subjects', nargs='*')
    b.add_argument('--frame_step', type=int, default=5); b.add_argument('--out', required=True)
    bj = sub.add_parser('build_json')       # official s0 split
    bj.add_argument('--root', required=True)
    bj.add_argument('--json', required=True, help='dex_ycb_s0_{train,test}_data.json')
    bj.add_argument('--frame_step', type=int, default=1); bj.add_argument('--out', required=True)
    t = sub.add_parser('test')
    t.add_argument('--root', required=True); t.add_argument('--index', required=True)
    t.add_argument('--cad_src_root', default=None); t.add_argument('--image_size', type=int, default=256)
    a = ap.parse_args()

    if a.cmd == 'build':
        build_index(a.root, a.subjects, a.frame_step, a.out)
    elif a.cmd == 'build_json':
        build_from_json(a.root, a.json, a.out, a.frame_step)
    else:
        ds = DexYCBMultiView(a.root, a.index, a.cad_src_root, a.image_size)
        print('dataset size:', len(ds))
        item = ds[0]
        for k, v in item.items():
            if torch.is_tensor(v):
                print(f'  {k}: {tuple(v.shape)} {v.dtype}')
            else:
                print(f'  {k}: {v}')
        # epipolar sanity on loaded calibration: line from view0 obj-centroid should
        # pass near view1..'s object centroid (reuses fundamental from the fusion module)
        from mv_consistent_mask.nets.epipolar_fusion import fundamental_matrices
        Fmat = fundamental_matrices(item['K'], item['R'], item['t'])
        gt = item['gt'][:, 0].numpy()
        ys, xs = np.where(gt[0] > 0)
        if len(xs):
            p = np.array([xs.mean(), ys.mean(), 1.0])
            errs = []
            for j in range(1, gt.shape[0]):
                yy, xx = np.where(gt[j] > 0)
                if not len(xx):
                    continue
                a_, b_, c_ = (Fmat[0, j].numpy() @ p)
                d = abs(a_ * xx.mean() + b_ * yy.mean() + c_) / (np.hypot(a_, b_) + 1e-9)
                errs.append(d)
            print(f'  epipolar mean err in resized space: {np.mean(errs):.2f} px '
                  f'(should be small, ~few px)')
