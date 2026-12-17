# coding=utf-8
"""Multi-view GSO (Isaac Replicator) dataset for the epipolar multi-view CCMP.

Each GSO scene = one static clutter scene rendered from 2 cameras, with per-view
RGB + instance_segmentation (GT) + camera_params (K + pose) + occlusion. A sample
picks ONE target object; its CAD templates come from objects/<name>/meshes/nvd/
(224x224 RGBA, alpha = mask), exactly like the DexYCB nvd_rgb templates.

Camera convention (verified by epipolar check, 3.8px @ 640x480):
    K:  fx=focal/aperture_x*W, fy=focal/aperture_y*H, cx=W/2, cy=H/2
    pose(world->cam, OpenCV):  A = cameraViewTransform.reshape(4,4).T
                               R = diag(1,-1,-1) @ A[:3,:3];  t = diag(1,-1,-1) @ A[:3,3]

Build object-wise train/val/test index, then train off it:
  python gso_dataset.py build --root $DATA/gso \
      --max_scenes 4000 --targets_per_scene 3 --out_prefix gso_s0
"""
import os
import re
import glob
import json
import argparse

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

# Shared with the deploy runtime so the backbone always sees the same input scale.
from mv_consistent_mask.constants import NORM_MEAN, NORM_STD  # noqa: E402,F401

FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
_PRIM = re.compile(r'gso_(.+?)/model')


def split_of(name, val_frac=0.1, test_frac=0.1):
    """Stable object-wise split by name hash (deterministic across runs)."""
    import hashlib
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 1000 / 1000.0
    if h < test_frac:
        return 'test'
    if h < test_frac + val_frac:
        return 'val'
    return 'train'


def scene_render_dir(scene_dir):
    inner = glob.glob(os.path.join(scene_dir, 'scene-*'))
    return inner[0] if inner else None


def load_camera(rp, frame=0):
    cp = json.load(open(glob.glob(os.path.join(rp, 'camera_params', f'*_{frame:06d}.json'))[0]))
    W, H = cp['renderProductResolution']
    f = cp['cameraFocalLength']; ax, ay = cp['cameraAperture']
    K = np.array([[f / ax * W, 0, W / 2.0], [0, f / ay * H, H / 2.0], [0, 0, 1]], np.float64)
    A = np.array(cp['cameraViewTransform'], np.float64).reshape(4, 4).T
    R = FLIP @ A[:3, :3]
    t = FLIP @ A[:3, 3]
    return K, R, t, (W, H)


def load_seg_mapping(rp, frame=0):
    seg = cv2.imread(glob.glob(os.path.join(rp, 'instance_segmentation',
                                            f'instance_segmentation_{frame:06d}.png'))[0],
                     cv2.IMREAD_UNCHANGED)
    mp = json.load(open(glob.glob(os.path.join(rp, 'instance_segmentation',
                                               f'*mapping_{frame:06d}.json'))[0]))
    name2id = {}
    for k, v in mp.items():
        m = _PRIM.search(v)
        if m:
            name2id[m.group(1)] = int(k)
    return seg, name2id


# ---------------------------------------------------------------- index builder
def build_index(root, max_scenes, targets_per_scene, min_px, out_prefix,
                val_frac=0.1, test_frac=0.1):
    obj_root = os.path.join(root, 'objects')
    have_mesh = set(os.listdir(obj_root))
    top = [d for d in sorted(os.listdir(root)) if d != 'objects'
           and os.path.isdir(os.path.join(root, d))]
    splits = {'train': [], 'val': [], 'test': []}
    n_scenes = 0
    for t in top:
        for sub in sorted(os.listdir(os.path.join(root, t))):
            base = os.path.join(root, t, sub)
            if not os.path.isdir(base):
                continue
            for scene_dir in sorted(glob.glob(os.path.join(base, 'scene_*'))):
                rd = scene_render_dir(scene_dir)
                if rd is None:
                    continue
                rps = sorted(glob.glob(os.path.join(rd, 'RenderProduct*')))
                if len(rps) < 2:
                    continue
                try:
                    seg0, n2i0 = load_seg_mapping(rps[0])
                    seg1, n2i1 = load_seg_mapping(rps[1])
                except Exception:
                    continue
                # objects present (>=min_px) in BOTH views and with a mesh
                cand = []
                for name in set(n2i0) & set(n2i1):
                    if name not in have_mesh:
                        continue
                    if (seg0 == n2i0[name]).sum() >= min_px and \
                       (seg1 == n2i1[name]).sum() >= min_px:
                        cand.append(name)
                cand = sorted(cand)[:targets_per_scene]
                for name in cand:
                    splits[split_of(name, val_frac, test_frac)].append(
                        {'render_dir': rd, 'rps': [os.path.basename(r) for r in rps],
                         'obj': name})
                n_scenes += 1
                if n_scenes % 200 == 0:
                    print(f'  scanned {n_scenes} scenes | '
                          f"train={len(splits['train'])} val={len(splits['val'])} "
                          f"test={len(splits['test'])}")
                if n_scenes >= max_scenes:
                    break
            if n_scenes >= max_scenes:
                break
        if n_scenes >= max_scenes:
            break
    for s, lst in splits.items():
        p = f'{out_prefix}_{s}.json'
        json.dump(lst, open(p, 'w'))
        print(f'{s}: {len(lst)} samples -> {p}')
    return splits


# ---------------------------------------------------------------- dataset
class GSOMultiView(Dataset):
    def __init__(self, index_path, objects_root, image_size=256, n_templates=1,
                 rand_templates=False, cad_view=0):
        self.entries = json.load(open(index_path))
        self.obj_root = objects_root
        self.S = image_size
        self.n_templates = int(n_templates)
        self.rand_templates = rand_templates
        self.cad_view = int(cad_view)
        self._tmpl_cache = {}

    def __len__(self):
        return len(self.entries)

    def _view(self, rp, obj):
        S = self.S
        rgb = cv2.imread(glob.glob(os.path.join(rp, 'rgb', 'rgb_000000.png'))[0])
        seg, n2i = load_seg_mapping(rp)
        H, W = rgb.shape[:2]
        gt = (seg == n2i[obj]).astype(np.uint8) if obj in n2i else np.zeros((H, W), np.uint8)
        K, R, t, _ = load_camera(rp)
        K = K.copy(); K[0] *= S / W; K[1] *= S / H
        rgb_r = cv2.cvtColor(cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_t = torch.from_numpy((rgb_r - NORM_MEAN) / NORM_STD).permute(2, 0, 1)
        gt_t = torch.from_numpy(cv2.resize(gt, (S, S), interpolation=cv2.INTER_NEAREST))[None].float()
        return (rgb_t, gt_t, torch.from_numpy(K).float(),
                torch.from_numpy(R).float(), torch.from_numpy(t).float())

    def _tmpl_indices(self, obj):
        if obj not in self._tmpl_cache:
            self._tmpl_cache[obj] = nvd_template_indices(self.obj_root, obj)
        return self._tmpl_cache[obj]

    def _load_cad(self, obj):
        return load_nvd_templates(self.obj_root, obj, self.S, self.n_templates,
                                  rand=self.rand_templates, cad_view=self.cad_view,
                                  ids=self._tmpl_indices(obj))

    def __getitem__(self, i):
        e = self.entries[i]
        rgbs, gts, Ks, Rs, ts = [], [], [], [], []
        for rpn in e['rps']:
            r = self._view(os.path.join(e['render_dir'], rpn), e['obj'])
            rgbs.append(r[0]); gts.append(r[1]); Ks.append(r[2]); Rs.append(r[3]); ts.append(r[4])
        cad_rgb, cad_mask = self._load_cad(e['obj'])
        return {'rgb': torch.stack(rgbs), 'gt': torch.stack(gts),
                'K': torch.stack(Ks), 'R': torch.stack(Rs), 't': torch.stack(ts),
                'image_hw': (self.S, self.S), 'cad_rgb': cad_rgb, 'cad_mask': cad_mask,
                'obj': e['obj']}


# ---------------------------------------------------------------- multi-object
def _split_of_scene(rd, val_frac=0.1, test_frac=0.1):
    import hashlib
    h = int(hashlib.md5(rd.encode()).hexdigest(), 16) % 1000 / 1000.0
    return 'test' if h < test_frac else ('val' if h < test_frac + val_frac else 'train')


def build_multiobj_index(root, max_scenes, min_px, out_prefix, max_objs=6, min_objs=2,
                         val_frac=0.1, test_frac=0.1):
    """One entry per SCENE with ALL objects present (>=min_px in every view, mesh
    available). Split is scene-wise. For multi-object competition training."""
    obj_root = os.path.join(root, 'objects')
    have_mesh = set(os.listdir(obj_root))
    top = [d for d in sorted(os.listdir(root)) if d != 'objects'
           and os.path.isdir(os.path.join(root, d))]
    splits = {'train': [], 'val': [], 'test': []}
    n_scenes = 0
    for t in top:
        for sub in sorted(os.listdir(os.path.join(root, t))):
            base = os.path.join(root, t, sub)
            if not os.path.isdir(base):
                continue
            for scene_dir in sorted(glob.glob(os.path.join(base, 'scene_*'))):
                rd = scene_render_dir(scene_dir)
                if rd is None:
                    continue
                rps = sorted(glob.glob(os.path.join(rd, 'RenderProduct*')))
                if len(rps) < 2:
                    continue
                try:
                    segs = [load_seg_mapping(rp) for rp in rps]
                except Exception:
                    continue
                common = set.intersection(*[set(n2i) for _, n2i in segs])
                objs = []
                for name in sorted(common):
                    if name not in have_mesh:
                        continue
                    if all((seg == n2i[name]).sum() >= min_px for seg, n2i in segs):
                        objs.append(name)
                objs = objs[:max_objs]
                if len(objs) >= min_objs:
                    splits[_split_of_scene(rd, val_frac, test_frac)].append(
                        {'render_dir': rd, 'rps': [os.path.basename(r) for r in rps],
                         'objs': objs})
                n_scenes += 1
                if n_scenes % 200 == 0:
                    print(f'  scanned {n_scenes} | train={len(splits["train"])} '
                          f'val={len(splits["val"])} test={len(splits["test"])}')
                if n_scenes >= max_scenes:
                    break
            if n_scenes >= max_scenes:
                break
        if n_scenes >= max_scenes:
            break
    for s, lst in splits.items():
        p = f'{out_prefix}_{s}.json'
        json.dump(lst, open(p, 'w'))
        print(f'{s}: {len(lst)} scenes -> {p}')
    return splits


def nvd_template_indices(obj_root, obj):
    """The view ids rendered for this object, from meshes/nvd/."""
    d = os.path.join(obj_root, obj, 'meshes', 'nvd')
    return sorted(int(f.split('_')[-1].split('.')[0]) for f in os.listdir(d)
                  if f.startswith('model_nvd_view_') and f.split('_')[-1][0].isdigit())


def load_nvd_templates(obj_root, obj, S, n_templates, rand=False, cad_view=0, ids=None):
    """GSO CAD templates -> (rgb [K,3,S,S] normalised, mask [K,1,S,S]).

    Module level because the training loader is not the only consumer: anything
    that runs the model on a GSO object has to build the same conditioning, and
    infer_multiobj.load_templates does NOT do it -- that one reads <dir>/rgb and
    <dir>/mask, which is the TRansPose/real-scene layout. GSO keeps RGBA renders
    under meshes/nvd/ and shape_prior/ holds only poses.json and prior.npz, so
    pointing load_templates at the prior dir fails with "no templates in ...".
    """
    ids = ids if ids is not None else nvd_template_indices(obj_root, obj)
    K = n_templates
    if K <= 1:
        chosen = [cad_view if cad_view in ids else ids[0]]
    elif rand:
        import random
        chosen = random.sample(ids, min(K, len(ids)))
    else:
        chosen = [ids[int(round(j * (len(ids) - 1) / max(K - 1, 1)))] for j in range(K)]
    rgbs, masks = [], []
    for idx in chosen:
        p = os.path.join(obj_root, obj, 'meshes', 'nvd', f'model_nvd_view_{idx}.png')
        rgba = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            continue
        rgb = cv2.resize(rgba[:, :, :3], (S, S), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(rgba[:, :, 3], (S, S), interpolation=cv2.INTER_NEAREST)
        rgb_t = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgbs.append(torch.from_numpy((rgb_t - NORM_MEAN) / NORM_STD).permute(2, 0, 1))
        masks.append(torch.from_numpy((alpha > 0).astype(np.float32))[None])
    if not rgbs:
        raise SystemExit(f'no nvd templates for {obj} under {obj_root}')
    return torch.stack(rgbs), torch.stack(masks)


class GSOMultiObject(GSOMultiView):
    """Multi-object competition sample: all M objects in a scene + per-view instance
    label map (0=bg, 1..M=object index). Reuses GSOMultiView loaders.

    With prior_name set, each sample also carries the object's cached shape prior
    {P, F} (see gen_data/build_shape_prior_cache.py) for the ShapeDecoder. Objects
    without a cache are skipped at index time, so a partially built cache just
    trains on the subset that has one.

    With uv_name set it also carries that object's uv targets (gen_data/
    build_uv_targets.py): where each prior point lands in each view and whether it
    is visible there. Those live beside the views rather than beside the object,
    since they describe a placement rather than a shape.
    """

    def __init__(self, *a, prior_name=None, uv_name=None, **kw):
        super().__init__(*a, **kw)
        self.prior_name = prior_name
        self.uv_name = uv_name
        if prior_name:
            keep = [e for e in self.entries
                    if all(os.path.exists(self._prior_path(o)) for o in e['objs'])]
            print(f'shape prior "{prior_name}": {len(keep)}/{len(self.entries)} scenes '
                  f'have a cache for every object')
            self.entries = keep
        if uv_name:
            keep = [e for e in self.entries
                    if all(os.path.exists(self._uv_path(e, o)) for o in e['objs'])]
            print(f'uv targets "{uv_name}": {len(keep)}/{len(self.entries)} scenes '
                  f'have a cache for every object')
            self.entries = keep

    def _prior_path(self, obj):
        return os.path.join(self.obj_root, obj, self.prior_name, 'prior.npz')

    def _uv_path(self, e, obj):
        return os.path.join(e['render_dir'], self.uv_name, f'{obj}.npz')

    def _load_prior(self, obj):
        z = np.load(self._prior_path(obj))
        return (torch.from_numpy(z['P']).float(),          # [N,3] unit box
                torch.from_numpy(z['F']).float())          # [N,C] (stored fp16)

    def _load_uv(self, e, obj):
        """-> (uv [V,N,2] in [0,1], vis [V,N] bool). Normalised coordinates, so a
        resized image needs no rescaling here and the loss is resolution-free."""
        z = np.load(self._uv_path(e, obj))
        return (torch.from_numpy(z['uv']).float(),
                torch.from_numpy(z['vis']))

    def _load_cad_fixed(self, obj):
        """_load_cad but padded/trimmed to exactly n_templates so objects stack."""
        rgb, mask = self._load_cad(obj)                    # [Kt',3,S,S],[Kt',1,S,S]
        K = max(self.n_templates, 1)
        if rgb.shape[0] < K:                               # pad by repeating last
            pad = K - rgb.shape[0]
            rgb = torch.cat([rgb, rgb[-1:].repeat(pad, 1, 1, 1)], 0)
            mask = torch.cat([mask, mask[-1:].repeat(pad, 1, 1, 1)], 0)
        return rgb[:K], mask[:K]

    def __getitem__(self, i):
        e = self.entries[i]
        objs = e['objs']
        S = self.S
        rgbs, labels, Ks, Rs, ts = [], [], [], [], []
        for rpn in e['rps']:
            rp = os.path.join(e['render_dir'], rpn)
            rgb = cv2.imread(glob.glob(os.path.join(rp, 'rgb', 'rgb_000000.png'))[0])
            seg, n2i = load_seg_mapping(rp)
            H, W = rgb.shape[:2]
            lab = np.zeros((H, W), np.uint8)               # 0 = bg
            for j, name in enumerate(objs):
                if name in n2i:
                    lab[seg == n2i[name]] = j + 1          # object index 1..M
            Kc, R, t, _ = load_camera(rp)
            Kc = Kc.copy(); Kc[0] *= S / W; Kc[1] *= S / H
            rgb_r = cv2.cvtColor(cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgbs.append(torch.from_numpy((rgb_r - NORM_MEAN) / NORM_STD).permute(2, 0, 1))
            labels.append(torch.from_numpy(
                cv2.resize(lab, (S, S), interpolation=cv2.INTER_NEAREST)).long())
            Ks.append(torch.from_numpy(Kc).float())
            Rs.append(torch.from_numpy(R).float()); ts.append(torch.from_numpy(t).float())
        cad = [self._load_cad_fixed(o) for o in objs]
        cad_rgb = torch.stack([c[0] for c in cad])         # [M,Kt,3,S,S]
        cad_mask = torch.stack([c[1] for c in cad])        # [M,Kt,1,S,S]
        return {'rgb': torch.stack(rgbs), 'label': torch.stack(labels),   # label [V,S,S]
                'K': torch.stack(Ks), 'R': torch.stack(Rs), 't': torch.stack(ts),
                'image_hw': (S, S), 'cad_rgb': cad_rgb, 'cad_mask': cad_mask,
                'objs': objs,
                **({'priors': [self._load_prior(o) for o in objs]}
                   if self.prior_name else {}),
                **({'uv_gt': [self._load_uv(e, o) for o in objs]}
                   if self.uv_name else {})}


# ---------------------------------------------------------------- CLI
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--root', required=True)
    b.add_argument('--max_scenes', type=int, default=4000)
    b.add_argument('--targets_per_scene', type=int, default=3)
    b.add_argument('--min_px', type=int, default=300)
    b.add_argument('--out_prefix', required=True)
    bm = sub.add_parser('build_mo')                     # multi-object index
    bm.add_argument('--root', required=True)
    bm.add_argument('--max_scenes', type=int, default=6000)
    bm.add_argument('--min_px', type=int, default=300)
    bm.add_argument('--max_objs', type=int, default=6)
    bm.add_argument('--min_objs', type=int, default=2)
    bm.add_argument('--out_prefix', required=True)
    t = sub.add_parser('test')
    t.add_argument('--root', required=True); t.add_argument('--index', required=True)
    t.add_argument('--image_size', type=int, default=256); t.add_argument('--n_templates', type=int, default=1)
    t.add_argument('--multiobj', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'build':
        build_index(a.root, a.max_scenes, a.targets_per_scene, a.min_px, a.out_prefix)
    elif a.cmd == 'build_mo':
        build_multiobj_index(a.root, a.max_scenes, a.min_px, a.out_prefix,
                             max_objs=a.max_objs, min_objs=a.min_objs)
    elif a.cmd == 'test' and a.multiobj:
        ds = GSOMultiObject(a.index, os.path.join(a.root, 'objects'),
                            image_size=a.image_size, n_templates=a.n_templates)
        print('multiobj dataset size:', len(ds)); it = ds[0]
        for k, v in it.items():
            print(f'  {k}: {tuple(v.shape) if torch.is_tensor(v) else v}')
        print('  label unique:', it['label'].unique().tolist())
    else:
        ds = GSOMultiView(a.index, os.path.join(a.root, 'objects'),
                          image_size=a.image_size, n_templates=a.n_templates)
        print('dataset size:', len(ds))
        it = ds[0]
        for k, v in it.items():
            print(f'  {k}: {tuple(v.shape) if torch.is_tensor(v) else v}')
        from mv_consistent_mask.nets.epipolar_fusion import fundamental_matrices
        Fm = fundamental_matrices(it['K'], it['R'], it['t'])
        gt = it['gt'][:, 0].numpy()
        ys, xs = np.where(gt[0] > 0)
        if len(xs):
            p = np.array([xs.mean(), ys.mean(), 1.0])
            yy, xx = np.where(gt[1] > 0)
            a_, b_, c_ = (Fm[0, 1].numpy() @ p)
            d = abs(a_ * xx.mean() + b_ * yy.mean() + c_) / (np.hypot(a_, b_) + 1e-9)
            print(f'  epipolar err (resized): {d:.2f} px (should be small)')
