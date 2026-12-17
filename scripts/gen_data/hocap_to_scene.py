# coding=utf-8
"""HO-Cap's object-detection test split -> scene directories the DexYCB eval reads.

HO-Cap (Wang et al., NeurIPS 2025 D&B) films hands and objects with 8 fixed
RealSense cameras (plus a HoloLens, not used here). Its ODET test split
(config/hocap_odet.json) is 1,542 (sequence, frame) moments, each seen by all 8
cameras -- the multi-view sample this eval wants. The pre-split download
hocap_odet_coco.zip holds those images as
test/sub{SS}_seq{QQ}_cam{CC}_frame{FFFFFF}.jpg and their object masks as COCO
RLE in annotations/instances_testHOCap.json (category = object, hands excluded;
the toolkit drops masks under 10 px).

One sequence becomes one scene, its test frames the scene's frames, as with
DexYCB. Cameras are named by serial in hocap_info.yaml's order (cam index 0..7).
calibration.yaml: K from calibration/intrinsics/<serial>.yaml (colour stream;
the small lens distortion is ignored), T = world->camera in metres, the inverse
of the toolkit's camera->world tag_1^-1 @ extrinsics[serial]
(HOCapFactory._load_rs_cam_RTs). objects.yaml: the objects with a mask anywhere
in the sequence's test frames, ids 1..M in category order; meshes are
models/<name>/textured_mesh.obj (metres).

  python gen_data/hocap_to_scene.py --hocap_root $DATA/hocap \
      --out_root ../output/hocap_scenes
"""
import os
import re
import json
import argparse
import collections

import numpy as np
import cv2
import yaml

SERIALS = ['105322251564', '043422252387', '037522251142', '105322251225',
           '108222250342', '117222250549', '046122250168', '115422250549']
NAME_RE = re.compile(r'sub(\d+)_seq(\d+)_cam(\d+)_frame(\d+)\.jpg$')


def rle_decode(counts, h, w):
    """COCO compressed-RLE string -> bool mask [h, w] (pycocotools' rleFrString)."""
    cnts, p, s = [], 0, counts
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1f) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    flat = np.zeros(h * w, bool)
    pos, val = 0, False
    for n in cnts:
        if val:
            flat[pos:pos + n] = True
        pos += n
        val = not val
    return flat.reshape(w, h).T                      # column-major


def mat34(v):
    return np.array([v[0:4], v[4:8], v[8:12], [0, 0, 0, 1]], np.float64)


def epipolar_hit(scene, n_frames=3, n_pts=200, tol=3.0, seed=0):
    """Fraction of epipolar lines that pass within tol px of the same object's GT
    mask in another view, for T as written (world->cam) and inverted. Only the
    right convention aims the lines at the object, so the two numbers name it."""
    rng = np.random.default_rng(seed)
    cal = yaml.safe_load(open(os.path.join(scene, 'calibration.yaml')))['cameras']
    views = sorted(cal)
    frames = sorted(os.listdir(os.path.join(scene, 'gt', views[0])))[:n_frames]
    out = {}
    for inv in (False, True):
        P = {}
        for v in views:
            T = np.asarray(cal[v]['T'])
            T = np.linalg.inv(T) if inv else T
            P[v] = (np.asarray(cal[v]['K']), T[:3, :3], T[:3, 3])
        hit = tot = 0
        for f in frames:
            gts = {v: cv2.imread(os.path.join(scene, 'gt', v, f), 0) for v in views}
            for a in views:
                for b in views:
                    if a == b:
                        continue
                    (Ka, Ra, ta), (Kb, Rb, tb) = P[a], P[b]
                    R = Rb @ Ra.T
                    t = tb - R @ ta
                    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
                    F = np.linalg.inv(Kb).T @ E @ np.linalg.inv(Ka)
                    for lab in np.unique(gts[a]):
                        if lab == 0:
                            continue
                        ya, xa = np.nonzero(gts[a] == lab)
                        yb, xb = np.nonzero(gts[b] == lab)
                        if len(xa) < 50 or len(xb) < 50:
                            continue
                        i = rng.choice(len(xa), min(n_pts, len(xa)), replace=False)
                        L = F @ np.stack([xa[i], ya[i], np.ones(len(i))])          # [3,n]
                        j = rng.choice(len(xb), min(2000, len(xb)), replace=False)
                        d = np.abs(L[0][:, None] * xb[j] + L[1][:, None] * yb[j] + L[2][:, None]) \
                            / np.hypot(L[0], L[1])[:, None]
                        hit += int((d.min(1) < tol).sum())
                        tot += len(i)
        out['inverted' if inv else 'as written'] = hit / max(tot, 1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hocap_root', required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--out_root', required=True)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--check', action='store_true',
                   help='only measure the epipolar hit rate of the written scenes')
    args = p.parse_args()

    if args.check:
        for sc in sorted(os.listdir(args.out_root))[:4]:
            r = epipolar_hit(os.path.join(args.out_root, sc))
            print(f'{sc}: epipolar lines hitting the same object  ' +
                  '  '.join(f'{k} {v:.3f}' for k, v in r.items()))
        return

    R = args.hocap_root
    coco = json.load(open(os.path.join(R, 'hocap_odet_coco', 'annotations',
                                       f'instances_{args.split}HOCap.json')))
    cat_name = {c['id']: c['name'] for c in coco['categories']}
    # The masks also carry the two hands (ids 65, 66 -- RIGHT_HAND, LEFT_HAND in
    # hocap_info.yaml), which the categories leave out. They are not objects to
    # segment; their pixels stay background, and since seg_mask was one label per
    # pixel, the objects' masks already stop where a hand covers them.
    anns = collections.defaultdict(list)
    n_hand = 0
    for a in coco['annotations']:
        if a['category_id'] not in cat_name:
            n_hand += 1
            continue
        anns[a['image_id']].append(a)

    ext = yaml.safe_load(open(os.path.join(R, 'calibration', 'extrinsics',
                                           'extrinsics_20231014.yaml')))['extrinsics']
    tag_inv = np.linalg.inv(mat34(ext['tag_1']))
    cams = {}
    for s in SERIALS:
        c = yaml.safe_load(open(os.path.join(R, 'calibration', 'intrinsics', f'{s}.yaml')))['color']
        K = [[c['fx'], 0.0, c['ppx']], [0.0, c['fy'], c['ppy']], [0.0, 0.0, 1.0]]
        T = np.linalg.inv(tag_inv @ mat34(ext[s]))          # world -> camera
        cams[s] = {'K': K, 'T': T.tolist()}
    W, H = c['width'], c['height']

    # (sub, seq) -> frame -> cam -> image entry
    seqs = collections.defaultdict(lambda: collections.defaultdict(dict))
    for im in coco['images']:
        m = NAME_RE.match(im['file_name'])
        sub, seq, cam, fr = (int(g) for g in m.groups())
        seqs[(sub, seq)][fr][cam] = im

    models = os.path.join(R, 'models')
    n_scene = n_view = n_bad = 0
    for (sub, seq), frames in sorted(seqs.items()):
        scene = os.path.join(args.out_root, f'hocap_sub{sub:02d}_seq{seq:02d}')
        if os.path.exists(os.path.join(scene, 'objects.yaml')) and not args.overwrite:
            continue
        cats = sorted({a['category_id'] for f in frames.values() for im in f.values()
                       for a in anns[im['id']]})
        lab_of = {cid: i + 1 for i, cid in enumerate(cats)}
        for fr, by_cam in sorted(frames.items()):
            for ci, im in sorted(by_cam.items()):
                s = SERIALS[ci]
                for d in ('rgb', 'gt'):
                    os.makedirs(os.path.join(scene, d, s), exist_ok=True)
                dst = os.path.join(scene, 'rgb', s, f'{fr:06d}.png')
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(os.path.join(R, 'hocap_odet_coco', args.split, im['file_name']), dst)
                lab = np.zeros((im['height'], im['width']), np.uint8)
                for a in anns[im['id']]:
                    m = rle_decode(a['segmentation']['counts'], im['height'], im['width'])
                    n_bad += int(m.sum() != a['area'])         # decoder self-check
                    lab[m] = lab_of[a['category_id']]
                cv2.imwrite(os.path.join(scene, 'gt', s, f'{fr:06d}.png'), lab)
                n_view += 1
        yaml.safe_dump({'resolution': [int(W), int(H)], 'cameras': cams},
                       open(os.path.join(scene, 'calibration.yaml'), 'w'),
                       default_flow_style=None)
        objs = {lab_of[c]: {'name': cat_name[c], 'hocap_cat_id': c,
                            'mesh': f'{cat_name[c]}/textured_mesh.obj'} for c in cats}
        yaml.safe_dump({'model_dir': os.path.relpath(models, scene), 'objects': objs},
                       open(os.path.join(scene, 'objects.yaml'), 'w'),
                       default_flow_style=None)
        n_scene += 1
    print(f'{n_scene} scenes, {n_view} views -> {args.out_root}  '
          f'({n_hand} hand masks left out)'
          + (f'  ({n_bad} masks whose decoded area != COCO area)' if n_bad else ''))
    used = sorted({cat_name[a['category_id']] for v in anns.values() for a in v})
    print(f'{len(used)} objects in the split: {" ".join(used)}')


if __name__ == '__main__':
    main()
