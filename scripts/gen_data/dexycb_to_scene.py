# coding=utf-8
"""DexYCB sequences -> scene directories both pipelines can read.

CNOS takes a --scene_dir (rgb/<cam>/<frame>.png + calibration.yaml +
objects.yaml) and infer_multiobj.py takes the same thing. Going through each
side's own loader instead would let resizing, colour handling and frame choice
drift apart, and the comparison would carry that difference silently. One
directory, read by both, removes the question.

One DexYCB sequence becomes one scene: the 8 cameras are synchronised, so a
frame is already a multi-view sample, and the frames of a sequence live in the
scene together the way CNOS's --frames all expects. That also makes a sequence
the natural shard.

Frames are strided because neighbouring ones are nearly the same picture -- the
objects sit still and only the hand moves -- so every frame would mostly count
the same scene again.

All objects in the sequence are written, not just the grasped one: meta.yml's
ycb_ids lists what is actually on the table, and multi-object competition is the
setting the model runs in.

Images are symlinked as <frame>.png pointing at DexYCB's color_<frame>.jpg.
Both readers load by content, so the extension is cosmetic, and 27k copies of
the same pixels are not worth ~10 GB on a volume that has already filled once.

  python gen_data/dexycb_to_scene.py \
      --root $DATA/dexycb \
      --index index_s0_test.json --stride 3 \
      --out_root ../output/dexycb_scenes
"""
import os
import sys
import json
import argparse
import collections

import numpy as np
import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dexycb_adapter import load_yaml, get_intrinsics, get_extrinsics, as_w2c, YCB_ID2DIR


def write_objects(scene, ycb_ids, args):
    """objects.yaml in the form infer_epi_real.py and CNOS both read: meshes
    named relative to a model_dir, objects nested under `objects`. A flat
    mapping with absolute paths loads fine on our side but makes CNOS's
    renderer fail on a missing model_dir, and the comparison needs one file
    both pipelines accept."""
    models = os.path.join(args.root, 'models')
    objs = {i + 1: {'name': YCB_ID2DIR[yid], 'ycb_id': yid,
                    'mesh': os.path.join(YCB_ID2DIR[yid], args.mesh_name)}
            for i, yid in enumerate(ycb_ids)}
    yaml.safe_dump({'model_dir': os.path.relpath(models, scene), 'objects': objs},
                   open(os.path.join(scene, 'objects.yaml'), 'w'),
                   default_flow_style=None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--index', required=True, help='picks which sequences/frames')
    p.add_argument('--out_root', required=True)
    p.add_argument('--stride', type=int, default=3)
    p.add_argument('--limit', type=int, default=0, help='first N sequences')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shards', type=int, default=1)
    p.add_argument('--mesh_name', default='textured.obj',
                   help='what objects.yaml points at; CNOS renders it with pyrender')
    p.add_argument('--copy', action='store_true', help='copy images instead of symlinking')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--objects_only', action='store_true',
                   help='rewrite objects.yaml in existing scenes and touch nothing '
                        'else -- safe while a job is reading the same scenes')
    args = p.parse_args()

    entries = json.load(open(args.index))
    by_cap = collections.defaultdict(set)
    for e in entries:
        by_cap[e['capture']].add(int(e['frame']))
    caps = sorted(by_cap)
    if args.limit:
        caps = caps[:args.limit]
    caps = caps[args.shard::args.n_shards]
    print(f'{len(caps)} sequences (shard {args.shard}/{args.n_shards}), stride {args.stride}')

    n_scene = n_frame = 0
    for cap in caps:
        meta = load_yaml(os.path.join(args.root, cap, 'meta.yml'))
        serials = [str(s) for s in meta['serials']]
        ycb_ids = [int(i) for i in meta['ycb_ids']]
        frames = sorted(by_cap[cap])[::args.stride]
        scene = os.path.join(args.out_root, cap.replace('/', '__'))
        if args.objects_only:
            if os.path.isdir(scene):
                write_objects(scene, ycb_ids, args)
                n_scene += 1
            continue
        if os.path.exists(os.path.join(scene, 'objects.yaml')) and not args.overwrite:
            continue

        ext = get_extrinsics(args.root, str(meta['extrinsics']))
        cams, H, W = {}, None, None
        for s in serials:
            K = get_intrinsics(args.root, s)
            # get_extrinsics' docstring says world->cam, but the loader that has
            # been training and running the model inverts it ("stored is
            # cam->world"). The code that works is the one to trust.
            R, t = as_w2c(*ext[s], invert=True)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t
            cams[s] = {'K': K.tolist(), 'T': T.tolist()}

        for s in serials:
            os.makedirs(os.path.join(scene, 'rgb', s), exist_ok=True)
            os.makedirs(os.path.join(scene, 'gt', s), exist_ok=True)
            for f in frames:
                src = os.path.join(args.root, cap, s, f'color_{f:06d}.jpg')
                if not os.path.exists(src):
                    continue
                dst = os.path.join(scene, 'rgb', s, f'{f:06d}.png')
                if os.path.lexists(dst):
                    os.remove(dst)
                if args.copy:
                    cv2.imwrite(dst, cv2.imread(src))
                else:
                    os.symlink(os.path.abspath(src), dst)

                lab_p = os.path.join(args.root, cap, s, f'labels_{f:06d}.npz')
                seg = np.load(lab_p)['seg']
                if H is None:
                    H, W = seg.shape[:2]
                lab = np.zeros(seg.shape[:2], np.uint8)
                for i, yid in enumerate(ycb_ids):
                    lab[seg == yid] = i + 1          # objects.yaml ids are 1..M
                cv2.imwrite(os.path.join(scene, 'gt', s, f'{f:06d}.png'), lab)
                n_frame += 1

        yaml.safe_dump({'resolution': [int(W), int(H)], 'cameras': cams},
                       open(os.path.join(scene, 'calibration.yaml'), 'w'),
                       default_flow_style=None)
        write_objects(scene, ycb_ids, args)
        n_scene += 1
        if n_scene % 20 == 0:
            print(f'  {n_scene}/{len(caps)}')

    print(f'\n{n_scene} scenes, {n_frame} view-frames -> {args.out_root}')
    print('objects.yaml holds every object in the sequence, gt/ is a label map '
          'with the same ids.')


if __name__ == '__main__':
    main()
