# coding=utf-8
"""HouseCat6D -> one compact layout the multi-view loader reads, for both sources.

HouseCat6D is real: one handheld camera walks around a static table scene, so any
set of its frames is a multi-view capture of the same objects with known poses.
Two sources are converted, so the loader never has to know which one it reads:

  raw    the official train zips (scene1-10.zip ...), read straight from the zip:
         rgb/<f>.png, instance/<f>.png (visible label map, 255 = bg, values =
         meta.txt instance ids), camera_pose/<f>.txt (CAMERA-TO-WORLD, metres),
         intrinsics.txt, meta.txt (instance id, class id, name)
  bop    the BOP test split (HouseCat6D_bop/test): scene_camera.json (w2c, mm),
         scene_gt.json + mask_visib/<im>_<k>.png, models/model_registry.json names

Written per scene, everything else (depth, polarisation, NOCS, normals) dropped:

  <out>/<scene>/rgb/<frame>.jpg        RGB, original size
  <out>/<scene>/label/<frame>.png      uint8 visible label map: 0 = bg, k = objects[k-1]
  <out>/<scene>/cameras.json           {"K": 3x3, "frames": {"<frame>": {"R": w2c, "t": w2c [m]}}}
  <out>/<scene>/objects.json           [{"name", "category"}], label k = entry k-1

The camera convention was checked on scene03: projecting each object's pose
through inv(camera_pose) lands on its mask centroid within a few pixels, through
camera_pose itself it lands off the image.

  python housecat6d_prep.py raw --zip ~/data/housecat6d_raw/scene1-10.zip --out <dir>
  python housecat6d_prep.py bop --root $DATA/HouseCat6D_bop --out <dir>
"""
import io
import os
import json
import zipfile
import argparse

import numpy as np
from PIL import Image


def save_scene(out, scene, K, frames, objects, jpeg_q):
    """frames: iterable of (frame name, rgb PIL image, label uint8 array, R, t)."""
    d = os.path.join(out, scene)
    os.makedirs(os.path.join(d, 'rgb'), exist_ok=True)
    os.makedirs(os.path.join(d, 'label'), exist_ok=True)
    cams = {}
    for f, rgb, lab, R, t in frames:
        rgb.convert('RGB').save(os.path.join(d, 'rgb', f'{f}.jpg'), quality=jpeg_q)
        Image.fromarray(lab).save(os.path.join(d, 'label', f'{f}.png'))
        cams[f] = {'R': np.asarray(R).tolist(), 't': np.asarray(t).tolist()}
    json.dump({'K': np.asarray(K).tolist(), 'frames': cams},
              open(os.path.join(d, 'cameras.json'), 'w'))
    json.dump(objects, open(os.path.join(d, 'objects.json'), 'w'), indent=1)
    return len(cams)


# ---------------------------------------------------------------- raw train zips
def raw_scenes(z):
    return sorted({n.split('/')[0] for n in z.namelist() if n.split('/')[0].startswith('scene')})


def convert_raw(zip_path, out, scenes, jpeg_q):
    z = zipfile.ZipFile(zip_path)
    for s in scenes or raw_scenes(z):
        read = lambda p: z.read(f'{s}/{p}')                                   # noqa: E731
        K = np.loadtxt(io.BytesIO(read('intrinsics.txt')))
        meta = [ln.split() for ln in read('meta.txt').decode().splitlines() if ln.strip()]
        iid = [int(m[0]) for m in meta]
        objects = [{'name': m[2], 'category': m[2].split('-')[0]} for m in meta]
        names = sorted(n[len(f'{s}/rgb/'):-4] for n in z.namelist()
                       if n.startswith(f'{s}/rgb/') and n.endswith('.png'))

        def frames():
            for f in names:
                ins = np.array(Image.open(io.BytesIO(read(f'instance/{f}.png'))))
                lab = np.zeros(ins.shape, np.uint8)
                for k, i in enumerate(iid):
                    lab[ins == i] = k + 1
                c2w = np.loadtxt(io.BytesIO(read(f'camera_pose/{f}.txt')))
                w2c = np.linalg.inv(c2w)
                yield f, Image.open(io.BytesIO(read(f'rgb/{f}.png'))), lab, w2c[:3, :3], w2c[:3, 3]

        n = save_scene(out, s, K, frames(), objects, jpeg_q)
        print(f'{s}: {n} frames, {len(objects)} objects ({", ".join(o["name"] for o in objects)})')


# ---------------------------------------------------------------- BOP test split
def convert_bop(root, out, scenes, jpeg_q):
    reg = json.load(open(os.path.join(root, 'models', 'model_registry.json')))['model_to_obj_id']
    id2name = {v: k for k, v in reg.items()}
    tdir = os.path.join(root, 'test')
    for s in scenes or sorted(os.listdir(tdir)):
        d = os.path.join(tdir, s)
        cam = json.load(open(os.path.join(d, 'scene_camera.json')))
        gt = json.load(open(os.path.join(d, 'scene_gt.json')))
        oids = sorted({o['obj_id'] for v in gt.values() for o in v})
        objects = [{'name': id2name[o], 'category': id2name[o].split('-')[0]} for o in oids]
        K = np.array(cam[next(iter(cam))]['cam_K']).reshape(3, 3)

        def frames():
            for im in sorted(cam, key=int):
                f = f'{int(im):06d}'
                rgb = Image.open(os.path.join(d, 'rgb', f'{f}.png'))
                lab = np.zeros((rgb.size[1], rgb.size[0]), np.uint8)
                for k, o in enumerate(gt[im]):
                    m = np.array(Image.open(os.path.join(d, 'mask_visib', f'{f}_{k:06d}.png')))
                    lab[m > 0] = oids.index(o['obj_id']) + 1
                c = cam[im]
                yield (f, rgb, lab, np.array(c['cam_R_w2c']).reshape(3, 3),
                       np.array(c['cam_t_w2c']) / 1000.0)                     # mm -> m

        n = save_scene(out, f'test{s}', K, frames(), objects, jpeg_q)
        print(f'test{s}: {n} frames, {len(objects)} objects')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='src', required=True)
    r = sub.add_parser('raw'); r.add_argument('--zip', required=True)
    b = sub.add_parser('bop'); b.add_argument('--root', required=True)
    for p in (r, b):
        p.add_argument('--out', required=True)
        p.add_argument('--scenes', nargs='*', default=None, help='default: all in the source')
        p.add_argument('--jpeg_q', type=int, default=95)
    a = ap.parse_args()
    if a.src == 'raw':
        convert_raw(a.zip, a.out, a.scenes, a.jpeg_q)
    else:
        convert_bop(a.root, a.out, a.scenes, a.jpeg_q)
