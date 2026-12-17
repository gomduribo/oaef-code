# coding=utf-8
"""Re-render GSO Replicator scenes from N NEW cameras (route B).

Each original scene keeps its full definition in states.json (per-object
transform_matrix_world, row-vector USD convention) and the GSO assets live
locally (objects/<name>/meshes/model.obj + texture.png). This script rebuilds
every scene with nvdiffrast and renders --n_views cameras on a ring around the
clutter, writing the SAME folder format as the original Isaac Replicator
output so gso_dataset.py / build_mo read it UNCHANGED:

  <out_root>/<batch>/<usd>/scene_XXXXXXXX/scene-nvdr/RenderProduct_00/
      rgb/rgb_000000.png
      instance_segmentation/instance_segmentation_000000.png
      instance_segmentation/instance_segmentation_mapping_000000.json
      camera_params/camera_params_000000.json
  <out_root>/objects -> symlink to <gso_root>/objects   (CAD templates + build_mo)

Conventions (mirrors gso_dataset.py reader + nvdr_view.py renderer):
  - verts_world = [v|1] @ transform_matrix_world       (row-vector USD)
  - K: fx=f/ax*W, fy=f/ay*H, cx=W/2, cy=H/2
  - cameraViewTransform stored s.t. A = vt.reshape(4,4).T,
    R = FLIP@A[:3,:3], t = FLIP@A[:3,3]  (world->cam OpenCV), FLIP=diag(1,-1,-1)
  - clip space: y_ndc = 2v/H - 1 (y-down; nvdiffrast needs no vertical flip —
    same convention nvdr_view.py uses)

Run in the ccmp env on a GPU node, from CCMP/epi/gen_data/:

  # 1) convention self-test: re-render the ORIGINAL 2 cameras of a few scenes
  #    and IoU-check our instance seg against the original Replicator seg
  python rerender_gso.py --selftest 3

  # 2) full re-render (shardable across jobs)
  python rerender_gso.py --out_root $DATA/gso_nvdr8 \
      --n_views 8 --max_scenes 6000 [--shard 0 --num_shards 4]

  # 3) index for training
  cd .. && python gso_dataset.py build_mo --root $DATA/gso_nvdr8 \
      --out_prefix gso_nvdr8_mo

Domain note: rasterized Lambert + gradient background != original path-traced
room. GT seg/camera are exact; RGB has a domain gap by design (consensus-head
training consumes the frozen model's predictions ON these renders, so the
signal is self-consistent).
"""
import os
import sys
import json
import glob
import time
import hashlib
import argparse

import numpy as np
import cv2
import torch
import nvdiffrast.torch as dr

FLIP = np.diag([1.0, -1.0, -1.0])
# match the original Replicator camera intrinsics (640x480, fx~674 fy~737)
FOCAL, APERTURE, RES = 23.4749813079834, (22.293441772460938, 15.290800094604492), (640, 480)


# ---------------------------------------------------------------- assets
class MeshCache:
    """name -> GPU tensors {v,f,uv,n,tex}; FIFO-capped (scenes share objects)."""

    def __init__(self, objects_root, device, cap=256):
        self.root, self.dev, self.cap = objects_root, device, cap
        self.d, self.order = {}, []

    def get(self, name):
        if name in self.d:
            return self.d[name]
        path = os.path.join(self.root, name, 'meshes', 'model.obj')
        if not os.path.exists(path):
            return None
        import trimesh
        m = trimesh.load(path, force='mesh')
        # states.json transforms target the USD assets, which are the OBJ
        # normalized to a centered unit cube: longest bbox side -> [-1, 1].
        # (Reverse-engineered: raw OBJ gives bbox IoU 0.01 vs GT seg; this
        #  normalization gives 0.87 mean / 0.94 p90 across scenes+views.)
        vn = np.asarray(m.vertices, np.float32)
        ctr = (vn.max(0) + vn.min(0)) / 2
        vn = (vn - ctr) * (2.0 / (vn.max(0) - vn.min(0)).max())
        v = torch.tensor(vn, device=self.dev)
        f = torch.tensor(m.faces.astype(np.int32), device=self.dev)
        n = torch.tensor(np.asarray(m.vertex_normals, np.float32), device=self.dev)
        uv, tex = None, None
        if getattr(m.visual, 'uv', None) is not None:
            img = getattr(getattr(m.visual, 'material', None), 'image', None)
            if img is None:
                p = os.path.join(self.root, name, 'meshes', 'texture.png')
                if os.path.exists(p):
                    from PIL import Image
                    img = Image.open(p)
            if img is not None:
                t = np.array(img)[..., :3]
                # dr.texture wants v=0 at top -> flip once (same as nvdr_view)
                tex = torch.tensor(np.ascontiguousarray(t[::-1]).astype(np.float32)
                                   / 255.0, device=self.dev)
                uv = torch.tensor(np.asarray(m.visual.uv, np.float32), device=self.dev)
        e = {'v': v, 'f': f, 'n': n, 'uv': uv, 'tex': tex}
        self.d[name] = e; self.order.append(name)
        if len(self.order) > self.cap:
            self.d.pop(self.order.pop(0))
        return e


def scene_iter(gso_root):
    for st in sorted(glob.glob(os.path.join(gso_root, '*', '*', 'scene_*', 'states.json'))):
        yield os.path.dirname(st)


# ---------------------------------------------------------------- cameras
def lookat_Rt(eye, target, up=(0., 0., 1.)):
    """world->cam (OpenCV: x right, y down, z forward)."""
    f = np.asarray(target, np.float64) - eye; f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, np.float64)); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f]); return R, -R @ np.asarray(eye, np.float64)


def sample_cameras(rng, n_views, center):
    Rts = []
    az0 = rng.uniform(0, 2 * np.pi)
    for i in range(n_views):
        az = az0 + 2 * np.pi * i / n_views + rng.uniform(-0.2, 0.2)
        el = np.deg2rad(rng.uniform(25, 50))
        rad = rng.uniform(1.9, 2.8)
        eye = center + rad * np.array([np.cos(az) * np.cos(el),
                                       np.sin(az) * np.cos(el), np.sin(el)])
        tgt = center + rng.uniform(-0.06, 0.06, 3) * np.array([1, 1, 0.5])
        Rts.append(lookat_Rt(eye, tgt))
    return Rts


def cam_json(R, t, W, H):
    """camera_params dict whose reader-side roundtrip yields exactly (K,R,t)."""
    A = np.eye(4); A[:3, :3] = FLIP @ R; A[:3, 3] = FLIP @ t
    d = {'renderProductResolution': [W, H],
         'cameraFocalLength': FOCAL, 'cameraAperture': list(APERTURE),
         'cameraViewTransform': A.T.flatten().tolist(),
         'cameraModel': 'pinhole', 'metersPerSceneUnit': 1.0,
         'cameraNearFar': [0.01, 1000000.0]}
    Ar = np.array(d['cameraViewTransform']).reshape(4, 4).T          # reader math
    assert np.abs(FLIP @ Ar[:3, :3] - R).max() < 1e-9
    return d


def intrinsics(W, H):
    return np.array([[FOCAL / APERTURE[0] * W, 0, W / 2.0],
                     [0, FOCAL / APERTURE[1] * H, H / 2.0], [0, 0, 1]])


# ---------------------------------------------------------------- renderer
class SceneRenderer:
    def __init__(self, device):
        self.dev = device
        self.ctx = dr.RasterizeCudaContext()

    def build(self, objs, cache):
        """objs: [(name, Tw 4x4 row-vector)] -> concatenated world-space scene.
        Returns None if <1 object mesh available."""
        V, F, N, UV, OID, texs, names = [], [], [], [], [], [], []
        off = 0
        for name, Tw in objs:
            e = cache.get(name)
            if e is None:
                continue
            Twt = torch.tensor(Tw, dtype=torch.float32, device=self.dev)
            vh = torch.cat([e['v'], torch.ones_like(e['v'][:, :1])], 1)
            V.append((vh @ Twt)[:, :3])
            N.append(torch.nn.functional.normalize(e['n'] @ Twt[:3, :3], dim=-1))
            F.append(e['f'] + off); off += e['v'].shape[0]
            UV.append(e['uv'] if e['uv'] is not None
                      else torch.zeros_like(e['v'][:, :2]))
            OID.append(torch.full((e['f'].shape[0],), len(names),
                                  dtype=torch.int64, device=self.dev))
            texs.append(e['tex']); names.append(name)
        if not names:
            return None
        # floor quad at z=0 (object id -1 -> seg id 1 'UNLABELLED')
        s = 6.0
        fv = torch.tensor([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]],
                          dtype=torch.float32, device=self.dev)
        V.append(fv); UV.append(torch.zeros(4, 2, device=self.dev))
        N.append(torch.tensor([[0., 0., 1.]] * 4, device=self.dev))
        F.append(torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32,
                              device=self.dev) + off)
        OID.append(torch.full((2,), -1, dtype=torch.int64, device=self.dev))
        return {'v': torch.cat(V), 'f': torch.cat(F).contiguous(),
                'n': torch.cat(N), 'uv': torch.cat(UV),
                'oid': torch.cat(OID), 'texs': texs, 'names': names}

    @torch.no_grad()
    def render(self, sc, R, t, K, W, H, light_seed=0):
        dev = self.dev
        Rt = torch.tensor(R, dtype=torch.float32, device=dev)
        tt = torch.tensor(np.asarray(t).flatten(), dtype=torch.float32, device=dev)
        p = sc['v'] @ Rt.T + tt[None]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        z = p[:, 2].clamp(min=1e-6)
        u = fx * p[:, 0] / z + cx; v = fy * p[:, 1] / z + cy
        zn, zf = 0.05, 100.0
        z_ndc = (z * (zf + zn) - 2 * zf * zn) / (z * (zf - zn))
        clip = torch.stack([(2 * u / W - 1) * z, (2 * v / H - 1) * z,
                            z_ndc * z, z], 1)[None].contiguous()
        rast, _ = dr.rasterize(self.ctx, clip, sc['f'], resolution=(H, W))
        tri = rast[0, ..., 3].long()                       # 0 = miss, else face+1
        oid = torch.where(tri > 0, sc['oid'][(tri - 1).clamp(min=0)],
                          torch.full_like(tri, -2))       # -2 bg, -1 floor, 0.. obj

        # albedo
        uv_i, _ = dr.interpolate(sc['uv'][None].contiguous(), rast, sc['f'])
        alb = torch.full((H, W, 3), 0.7, device=dev)
        rng = np.random.RandomState(light_seed)
        alb[oid == -1] = torch.tensor([0.16, 0.15, 0.145], device=dev) \
            * float(rng.uniform(0.8, 1.3))
        for i, tex in enumerate(sc['texs']):
            m = oid == i
            if not m.any():
                continue
            if tex is None:
                continue                                   # keep 0.7 gray
            col = dr.texture(tex[None], uv_i, filter_mode='linear')[0]
            alb[m] = col[m]

        # two directional lights + ambient (world frame, per-scene jitter)
        n_i, _ = dr.interpolate(sc['n'][None].contiguous(), rast, sc['f'])
        n = torch.nn.functional.normalize(n_i[0], dim=-1)
        a1 = rng.uniform(0, 2 * np.pi)
        l1 = torch.tensor([0.45 * np.cos(a1), 0.45 * np.sin(a1), 1.0], device=dev)
        l2 = torch.tensor([-0.5 * np.cos(a1), -0.5 * np.sin(a1), 0.7], device=dev)
        l1, l2 = l1 / l1.norm(), l2 / l2.norm()
        shade = (0.45 + 0.50 * (n @ l1.float()).clamp(min=0)
                 + 0.20 * (n @ l2.float()).clamp(min=0))
        rgb = alb * shade[..., None]

        # background: soft vertical gradient (roomish warm gray)
        yy = torch.linspace(0, 1, H, device=dev)[:, None].expand(H, W)
        bg = torch.stack([0.62 - 0.25 * yy, 0.58 - 0.24 * yy, 0.52 - 0.22 * yy], -1)
        rgb = torch.where((oid >= -1)[..., None], rgb, bg).clamp(0, 1)

        seg = torch.zeros(H, W, dtype=torch.uint8, device=dev)
        seg[oid == -1] = 1
        obj_px = {}
        for i in range(len(sc['names'])):
            m = oid == i
            seg[m] = 2 + i
            obj_px[sc['names'][i]] = int(m.sum())
        return (rgb.cpu().numpy() * 255).astype(np.uint8), seg.cpu().numpy(), obj_px


# ---------------------------------------------------------------- io
def write_rp(rp_dir, rgb, seg, names, cam_d):
    for sub in ('rgb', 'instance_segmentation', 'camera_params'):
        os.makedirs(os.path.join(rp_dir, sub), exist_ok=True)
    cv2.imwrite(os.path.join(rp_dir, 'rgb', 'rgb_000000.png'),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(rp_dir, 'instance_segmentation',
                             'instance_segmentation_000000.png'), seg)
    mp = {'0': 'BACKGROUND', '1': 'UNLABELLED'}
    for i, n in enumerate(names):
        mp[str(2 + i)] = f'/World/objects/gso_{n}/model/mesh'
    json.dump(mp, open(os.path.join(rp_dir, 'instance_segmentation',
                                    'instance_segmentation_mapping_000000.json'), 'w'))
    json.dump(cam_d, open(os.path.join(rp_dir, 'camera_params',
                                       'camera_params_000000.json'), 'w'))


def orig_cams(scene_dir):
    """(K,R,t) of the ORIGINAL Replicator cameras + their seg (for selftest)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    from gso_dataset import load_camera, load_seg_mapping, scene_render_dir
    rd = scene_render_dir(scene_dir)
    out = []
    for rp in sorted(glob.glob(os.path.join(rd, 'RenderProduct*'))):
        K, R, t, (W, H) = load_camera(rp)
        seg, n2i = load_seg_mapping(rp)
        out.append({'K': K, 'R': R, 't': t, 'W': W, 'H': H, 'seg': seg, 'n2i': n2i})
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gso_root', required=True, help='Google Scanned Objects root (one dir per object)')
    ap.add_argument('--out_root', default=None, help='required unless --selftest')
    ap.add_argument('--n_views', type=int, default=8)
    ap.add_argument('--max_scenes', type=int, default=10 ** 9)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--selftest', type=int, default=0,
                    help='render the ORIGINAL cameras of N scenes and report '
                         'per-object seg IoU vs the Replicator ground truth '
                         '(validates transforms/camera/raster conventions)')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    W, H = RES
    K = intrinsics(W, H)
    cache = MeshCache(os.path.join(args.gso_root, 'objects'), args.device)
    rend = SceneRenderer(args.device)

    scenes = [s for i, s in enumerate(scene_iter(args.gso_root))
              if i % args.num_shards == args.shard][:args.max_scenes]
    print(f'{len(scenes)} scenes (shard {args.shard}/{args.num_shards})')

    # ---- selftest: exact original cameras -> IoU vs original seg ----
    if args.selftest:
        dump = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'selftest_out')
        os.makedirs(dump, exist_ok=True)
        ious = []
        for si, sd in enumerate(scenes[:args.selftest]):
            st = json.load(open(os.path.join(sd, 'states.json')))
            objs = [(n, np.array(o['transform_matrix_world']))
                    for n, o in st['objects'].items()]
            sc = rend.build(objs, cache)
            if sc is None:
                continue
            for ci, c in enumerate(orig_cams(sd)):
                Ko = c['K']
                rgb, seg, _ = rend.render(sc, c['R'], c['t'], Ko, c['W'], c['H'])
                # side-by-side: [original replicator rgb | my render | seg overlay]
                rp = sorted(glob.glob(os.path.join(sd, 'scene-*', 'RenderProduct*')))[ci]
                orig = cv2.imread(os.path.join(rp, 'rgb', 'rgb_000000.png'))
                mine = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                seg8 = ((seg.astype(np.int32) * 9) % 256).astype(np.uint8)
                segv = cv2.addWeighted(
                    mine, 0.4, cv2.applyColorMap(seg8, cv2.COLORMAP_JET), 0.6, 0)
                cv2.imwrite(os.path.join(dump, f's{si}_cam{ci}.png'),
                            np.concatenate([orig, mine, segv], 1))
                my_n2i = {n: 2 + i for i, n in enumerate(sc['names'])}
                for n, gid in c['n2i'].items():
                    if n not in my_n2i:
                        continue
                    a = seg == my_n2i[n]; b = c['seg'] == gid
                    u = (a | b).sum()
                    if u > 200:
                        iou = (a & b).sum() / u
                        ious.append(iou)
                        if iou < 0.5:
                            print(f'  LOW {os.path.basename(sd)} {n}: {iou:.3f}')
            print(f'{os.path.basename(sd)}: running mean IoU '
                  f'{np.mean(ious):.3f} (n={len(ious)})')
        print(f'SELFTEST mean IoU {np.mean(ious):.3f}, min {np.min(ious):.3f} '
              f'(>0.7 mean = conventions OK; texture-edge aliasing costs a bit)')
        return

    # ---- full re-render ----
    assert args.out_root, '--out_root required'
    os.makedirs(args.out_root, exist_ok=True)
    link = os.path.join(args.out_root, 'objects')
    if not os.path.exists(link):
        os.symlink(os.path.join(args.gso_root, 'objects'), link)
    t0, done = time.time(), 0
    for sd in scenes:
        rel = os.path.relpath(sd, args.gso_root)
        out_sd = os.path.join(args.out_root, rel)
        rd = os.path.join(out_sd, 'scene-nvdr')
        if os.path.exists(os.path.join(rd, f'RenderProduct_{args.n_views - 1:02d}',
                                       'rgb', 'rgb_000000.png')):
            done += 1; continue                            # resume
        st = json.load(open(os.path.join(sd, 'states.json')))
        objs = [(n, np.array(o['transform_matrix_world']))
                for n, o in st['objects'].items()]
        sc = rend.build(objs, cache)
        if sc is None:
            continue
        seed = int(hashlib.md5(rel.encode()).hexdigest()[:8], 16)
        rng = np.random.RandomState(seed)
        centers = np.array([o['translation'] for o in st['objects'].values()])
        center = np.array([centers[:, 0].mean(), centers[:, 1].mean(), 0.12])
        for vi, (R, t) in enumerate(sample_cameras(rng, args.n_views, center)):
            rgb, seg, _ = rend.render(sc, R, t, K, W, H, light_seed=seed + vi)
            write_rp(os.path.join(rd, f'RenderProduct_{vi:02d}'),
                     rgb, seg, sc['names'], cam_json(R, t, W, H))
        done += 1
        if done % 20 == 0:
            dt = (time.time() - t0) / max(done, 1)
            print(f'  {done}/{len(scenes)} scenes ({dt:.1f}s/scene, '
                  f'eta {(len(scenes) - done) * dt / 3600:.1f}h)')
    print(f'done: {done} scenes -> {args.out_root}')
    print('next: cd .. && python gso_dataset.py build_mo '
          f'--root {args.out_root} --out_prefix gso_nvdr{args.n_views}_mo')


if __name__ == '__main__':
    main()
