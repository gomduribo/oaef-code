# coding=utf-8
"""DexYCB data adapter + sanity visualization for the multi-view CCMP research.

Given one capture + frame it loads all 8 views (RGB + GT object mask), renders the
grasped object's CAD as a source candidate, and — most importantly — verifies the
calibration by drawing epipolar lines (a point in a ref view -> its epipolar line
in every other view; the line must pass through the object).

Outputs (under --out_dir):
  gt_overlay.png  : 8 views with GT mask (green) + CAD render panel
  epipolar.png    : ref view (marked point) + other views with the epipolar line

Run in the `ccmp` env from CCMP/epi/:
  python dexycb_adapter.py --root $DATA/dexycb \
      --capture 20200709-subject-01/20200709_141754 --frame 30 \
      --out_dir ../output/dexycb_check
"""
import os
import argparse

import numpy as np
import cv2
import yaml

# YCB id (1-based, as in seg/meta) -> model directory name
YCB_ID2DIR = {
    1: '002_master_chef_can', 2: '003_cracker_box', 3: '004_sugar_box',
    4: '005_tomato_soup_can', 5: '006_mustard_bottle', 6: '007_tuna_fish_can',
    7: '008_pudding_box', 8: '009_gelatin_box', 9: '010_potted_meat_can',
    10: '011_banana', 11: '019_pitcher_base', 12: '021_bleach_cleanser',
    13: '024_bowl', 14: '025_mug', 15: '035_power_drill', 16: '036_wood_block',
    17: '037_scissors', 18: '040_large_marker', 19: '051_large_clamp',
    20: '052_extra_large_clamp', 21: '061_foam_brick',
}


def load_yaml(path, unsafe=True):
    # DexYCB yml files use !!python/tuple tags, so UnsafeLoader is required
    # (trusted local calibration files).
    with open(path) as f:
        return yaml.load(f, Loader=yaml.UnsafeLoader)


def get_intrinsics(root, serial):
    d = load_yaml(os.path.join(root, 'calibration', 'intrinsics',
                               f'{serial}_640x480.yml'))
    c = d['color'] if 'color' in d else d
    K = np.array([[c['fx'], 0, c['ppx']], [0, c['fy'], c['ppy']], [0, 0, 1]], np.float64)
    return K


def get_extrinsics(root, ext_key):
    """Return {serial: (R 3x3, t 3,)} world->cam (identity cam == world origin)."""
    d = load_yaml(os.path.join(root, 'calibration', f'extrinsics_{ext_key}',
                               'extrinsics.yml'), unsafe=True)['extrinsics']
    out = {}
    for serial, vals in d.items():
        m = np.array(vals, np.float64).reshape(3, 4)
        out[serial] = (m[:, :3], m[:, 3])
    return out


# The epipolar geometry now lives in the package, so the deploy runtime and the
# research scripts cannot drift apart on it. Re-exported here for the callers
# that have always imported it from this module.
from mv_consistent_mask.geometry import as_w2c, fundamental, line_pt_dist  # noqa: E402,F401


def draw_epiline(img, line, color=(0, 255, 255)):
    """Draw a*x + b*y + c = 0 across the image width."""
    h, w = img.shape[:2]
    a, b, c = line
    if abs(b) > 1e-6:
        p0 = (0, int(-c / b)); p1 = (w, int(-(c + a * w) / b))
    else:
        x = int(-c / a); p0, p1 = (x, 0), (x, h)
    cv2.line(img, p0, p1, color, 2, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--capture', required=True, help='<subject>/<session>')
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--render_cad', action='store_true',
                   help='also render the CAD source (needs nvdiffrast); off by default')
    p.add_argument('--ext_inv', choices=['auto', 'yes', 'no'], default='auto',
                   help="extrinsics convention: auto-detect, or force cam2world(yes)/world2cam(no)")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cap = os.path.join(args.root, args.capture)
    meta = load_yaml(os.path.join(cap, 'meta.yml'))
    serials = [str(s) for s in meta['serials']]
    ycb_ids = meta['ycb_ids']
    target_id = ycb_ids[meta['ycb_grasp_ind']]
    obj_dir = YCB_ID2DIR[target_id]
    print(f'capture={args.capture} frame={args.frame} | target ycb_id={target_id} '
          f'({obj_dir}) | {len(serials)} views')

    ext = get_extrinsics(args.root, str(meta['extrinsics']))

    # ---- load all views: rgb + GT mask + K + extrinsics ----
    views = []
    for s in serials:
        rgb = cv2.imread(os.path.join(cap, s, f'color_{args.frame:06d}.jpg'))
        lab = np.load(os.path.join(cap, s, f'labels_{args.frame:06d}.npz'))
        seg = lab['seg']
        gt = (seg == target_id).astype(np.uint8)
        K = get_intrinsics(args.root, s)
        R, t = ext[s]
        views.append(dict(serial=s, rgb=rgb, gt=gt, K=K, R=R, t=t))
        print(f'  {s}: gt npix={int(gt.sum())}')

    # ---- gt overlay grid ----
    panels = []
    for v in views:
        ov = v['rgb'].copy()
        col = np.zeros_like(ov); col[v['gt'] > 0] = (0, 255, 0)
        ov = cv2.addWeighted(ov, 1.0, col, 0.5, 0)
        cv2.putText(ov, v['serial'], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(ov)
    row1 = np.hstack(panels[:4]); row2 = np.hstack(panels[4:8])
    cv2.imwrite(os.path.join(args.out_dir, 'gt_overlay.png'), np.vstack([row1, row2]))

    # ---- epipolar sanity: point in ref view (GT centroid) -> lines elsewhere ----
    ref = views[0]
    ys, xs = np.where(ref['gt'] > 0)
    if len(xs) == 0:
        print('[warn] ref view has empty GT mask; pick another --frame/ref')
    else:
        px = np.array([xs.mean(), ys.mean(), 1.0])       # object centroid in ref

        # centroid of each other view's GT (target the line should hit)
        def centroid(v):
            yy, xx = np.where(v['gt'] > 0)
            return None if len(xx) == 0 else np.array([xx.mean(), yy.mean()])

        # try both extrinsics conventions, measure mean line->centroid distance
        def mean_err(invert):
            Rr, tr = as_w2c(ref['R'], ref['t'], invert)
            errs = []
            for v in views[1:]:
                c = centroid(v)
                if c is None:
                    continue
                Rj, tj = as_w2c(v['R'], v['t'], invert)
                line = fundamental(ref['K'], Rr, tr, v['K'], Rj, tj) @ px
                errs.append(line_pt_dist(line, c))
            return float(np.mean(errs)) if errs else 1e9

        e_as, e_inv = mean_err(False), mean_err(True)
        if args.ext_inv == 'auto':
            invert = e_inv < e_as
        else:
            invert = args.ext_inv == 'yes'
        print(f'epipolar mean err (px): world2cam={e_as:.1f}  cam2world={e_inv:.1f}  '
              f'-> using {"cam2world(inv)" if invert else "world2cam"}')

        Rr, tr = as_w2c(ref['R'], ref['t'], invert)
        epi_panels = []
        r = ref['rgb'].copy()
        cv2.circle(r, (int(px[0]), int(px[1])), 6, (0, 0, 255), -1)
        cv2.putText(r, f'{ref["serial"]} (ref pt)', (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        epi_panels.append(r)
        for v in views[1:]:
            Rj, tj = as_w2c(v['R'], v['t'], invert)
            line = fundamental(ref['K'], Rr, tr, v['K'], Rj, tj) @ px
            img = v['rgb'].copy()
            col = np.zeros_like(img); col[v['gt'] > 0] = (0, 255, 0)
            img = cv2.addWeighted(img, 1.0, col, 0.4, 0)
            draw_epiline(img, line)                      # yellow line should cross the object
            cv2.putText(img, v['serial'], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            epi_panels.append(img)
        er1 = np.hstack(epi_panels[:4]); er2 = np.hstack(epi_panels[4:8])
        cv2.imwrite(os.path.join(args.out_dir, 'epipolar.png'), np.vstack([er1, er2]))
        print('epipolar.png: yellow line should pass through the green object in each view')

    # ---- optional CAD source render ----
    if args.render_cad:
        from mv_consistent_mask.onboarding.nvdr_view import NvdrView
        mesh = os.path.join(args.root, 'models', obj_dir, 'textured_simple.obj')
        view = NvdrView(mesh, mesh_unit_scale=1000.0)
        verts = view.verts.detach().cpu().numpy(); c = verts.mean(0)
        ext_mm = float(np.linalg.norm(verts - c, axis=1).max()) * 2.0
        S = 512; K = np.array([[S, 0, S / 2], [0, S, S / 2], [0, 0, 1]], np.float32)
        dist = S * ext_mm / (0.6 * S)
        eye = c + np.array([0.4, -0.3, -1.0]) * dist
        z = c - eye; z /= np.linalg.norm(z)
        up = np.array([0, 1, 0], np.float32)
        x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
        R = np.stack([x, y, z], 0).astype(np.float32); t = (-R @ eye).astype(np.float32)
        rgb, _, m = view.render_torch(R, t, K, S, S)
        rgb = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(args.out_dir, 'cad_src_rgb.png'),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(args.out_dir, 'cad_src_mask.png'),
                    (m.cpu().numpy().astype(np.uint8) * 255))
        print(f'CAD render: extent(mm)={ext_mm:.1f} -> cad_src_rgb/mask.png')

    print(f'done -> {args.out_dir}')


if __name__ == '__main__':
    main()
