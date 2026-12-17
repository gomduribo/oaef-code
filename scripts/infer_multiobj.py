# coding=utf-8
"""Multi-object competition inference on a REAL multi-view scene.

Given a scene (rgb/<view>/*.png + calibration.yaml + objects.yaml) and one CAD
template dir per object, run MultiViewCCMP.forward_multiobj -> per-pixel softmax
over {background, obj_1..M} -> mutually-exclusive per-object masks. Saves a
colored competition overlay per view (masks_vis/) and per-object label masks
(masks/, pixel = objects.yaml label id).

Run in the `ccmp` env, from CCMP/epi/:
  python infer_multiobj.py \
      --scene <scene dir> \
      --ckpt_path ../_ckpt_dl/best_test_miou.pth \
      --fusion_ckpt ckpts/oaef_final.pth \
      --cad_src_dirs ../output/cad_src/coffee_cup ../output/cad_src/coffee_saucer_junior \
      --n_templates 16 --image_size 256 --out_dir ../output/epi_real/cup_saucer_mo
"""
import os
import sys
import glob
import time
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
import yaml
import torch
import torch.nn.functional as F


from mv_consistent_mask.nets.ccmp import build_multiview_ccmp, ConsensusHead
from mv_consistent_mask.nets.shape_prior import ShapeDecoder
from mv_consistent_mask.nets.guided_upsampler import GuidedUpsampler
from mv_consistent_mask.nets.obj_mixer import ObjMixer
from dexycb_adapter import fundamental, as_w2c, line_pt_dist
from dexycb_dataset import NORM_MEAN, NORM_STD

# per-object overlay colors (BGR); background stays transparent
COLORS = [(0, 255, 0), (255, 80, 0), (0, 0, 255), (0, 255, 255),
          (255, 0, 255), (255, 255, 0), (0, 140, 255), (128, 0, 255)]


def norm_t(bgr_resized):
    rgb = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy((rgb - NORM_MEAN) / NORM_STD).permute(2, 0, 1)


def fill_object_holes(lab, M):
    """lab [H,W] in {0=bg,1..M}. Fill each object's enclosed holes, but only into
    background pixels (never overwrite another object)."""
    out = lab.copy()
    for m in range(1, M + 1):
        mask = (lab == m).astype(np.uint8)
        if mask.sum() == 0:
            continue
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, cnts, -1, 1, thickness=-1)   # fill outer contours
        out[(filled == 1) & (lab == 0)] = m                   # only bg holes
    return out


def load_templates(cad_dir, S, K):
    """cad_dir/rgb/NNN.png + mask/NNN.png -> cad_rgb [K,3,S,S], cad_mask [K,1,S,S]
    (K evenly-spaced templates, black background to match training)."""
    rgbs = sorted(glob.glob(os.path.join(cad_dir, 'rgb', '*.png')))
    if not rgbs:
        raise SystemExit(f'no templates in {cad_dir}/rgb')
    N = len(rgbs)
    idxs = [round(j * (N - 1) / max(K - 1, 1)) for j in range(K)] if K > 1 else [0]
    rt, mt = [], []
    for i in idxs:
        stem = os.path.basename(rgbs[i])
        bgr = cv2.resize(cv2.imread(rgbs[i]), (S, S), interpolation=cv2.INTER_AREA)
        m = cv2.imread(os.path.join(cad_dir, 'mask', stem), cv2.IMREAD_UNCHANGED)
        if m is None:
            raise SystemExit(f'missing mask for {stem} in {cad_dir}/mask')
        if m.ndim == 3:
            m = m[..., 0]
        m = cv2.resize((m > 0).astype(np.float32), (S, S), interpolation=cv2.INTER_NEAREST)
        bgr = bgr.copy(); bgr[m == 0] = 0                  # black bg (match training)
        rt.append(norm_t(bgr)); mt.append(torch.from_numpy(m)[None])
    return torch.stack(rt), torch.stack(mt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', required=True)
    p.add_argument('--ckpt_path', required=True)
    p.add_argument('--fusion_ckpt', required=True)
    p.add_argument('--no_fusion', action='store_true',
                   help='the baseline the fusion has to beat: per-view features go '
                        'straight to the mask head. Required for a checkpoint trained '
                        'with train_epi --no_fusion, whose fusion weights are untrained')
    p.add_argument('--prior_name', default='shape_prior',
                   help="a fusion_ckpt carrying a ShapeDecoder needs each object's cached "
                        "CAD surface prior; it is read from <cad_src_dir>/<prior_name>/prior.npz")
    p.add_argument('--shape_diag', action='store_true',
                   help='measure whether the ShapeDecoder engages on THIS scene (one frame, '
                        'then stop): |delta|/|enc_f| per view and the argmax area it moves. '
                        'Compare the ratio against the GSO number viz_shape_ab.py prints -- a '
                        'much smaller ratio here means the decoder is not firing on real '
                        'photos, which is a different problem from a correction that does not help.')
    p.add_argument('--no_vis', action='store_true',
                   help='skip masks_vis/ -- a colour overlay per view-frame, which is '
                        'the bulk of a run on disk. viz_compare.py redraws the same '
                        'picture from masks/ and the rgb, so nothing is lost')
    p.add_argument('--no_prior', action='store_true',
                   help='skip the CAD prior even though the checkpoint carries a '
                        'ShapeDecoder -- the paired control for the decoder, on the '
                        'same weights')
    p.add_argument('--prior_dirs', nargs='+', default=None,
                   help='explicit prior dirs, one per --cad_src_dirs entry, when the caches '
                        'do not sit under the template dirs')
    p.add_argument('--cad_src_dirs', nargs='+', required=True,
                   help='one CAD template dir per object, in objects.yaml label order (1..M)')
    p.add_argument('--n_templates', type=int, default=16)
    p.add_argument('--image_size', type=int, default=256)
    p.add_argument('--n_samples', type=int, default=None,
                   help='points per epipolar line (default: the fusion checkpoint\'s, else 32)')
    p.add_argument('--views', default=None,
                   help='comma-separated camera ids to use (default: all in calibration.yaml)')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=-1)
    p.add_argument('--step', type=int, default=1)
    p.add_argument('--disp', type=int, default=512)
    p.add_argument('--t_convention', choices=['world2cam', 'cam2world', 'auto'],
                   default='world2cam')
    p.add_argument('--bg_delta', type=float, default=0.0,
                   help='added to the background logit at inference (no retrain): '
                        'negative -> objects win more pixels (fills holes), but too low '
                        'lets background bleed into objects. Try -1..-3.')
    p.add_argument('--fill_holes', action='store_true',
                   help='post-process: fill each object mask\'s enclosed holes, but only '
                        'into BACKGROUND pixels (never overwrite another object) -> '
                        'ring/hollow masks become solid silhouettes (good for pose)')
    p.add_argument('--feat_viz', action='store_true',
                   help='save feature diagnostics to <out_dir>/feat_viz/: per '
                        '(object, view) a [rgb | corr | sim_pre | sim_post | prob] '
                        'panel isolating WHERE matching fails (raw encoder corr -> '
                        'conditioned sim -> epipolar fusion -> bg competition), '
                        'plus a one-off joint-PCA render of query+template features')
    p.add_argument('--feat_viz_every', type=int, default=1,
                   help='save diagnostics every N processed frames (default 1: all)')
    p.add_argument('--hull_feedback', action='store_true',
                   help='multi-view consensus feedback: carve a voxel grid from the '
                        'per-view softmax (log-odds fusion), reproject the consensus '
                        'into each view, ADD it to that object\'s logits (rescue-only: '
                        'positive consensus only), then re-argmax. Rescues views whose '
                        'own evidence lost to background by a hair.')
    p.add_argument('--hull_loo', action='store_true',
                   help='leave-one-out consensus: view v\'s prior is fused from the '
                        'OTHER views only (no self-echo; recommended with iters>1)')
    p.add_argument('--hull_gain', type=float, default=1.0,
                   help='feedback strength: logit += gain * consensus log-odds')
    p.add_argument('--hull_iters', type=int, default=1)
    p.add_argument('--hull_res', type=int, default=128, help='voxels per grid side')
    p.add_argument('--hull_size', type=float, default=1.0,
                   help='grid side length (calibration units)')
    p.add_argument('--hull_center', type=float, nargs=3, default=None,
                   help='grid center (default: optical-axes intersection)')
    p.add_argument('--hull_clip', type=float, default=3.0,
                   help='per-view log-odds clip (bounded veto/assent)')
    p.add_argument('--hull_agg', choices=['logodds', 'gm'], default='gm',
                   help='consensus fusion: gm = geometric-mean of probs relative to '
                        'the background level (strict AND -> TIGHT prior); logodds = '
                        'Bayesian vote (lenient to near-neutral views -> fatter prior '
                        'but keeps weaker evidence)')
    p.add_argument('--delta_gain', type=float, default=1.0,
                   help='(consensus ckpt) test-time multiplier on the ConsensusHead '
                        'residual: refined = init + g*delta. >1 amplifies a timid '
                        'head (trained on opaque data) without retraining.')
    p.add_argument('--hull_maps', action='store_true',
                   help='hull-trained fusion only: save per frame <out_dir>/hull_maps/<frame>.npz '
                        'with, per object and view on the fusion grid, h (the epipolar hull '
                        'evidence the layer used) and obj (its objectness head on the view\'s '
                        'own tokens); viz_hull_maps.py draws them next to the masks')
    p.add_argument('--depth_shared', action='store_true',
                   help='fusion samples the same 3D points on each ray in every view and takes '
                        'one softmax over depth on the view-averaged scores (no training; '
                        'EpipolarFusion.depth_shared)')
    p.add_argument('--depth_min_views', default=None,
                   help="--depth_shared: other cameras that must see a depth (int or 'half'); "
                        'default: as trained, else 1')
    p.add_argument('--depth_spacing', choices=['inverse', 'depth'], default=None,
                   help='--depth_shared: sample spacing in the range; default: as trained, else inverse')
    p.add_argument('--hull_logit', type=float, default=0.0,
                   help='hull-trained fusion only, no training: add a * logit(h) to each '
                        'object\'s mask logits (h upsampled to the mask grid, clipped to '
                        '[1e-3, 1-1e-3]) before the objects compete -- a test of whether '
                        'feeding the hull evidence to the head would help')
    p.add_argument('--hull_pairs_frames', type=int, nargs='*', default=None,
                   help='with --hull_maps: for these frame numbers also save every (i, j) '
                        'pair\'s epipolar samples and their objectness to '
                        'hull_maps/<frame>_pairs.npz (large); viz_hull_lines.py draws them')
    p.add_argument('--save_probs', action='store_true',
                   help='also save per-object softmax prob maps (uint8 PNG, 0-255 = '
                        'prob 0-1) to <out_dir>/probs/<view>/<frame>_<lid>.png — the '
                        'soft evidence BEFORE argmax, e.g. for visual-hull carving '
                        '(viz_hull.py --probs_dir)')
    p.add_argument('--indep_masks', action='store_true',
                   help='also save each object on its own, without the softmax over objects: '
                        'masks_indep/<view>/<frame>_<lid>.png = (object logit > background '
                        'logit), so objects may overlap. score_scenes.py --pred_indep scores it')
    p.add_argument('--solo_objects', action='store_true',
                   help='run the model once per object (M=1), so the cross-object decoder and '
                        'everything else never sees the other objects; masks/ is still the '
                        'softmax over the stacked per-object logits')
    p.add_argument('--capture_view', default=None,
                   help='diagnostic, one frame (--start = --end): for this view, save where '
                        'each patch\'s epipolar / ray samples land in the other views and the '
                        'weights they got, per object, to <out_dir>/capture_<view>_<frame>.npz '
                        '(viz_ray_vs_epi.py draws and scores them)')
    p.add_argument('--ray_n_samples', type=int, default=0,
                   help='depth-shared checkpoints: depth samples per ray at inference (trained '
                        'with 32). Tests whether a coarse depth grid misses small objects')
    p.add_argument('--ray_null_offset', type=float, default=0.0,
                   help='ray_hybrid checkpoints: add this to the null-slot logit (< 0 = '
                        'weaker null, more epipolar evidence kept). Tests whether the null '
                        'is what erases object parts: chunks down + strays up as it drops')
    p.add_argument('--device', default='cuda')
    p.add_argument('--io_workers', type=int, default=8,
                   help='threads for async image load/save (cv2 releases the GIL, '
                        'so io overlaps with the GPU)')
    p.add_argument('--png_compression', type=int, default=1,
                   help='cv2 PNG compression 0-9 (default 1: ~2-3x faster writes '
                        'than the cv2 default 3, slightly larger files)')
    args = p.parse_args()
    dev = torch.device(args.device)
    S = args.image_size
    for sub in ('masks_vis', 'masks'):
        pass  # created per-view below
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- calibration ----
    calib = yaml.safe_load(open(os.path.join(args.scene, 'calibration.yaml')))
    W, H = calib['resolution']
    views = list(calib['cameras'].keys())
    if args.views:
        sel = args.views.split(',')
        assert set(sel) <= set(views), f'unknown views {set(sel) - set(views)}'
        views = [v for v in views if v in sel]
    Ks, Ts = {}, {}
    for v in views:
        K = np.array(calib['cameras'][v]['K'], np.float64)
        K[0] *= S / W; K[1] *= S / H
        Ks[v] = K
        Ts[v] = np.array(calib['cameras'][v]['T'], np.float64)

    # ---- objects + templates: one class per --cad_src_dir (labels 1..M) ----
    # (extra dirs beyond the scene's objects.yaml act as distractor classes — a
    #  discrimination test: they should win ~0 pixels if not in the scene.)
    M = len(args.cad_src_dirs)
    # Templates live in <object>/<prior_name>/, so the leaf names the cache, not
    # the object -- every entry would come out "shape_prior" and the per-object
    # feat_viz dirs would land on top of each other.
    def _obj_name(d):
        d = d.rstrip('/')
        base = os.path.basename(d)
        if base in (args.prior_name, 'prior', 'shape_prior'):
            return os.path.basename(os.path.dirname(d)) or base
        return base
    names = [_obj_name(d) for d in args.cad_src_dirs]
    lids = list(range(1, M + 1))
    cad = [load_templates(d, S, args.n_templates) for d in args.cad_src_dirs]
    cad_rgb = torch.stack([c[0] for c in cad]).to(dev)     # [M,Kt,3,S,S]
    cad_mask = torch.stack([c[1] for c in cad]).to(dev)    # [M,Kt,1,S,S]
    print(f'objects (label order): {list(zip(lids, names))}')

    # ---- T convention (default world2cam; auto via frame-0 GT if requested) ----
    invert = (args.t_convention == 'cam2world')
    if args.t_convention == 'auto':
        def gt_centroid(v):
            m = cv2.imread(os.path.join(args.scene, 'masks', v, '000000.png'), cv2.IMREAD_UNCHANGED)
            if m is None:
                return None
            if m.ndim == 3:
                m = m[..., 0]
            m = cv2.resize((m > 0).astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.where(m > 0)
            return None if len(xs) == 0 else np.array([xs.mean(), ys.mean()])

        def conv_err(inv):
            c0 = gt_centroid(views[0])
            if c0 is None:
                return 1e9
            R0, t0 = as_w2c(Ts[views[0]][:3, :3], Ts[views[0]][:3, 3], inv)
            px = np.array([c0[0], c0[1], 1.0]); errs = []
            for v in views[1:]:
                c = gt_centroid(v)
                if c is None:
                    continue
                Rj, tj = as_w2c(Ts[v][:3, :3], Ts[v][:3, 3], inv)
                errs.append(line_pt_dist(fundamental(Ks[views[0]], R0, t0, Ks[v], Rj, tj) @ px, c))
            return float(np.mean(errs)) if errs else 1e9
        invert = conv_err(True) < conv_err(False)
    print(f'T convention: {"cam2world(inv)" if invert else "world2cam"}')

    Rt = {v: as_w2c(Ts[v][:3, :3], Ts[v][:3, 3], invert) for v in views}
    K_t = torch.stack([torch.from_numpy(Ks[v]).float() for v in views]).to(dev)
    R_t = torch.stack([torch.from_numpy(Rt[v][0]).float() for v in views]).to(dev)
    t_t = torch.stack([torch.from_numpy(Rt[v][1]).float() for v in views]).to(dev)

    # ---- model ----
    model = build_multiview_ccmp(ckpt_path=args.ckpt_path, image_size=S, device=dev,
                                 n_samples=args.n_samples or 32, freeze_base=True)
    model.eval()
    ck = torch.load(args.fusion_ckpt, map_location='cpu')
    # An epi_v2_b run may have trained a different fusion: --n_samples cuts each
    # line into more points, --epi_sup / --epi_gate add the `none` logit, and
    # --epi_gate also weights the source views by it -- which changes the fused
    # features, so the mask is only the run's own if the layer is rebuilt the
    # same way. Every default reproduces the layer the older runs used.
    ta = ck.get('args') or {}
    ta = ta if isinstance(ta, dict) else vars(ta)
    ns = args.n_samples or int(ta.get('n_samples', model.fusion.n_samples))
    if ns != model.fusion.n_samples or ta.get('epi_sup') or ta.get('epi_gate') \
            or ta.get('epi_template') or ta.get('epi_hull'):
        from mv_consistent_mask.nets.epipolar_fusion import EpipolarFusion
        model.fusion = EpipolarFusion(model.base.projector.out_channels, n_samples=ns,
                                      num_heads=model.fusion.nh,
                                      aux=bool(ta.get('epi_sup') or ta.get('epi_gate')),
                                      gate=bool(ta.get('epi_gate')),
                                      tmpl_dim=int(ta.get('epi_template') or 0),
                                      tmpl_in=model.base.feat_dim,
                                      tmpl_heads=int(ta.get('epi_template_heads') or 4),
                                      hull=((ta.get('hull_mode') or 'gate') if ta.get('epi_hull') else False)
                                      ).to(dev).eval()
        print(f'fusion as trained: n_samples={ns} aux={model.fusion.aux} '
              f'gate={model.fusion.gate} template={model.fusion.tmpl_dim} hull={model.fusion.hull}')
    if args.no_fusion:
        # The checkpoint of a --no_fusion run still carries a 'fusion' entry, but
        # that module was never in the graph, so those are its initial weights.
        # Loading them would run a model that was never trained and report it as
        # the arm's number, which is worse than not running the arm at all.
        model.use_fusion = False
        print('no_fusion: the mask head reads per-view features; K/R/t go unused')
    else:
        if ta.get('ray_hybrid'):                            # its two extra parameters
            model.fusion.enable_ray_hybrid()
            model.fusion.ray_null_offset = args.ray_null_offset
            print('fusion: ray_hybrid (epipolar + depth-shared, null slot), '
                  f'null offset {args.ray_null_offset:+g}')
        model.fusion.load_state_dict(ck['fusion'])
        if args.depth_shared or ta.get('depth_shared'):     # flag, or trained that way
            model.fusion.depth_shared = True
            mv = args.depth_min_views or ta.get('depth_min_views') or 1
            model.fusion.depth_min_views = mv if mv in ('half', 'half_adapt') else int(mv)
            model.fusion.depth_spacing = args.depth_spacing or ta.get('depth_spacing') or 'inverse'
            if args.ray_n_samples:      # no weights depend on n: a finer depth grid as is
                model.fusion.n_samples = args.ray_n_samples
            print(f'  min_views={model.fusion.depth_min_views} spacing={model.fusion.depth_spacing}'
                  f' n_samples={model.fusion.n_samples}')
            print('fusion: depth-shared sampling (one softmax over depth across views)')
    hull_buf = []
    hull_state = {'pairs': False, 'h_t': []}
    if args.hull_maps or args.hull_logit:
        if not getattr(model.fusion, 'hull', False):
            raise SystemExit('--hull_maps needs a fusion trained with --epi_hull')

        def _grab_hull(mod, inp, out):
            feats = inp[0]                                            # [V,C,Hf,Wf]
            V_, C_, hf, wf = feats.shape
            o = torch.sigmoid(mod.obj(feats.flatten(2).transpose(1, 2))[..., 0])  # [V,L]
            pr_all = mod.last_hull['pairs']
            mij = []                       # m_ij per ordered pair, as the layer computes it
            for q in pr_all:
                hit = torch.sigmoid(q['olog'].masked_fill(~q['valid'], -1e4).max(-1).values)
                mij.append(torch.where(q['valid'].any(-1), hit, torch.ones_like(hit)))
            mij = (torch.stack(mij).half().cpu().numpy(),
                   np.array([[q['i'], q['j']] for q in pr_all], np.int16))
            pairs = None
            if hull_state['pairs']:
                pr = mod.last_hull['pairs']
                pairs = dict(ij=np.array([[q['i'], q['j']] for q in pr], np.int16),
                             prob=torch.stack([torch.sigmoid(q['olog']) for q in pr]).half().cpu().numpy(),
                             pix=torch.stack([q['pix'] for q in pr]).half().cpu().numpy(),
                             valid=torch.stack([q['valid'] for q in pr]).cpu().numpy())
            hull_state['h_t'].append(mod.last_hull['h'].reshape(V_, hf, wf).float())
            hull_buf.append((mod.last_hull['h'].reshape(V_, hf, wf).float().cpu().numpy(),
                             o.reshape(V_, hf, wf).float().cpu().numpy(), pairs, mij))
        model.fusion.register_forward_hook(_grab_hull)
    if 'tpool' in ck:
        model.tpool.load_state_dict(ck['tpool'])
    if 'bg_bias' in ck:
        model.bg_bias.data.copy_(ck['bg_bias'].to(model.bg_bias.device))
    if 'guided_up' in ck:                   # trained with --guided_up
        model.guided_up = GuidedUpsampler(int(ck['guided_up_cfg']['ch'])).to(dev).eval()
        model.guided_up.load_state_dict(ck['guided_up'])
        print(f'guided upsampler ON <- {args.fusion_ckpt} '
              f'(width {model.guided_up.ch})')
    if 'obj_mixer' in ck:                   # trained with --obj_mixer
        oc = ck['obj_mixer_cfg']
        model.obj_mixer = ObjMixer(model.base.projector.out_channels, dim=int(oc['dim']),
                                   n_blocks=int(oc['n_blocks']),
                                   heads=int(oc['heads'])).to(dev).eval()
        model.obj_mixer.load_state_dict(ck['obj_mixer'])
        print(f'cross-object decoder ON <- {args.fusion_ckpt} ({oc["n_blocks"]} blocks)')
    if 'mask_head' in ck:                   # trained with --unfreeze_head
        model.base.final.load_state_dict(ck['mask_head'])
        print(f'mask head <- {args.fusion_ckpt} (trained, not the CCMP one)')
    use_consensus = 'consensus' in ck
    if use_consensus:                       # layer-2 head trained with --consensus_head
        model.consensus = ConsensusHead().to(dev)
        model.consensus.load_state_dict(ck['consensus'])
        model.consensus.eval()

    # Object-token checkpoint: the conditioning lives in tokens the tokenizer
    # builds from the CAD prior, so there is no cond token and no conv head. The
    # fine-tuned trunk blocks have to come back too -- on an --unfreeze_last run
    # they are most of what was trained, and loading without them silently runs
    # a differently-trained model.
    use_objtok = 'obj_tok' in ck
    if use_objtok:
        raise SystemExit('object-token checkpoints are not part of this release')
        ocfg = ck.get('obj_cfg', {})
        model.obj_tok = ObjectTokenizer(
            embed_dim=model.base.projector.out_channels,
            feat_dim=model.base.feat_dim,
            n_parts=ocfg.get('n_parts', 8),
            n_freqs=ocfg.get('n_freqs', 10),
            part_mode=ocfg.get('part_mode', 'axis')).to(dev)
        model.obj_tok.load_state_dict(ck['obj_tok'])
        model.obj_tok.eval()
        rd = ck['readout']
        model.rd_tok_norm.load_state_dict(rd['rd_tok_norm'])
        model.rd_patch_norm.load_state_dict(rd['rd_patch_norm'])
        model.rd_scale.data.copy_(rd['rd_scale'].to(dev))
        nb = 0
        if 'backbone_blocks' in ck:
            tr_args = ck.get('args') or {}
            nb = int(tr_args.get('unfreeze_last') or 0)
            if nb > 0:
                model.base.backbone.blocks[-nb:].load_state_dict(ck['backbone_blocks'])
        print(f'object tokens ON <- {args.fusion_ckpt}: n_parts='
              f'{ocfg.get("n_parts", 8)}, mode={ocfg.get("part_mode", "axis")}, '
              f'tau={float(rd["rd_scale"].exp()):.2f}, '
              + (f'last {nb} backbone blocks restored' if nb else
                 'NO fine-tuned backbone blocks in ckpt'))

    # ShapeDecoder (trained with --shape_decoder): needs the object's cached CAD
    # surface prior, so the checkpoint alone is not enough to run.
    priors = None
    if use_objtok and args.no_prior:
        raise SystemExit('--no_prior cannot apply to an object-token checkpoint: '
                         'the prior is what the tokens are built from, so there is '
                         'no model left to run without it')
    if 'shape_dec' in ck and args.no_prior:
        # The decoder-off arm of the ablation. The weights stay identical and
        # only the CAD prior is withheld, so the difference between the two runs
        # is the decoder's contribution and nothing else. Running a different
        # checkpoint that was trained without a decoder would confound that with
        # everything else that differed between the two training runs.
        print(f'shape decoder present in {args.fusion_ckpt} but --no_prior given: '
              f'running without it (paired control)')
    elif use_objtok or 'shape_dec' in ck:
        if 'shape_dec' in ck:
            cfg = ck.get('shape_cfg', {})
            model.shape_dec = ShapeDecoder(
                embed_dim=model.base.projector.out_channels,
                feat_dim=model.base.feat_dim,
                dim=cfg.get('dim', 256), n_layers=cfg.get('n_layers', 2),
                n_heads=cfg.get('n_heads', 4)).to(dev)
            model.shape_dec.load_state_dict(ck['shape_dec'])
            model.shape_dec.eval()
        pdirs = args.prior_dirs or [os.path.join(d.rstrip('/'), args.prior_name)
                                    for d in args.cad_src_dirs]
        if len(pdirs) != M:
            raise SystemExit(f'--prior_dirs needs {M} entries, got {len(pdirs)}')
        priors = []
        for d_, nm in zip(pdirs, names):
            npz = os.path.join(d_, 'prior.npz')
            if not os.path.exists(npz):
                what = ('object tokens, which are built from it'
                        if use_objtok else 'a ShapeDecoder, which cannot run without it')
                raise SystemExit(
                    f'no shape prior for "{nm}": {npz}\n'
                    f'this checkpoint carries {what}. build it from the object CAD '
                    f'mesh (the path is in '
                    f'{os.path.join(os.path.dirname(d_.rstrip("/")), "poses.json")}):\n'
                    f'  python -m mv_consistent_mask.onboarding.build_shape_prior '
                    f'--mesh <model.obj> --out {d_} --ckpt_path {args.ckpt_path} '
                    f'--image_size {S}')
            z = np.load(npz)
            priors.append((torch.from_numpy(z['P']).float().to(dev),
                           torch.from_numpy(z['F']).float().to(dev)))
        if 'shape_dec' in ck:
            print(f'shape decoder ON <- {args.fusion_ckpt} '
                  f'({sum(p_.numel() for p_ in model.shape_dec.parameters())/1e6:.2f}M), '
                  f'priors: '
                  + ', '.join(f'{nm}={tuple(pr[0].shape)}'
                              for nm, pr in zip(names, priors)))

    if args.solo_objects and (use_objtok or use_consensus or args.feat_viz):
        raise SystemExit('--solo_objects runs forward_multiobj once per object; the '
                         'object-token, consensus and --feat_viz paths do not go through it')
    print(f'loaded multiobj fusion (epoch {ck.get("epoch")})'
          + ('' if use_objtok else f', bg_bias={float(model.bg_bias):.3f}')
          + (', consensus head ON (refined forward)' if use_consensus else '')
          + (', object-token readout' if use_objtok else
             ', shape decoder ON' if priors is not None else ''))

    for v in views:
        if not args.no_vis:
            os.makedirs(os.path.join(args.out_dir, 'masks_vis', v), exist_ok=True)
        os.makedirs(os.path.join(args.out_dir, 'masks', v), exist_ok=True)
        if args.save_probs:
            os.makedirs(os.path.join(args.out_dir, 'probs', v), exist_ok=True)
        if args.indep_masks:
            os.makedirs(os.path.join(args.out_dir, 'masks_indep', v), exist_ok=True)
        if args.hull_feedback:
            os.makedirs(os.path.join(args.out_dir, 'masks_prehull', v), exist_ok=True)

    # ---- hull-feedback precompute: static voxel grid -> per-view pixel indices ----
    hull = None
    if args.hull_feedback:
        from viz_utils import auto_center
        ctr = (np.array(args.hull_center) if args.hull_center
               else auto_center({v: (Ks[v], Rt[v][0], Rt[v][1]) for v in views}))
        r_ = args.hull_res
        axg = (np.arange(r_) + 0.5) / r_ - 0.5
        g = np.stack(np.meshgrid(axg, axg, axg, indexing='ij'), -1).reshape(-1, 3)
        pts = torch.from_numpy((ctr[None] + g * args.hull_size)
                               .astype(np.float32)).to(dev)          # [N,3]
        S4 = S // 4                       # reprojection canvas: coarse (voxels are
        idx_l, idx4_l, ok_l = [], [], []  # ~4px apart at S) -> dense, then upsample
        for vi in range(len(views)):
            Xc = pts @ R_t[vi].T + t_t[vi][None]
            z = Xc[:, 2].clamp(min=1e-9)
            u = (Xc @ K_t[vi].T)[:, 0] / z
            w = (Xc @ K_t[vi].T)[:, 1] / z
            ok = (Xc[:, 2] > 1e-6) & (u >= 0) & (u < S - 1) & (w >= 0) & (w < S - 1)
            ul = u.long().clamp(0, S - 1); wl = w.long().clamp(0, S - 1)
            idx_l.append(wl * S + ul)
            idx4_l.append((wl // 4) * S4 + (ul // 4))
            ok_l.append(ok)
        hull = {'idx': torch.stack(idx_l), 'idx4': torch.stack(idx4_l),
                'ok': torch.stack(ok_l), 'S4': S4}                    # [V,N]
        hull['nv'] = hull['ok'].float().sum(0)                        # [N]
        hull['cover'] = hull['nv'] >= max(2, len(views) - 2)
        print(f'hull feedback: center {np.round(ctr, 3)}, side {args.hull_size}, '
              f'{r_}^3 voxels, gain {args.hull_gain}, iters {args.hull_iters}, '
              f'loo={args.hull_loo}')

    @torch.no_grad()
    def hull_refine(logits):
        """Log-odds consensus in the voxel grid -> per-view rescue prior added to
        the object logits. Rescue-only: only POSITIVE consensus is fed back, so
        confident correct predictions are never suppressed."""
        V, N = hull['idx'].shape
        S4 = hull['S4']
        for _ in range(args.hull_iters):
            prob = logits.softmax(1)                                  # [V,M+1,S,S]
            bias = torch.zeros(V, M, S4 * S4, device=logits.device)
            for m in range(M):
                pm = prob[:, m + 1].reshape(V, -1)
                if args.hull_agg == 'logodds':                        # Bayesian vote
                    def val(p_):
                        return torch.clamp(torch.logit(p_, eps=1e-4),
                                           -args.hull_clip, args.hull_clip)
                else:                                                 # gm: strict AND
                    def val(p_):
                        return torch.clamp(torch.log(p_.clamp(min=1e-6)),
                                           min=-args.hull_clip)
                lo = torch.stack([
                    torch.where(hull['ok'][vi], val(pm[vi][hull['idx'][vi]]),
                                torch.zeros((), device=logits.device))
                    for vi in range(V)])                              # [V,N]
                tot = lo.sum(0)
                for vi in range(V):
                    if args.hull_loo:                                 # no self-echo
                        den = (hull['nv'] - hull['ok'][vi].float()).clamp(min=1)
                        fused = (tot - lo[vi]) / den
                    else:
                        fused = tot / hull['nv'].clamp(min=1)
                    if args.hull_agg == 'gm':                         # gm is <= 0:
                        cov_v = hull['cover'] & hull['ok'][vi]        # zero = its own
                        if cov_v.any():                               # background level
                            fused = fused - fused[cov_v].median()
                    sel = hull['ok'][vi] & hull['cover'] & (fused > 0)
                    bias[vi, m].scatter_reduce_(0, hull['idx4'][vi][sel], fused[sel],
                                                reduce='amax', include_self=True)
            bias = torch.nn.functional.interpolate(bias.reshape(V, M, S4, S4),
                                                   size=(S, S), mode='bilinear',
                                                   align_corners=False)
            logits = logits.clone()
            logits[:, 1:] += args.hull_gain * bias
        return logits

    # ---- frames ----
    v0dir = os.path.join(args.scene, 'rgb', views[0])
    fids = sorted(int(os.path.splitext(f)[0]) for f in os.listdir(v0dir) if f.endswith('.png'))
    end = fids[-1] if args.end < 0 else args.end
    fids = [f for f in fids if args.start <= f <= end and (f - args.start) % args.step == 0]
    print(f'frames {fids[0]}..{fids[-1]} ({len(fids)}), M={M} objects')
    if args.capture_view:
        if len(fids) != 1 or args.solo_objects or getattr(model, 'use_fusion', True) is False:
            raise SystemExit('--capture_view: one frame (--start = --end), joint run, fusion on')
        model.fusion.capture = {'i': views.index(args.capture_view), 'out': []}

    # templates are fixed across frames -> encode each object's cond once
    with torch.no_grad():
        conds_l, tpool_w = [], []
        for m in range(M):
            conds_l.append(model.encode_source(cad_rgb[m], cad_mask[m]))
            tpool_w.append(model.tpool.last_w.flatten().cpu().numpy())
        conds = torch.cat(conds_l, 0)                      # [M,C,1,1]
        # an object-aware fusion also reads each object's dense template tokens;
        # they are as fixed across frames as the conds, so they are taken once
        tcap = int(ta.get('epi_template_max', 0) or 0)
        tmpls = ([model.template_tokens(cad_rgb[m], cad_mask[m], max_tokens=tcap)
                  for m in range(M)]
                 if getattr(model.fusion, 'tmpl_dim', 0) else None)

    def save_tpool_viz():
        """Template-attention strips: the K template renders of each object with
        the TemplatePool weight printed+barred on each. NOTE these weights come
        from a GLOBAL learned query — one vector per object, identical for every
        camera view/frame ("which templates the pooling relies on"), NOT a
        per-view template-similarity."""
        for m in range(M):
            w = tpool_w[m]
            tiles = []
            for k in range(cad_rgb.shape[1]):
                im = (cad_rgb[m, k].cpu().permute(1, 2, 0).numpy()
                      * NORM_STD + NORM_MEAN).clip(0, 1)
                im = cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                im = cv2.resize(im, (192, 192), interpolation=cv2.INTER_AREA)
                bar = int(188 * float(w[k]) / max(float(w.max()), 1e-9))
                cv2.rectangle(im, (2, 186), (2 + bar, 191), (0, 255, 0), -1)
                cv2.rectangle(im, (0, 0), (110, 22), (0, 0, 0), -1)
                cv2.putText(im, f'#{k} {w[k]*100:.1f}%', (4, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                tiles.append(im)
            rows = [np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)]
            cv2.imwrite(os.path.join(fv['dir'], f'tpool_weights_{names[m]}.png'),
                        np.concatenate(rows, 0))
        print('tpool weights (global query, view-independent): '
              + '; '.join(f'{names[m]}: top#{int(np.argmax(tpool_w[m]))}'
                          f'={tpool_w[m].max()*100:.1f}%' for m in range(M)))

    def save_template_cloud_viz():
        """Exact-NeMO material check: sample points on the CAD surface, unproject
        the DENSE template features (the [Kt,C,32,32] maps the conditioning
        pooling normally destroys) onto them with visibility-aware gathering,
        PCA-color, save PLY + PNG. Answers: 'do the template features
        distinguish shape parts (bowl vs stem vs base)?' — the material-quality
        check for a NeMO-style cross-attention decoder."""
        import json as _json
        import trimesh
        from mv_consistent_mask.onboarding.nvdr_view import NvdrView
        for m, cad_dir in enumerate(args.cad_src_dirs):
            pj = os.path.join(cad_dir, 'poses.json')
            if not os.path.exists(pj):
                print(f'[feat_viz] no poses.json in {cad_dir} -> skip template cloud')
                continue
            meta = _json.load(open(pj))
            mesh = trimesh.load(meta['mesh'], force='mesh')
            raw_ext = float((mesh.vertices.max(0) - mesh.vertices.min(0)).max())
            scale = float(meta['extent_mm']) / max(raw_ext, 1e-9)
            P, _ = trimesh.sample.sample_surface(mesh, 4096)
            P = np.asarray(P) * scale                              # [Mp,3] mm, obj frame
            K_cad = np.array(meta['K'], np.float32)
            S_cad = int(meta['image_size'])
            n_all = len(glob.glob(os.path.join(cad_dir, 'rgb', '*.png')))
            Kt = cad_rgb.shape[1]
            idxs = ([round(j * (n_all - 1) / max(Kt - 1, 1)) for j in range(Kt)]
                    if Kt > 1 else [0])                            # = load_templates
            vmeta = {v['id']: v for v in meta['views']}
            with torch.no_grad():
                feat = model.base.encoder(cad_rgb[m])[model.base.extractor_depth]
            nvv = NvdrView(meta['mesh'], mesh_unit_scale=scale, device=str(dev))
            Pt = torch.tensor(P, dtype=torch.float32, device=dev)
            acc = torch.zeros(P.shape[0], feat.shape[1], device=dev)
            cnt = torch.zeros(P.shape[0], device=dev)
            for k, tid in enumerate(idxs):
                vm = vmeta[tid]
                R = np.array(vm['R_co'], np.float32); t = np.array(vm['t_co'], np.float32)
                _, dmap, _ = nvv.render(R, t, K_cad, S_cad, S_cad)
                dmap = torch.tensor(dmap, device=dev)
                Rt_ = torch.tensor(R, device=dev); tt_ = torch.tensor(t, device=dev)
                Xc = Pt @ Rt_.T + tt_
                z = Xc[:, 2]
                uvw = Xc @ torch.tensor(K_cad, device=dev).T
                u = uvw[:, 0] / z; w_ = uvw[:, 1] / z
                inb = (z > 0) & (u >= 0) & (u < S_cad - 1) & (w_ >= 0) & (w_ < S_cad - 1)
                dz = dmap[w_.long().clamp(0, S_cad - 1), u.long().clamp(0, S_cad - 1)]
                vis = inb & (dz > 0) & ((z - dz).abs() < torch.clamp(0.01 * z, min=3.0))
                if not bool(vis.any()):
                    continue
                grid = torch.stack([u / (S_cad - 1) * 2 - 1,
                                    w_ / (S_cad - 1) * 2 - 1], -1)[None, :, None]
                fs = F.grid_sample(feat[k:k + 1], grid,
                                   align_corners=True)[0, :, :, 0].T          # [Mp,C]
                acc[vis] += fs[vis]; cnt[vis] += 1
            keep = cnt > 0
            if not bool(keep.any()):
                print(f'[feat_viz] {names[m]}: no visible points?!'); continue
            Fp = (acc[keep] / cnt[keep, None]).cpu()
            Pk = P[keep.cpu().numpy()]
            mu = Fp.mean(0)
            _, _, Vb = torch.pca_lowrank(Fp - mu, q=3)
            proj = ((Fp - mu) @ Vb).numpy()
            lo_, hi_ = np.percentile(proj, 2, 0), np.percentile(proj, 98, 0)
            rgb01 = np.clip((proj - lo_) / (hi_ - lo_ + 1e-9), 0, 1)
            ply = os.path.join(fv['dir'], f'template_cloud_{names[m]}.ply')
            with open(ply, 'w') as fp:
                fp.write('ply\nformat ascii 1.0\n'
                         f'element vertex {len(Pk)}\n'
                         'property float x\nproperty float y\nproperty float z\n'
                         'property uchar red\nproperty uchar green\n'
                         'property uchar blue\nend_header\n')
                for (x, y, z_), c in zip(Pk, (rgb01 * 255).astype(np.uint8)):
                    fp.write(f'{x:.2f} {y:.2f} {z_:.2f} {c[0]} {c[1]} {c[2]}\n')
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(10, 5))
            for pi, (e_, a_) in enumerate([(20, -60), (70, -90)]):
                axp = fig.add_subplot(1, 2, pi + 1, projection='3d')
                axp.scatter(Pk[:, 0], Pk[:, 1], Pk[:, 2], c=rgb01, s=2)
                axp.view_init(elev=e_, azim=a_)
                axp.set_box_aspect(tuple(Pk.max(0) - Pk.min(0) + 1e-6))
                axp.set_axis_off()
            fig.suptitle(f'{names[m]} template feature cloud (PCA of unprojected '
                         f'dense features)', fontsize=10)
            fig.savefig(os.path.join(fv['dir'], f'template_cloud_{names[m]}.png'),
                        dpi=110, bbox_inches='tight')
            plt.close(fig)
            print(f'[feat_viz] template cloud {names[m]}: {int(keep.sum())}/{len(P)} pts '
                  f'(avg {float(cnt[keep].mean()):.1f} views/pt) -> {ply}')

    # ---- optional feature diagnostics (--feat_viz) ----
    fv = None
    if args.feat_viz:
        from viz_utils import heat_overlay, label, pca_rgb, diag_panel, centered_corr
        fv = {'dir': os.path.join(args.out_dir, 'feat_viz'),
              'depth': model.base.extractor_depth, 'first': True}
        os.makedirs(fv['dir'], exist_ok=True)
        save_tpool_viz()
        try:
            save_template_cloud_viz()
        except Exception as e:
            print(f'[feat_viz] template cloud viz failed ({type(e).__name__}: {e}) '
                  '— continuing without it')
        with torch.no_grad():                              # template ConvNeXt fg feats, once
            fv['tf_fg'], fv['tf_all'] = [], []             # RAW (centering at use time)
            for m in range(M):
                tfeat = model.base.encoder(cad_rgb[m])[fv['depth']]      # [Kt,C',h,w]
                tmask = F.interpolate(cad_mask[m], size=tfeat.shape[-2:], mode='nearest')
                flat = tfeat.flatten(2).transpose(1, 2)                  # [Kt,N,C']
                fv['tf_all'].append((flat, tfeat.shape[-2:]))
                fv['tf_fg'].append(flat[tmask.flatten(2).transpose(1, 2)[..., 0] > 0.5])

    @torch.no_grad()
    def run(rgb_t):
        if use_objtok:
            # no templates and no cond token on this path: the objects enter the
            # encoder as their own tokens, all in one pass
            logits = model.forward_objtok(rgb_t, priors, K_t, R_t, t_t, (S, S))
            logits[:, 0] += args.bg_delta
            return logits
        if use_consensus:
            init = model.forward_multiobj(rgb_t, cad_rgb, cad_mask, K_t, R_t, t_t,
                                          (S, S), conds=conds, priors=priors, tmpls=tmpls)
            logits = model.refine_logits(init, K_t, R_t, t_t,
                                         delta_gain=args.delta_gain)
        elif args.solo_objects:                            # one object per pass
            logits = torch.cat(
                [model.forward_multiobj(rgb_t, cad_rgb[m:m + 1], cad_mask[m:m + 1], K_t, R_t,
                                        t_t, (S, S), conds=conds[m:m + 1],
                                        priors=priors[m:m + 1] if priors else None,
                                        tmpls=tmpls[m:m + 1] if tmpls else None)[:, int(m > 0):]
                 for m in range(M)], 1)                    # [bg, obj_1..M], bg kept once
        else:
            logits = model.forward_multiobj(rgb_t, cad_rgb, cad_mask, K_t, R_t, t_t,
                                            (S, S), conds=conds, priors=priors, tmpls=tmpls)
        logits[:, 0] += args.bg_delta                      # tune bg threshold (no retrain)
        return logits                                      # [V,M+1,S,S]

    @torch.no_grad()
    def run_feats(rgb_t):
        """Same math as run(), but keeps the intermediates the panels need.
        Returns (final logits [V,M+1,S,S], viz dict of numpy maps)."""
        V = rgb_t.shape[0]
        if model.obj_mixer is not None:
            raise SystemExit('--feat_viz does not run the cross-object decoder yet; '
                             'its panels would not match the scored masks')
        pre_l, post_l, logit_l = [], [], []
        for m in range(M):
            enc, enc_f, _ = model._view_features(conds[m:m + 1], rgb_t, K_t, R_t, t_t, (S, S),
                                                 tmpl=tmpls[m] if tmpls else None)
            pre_l.append(F.cosine_similarity(enc, conds[m][None], dim=1))    # [V,h,w]
            post_l.append(F.cosine_similarity(enc_f, conds[m][None], dim=1))
            if priors is not None:            # sim_post stays post-FUSION; the head
                enc_f = enc_f + model.shape_dec(enc_f, *priors[m])   # sees enc_f'
            up = model.base.upsample_func(model.base.final(enc_f))
            if model.guided_up is not None:   # same head as run(), or the panels lie
                up = model.guided_up(up, model.guided_up.encode(rgb_t))
            logit_l.append(up)
        init = torch.cat([model.bg_bias.view(1, 1, 1, 1).expand(V, 1, S, S),
                          torch.cat(logit_l, 1)], 1)       # [V,M+1,S,S] (no bg_delta)
        viz = {'sim_pre': torch.stack(pre_l).cpu().numpy(),
               'sim_post': torch.stack(post_l).cpu().numpy()}
        if use_consensus:                                  # learned layer-2 tail
            final, cons, cover = model.refine_logits(init, K_t, R_t, t_t,
                                                     return_maps=True,
                                                     delta_gain=args.delta_gain)
            viz['cons'] = cons.transpose(0, 1).cpu().numpy()        # [M,V,S,S]
            viz['cover'] = cover[:, 0].cpu().numpy()                # [V,S,S]
            viz['prob_ref'] = (final + torch.cat(
                [torch.full_like(final[:, :1], args.bg_delta),
                 torch.zeros_like(final[:, 1:])], 1)).softmax(1)[:, 1:] \
                .transpose(0, 1).cpu().numpy()                      # [M,V,S,S]
        else:
            final = init
        init_d = init.clone(); init_d[:, 0] += args.bg_delta
        prob_init = init_d.softmax(1)
        viz['prob'] = prob_init[:, 1:].transpose(0, 1).cpu().numpy()
        # 3D hull view: voxel occupancy carved from the init probs (viz only)
        from mv_consistent_mask.nets.hull_consensus import hull_occupancy
        viz['hull3d'] = hull_occupancy(prob_init[:, 1:], K_t, R_t, t_t, S, res=64)
        if fv['first']:                                    # ConvNeXt feats: PCA only
            qf_map = model.base.encoder(rgb_t)[fv['depth']]
            viz['qf'] = qf_map.flatten(2).transpose(1, 2)  # RAW [V,N,C']
        final = final.clone(); final[:, 0] += args.bg_delta
        return final, viz

    def save_featviz_pca(viz, imgs, f):
        """One-off (first viz frame): query views + templates in ONE PCA basis —
        do glass patches land in template colors or background colors?"""
        from viz_utils import label, pca_rgb
        qf = viz['qf']
        hq = wq = int(qf.shape[1] ** 0.5)
        allf = torch.cat([qf.reshape(-1, qf.shape[-1])] + fv['tf_fg'], 0)
        mean = allf.mean(0)
        _, _, Vb = torch.pca_lowrank(allf - mean, q=3)
        proj = ((allf - mean) @ Vb).cpu().numpy()
        lo, hi = np.percentile(proj, 2, 0), np.percentile(proj, 98, 0)
        pd = os.path.join(fv['dir'], 'pca'); os.makedirs(pd, exist_ok=True)
        for vi, v in enumerate(views):
            im = cv2.resize(imgs[vi], (S, S), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(pd, f'{v}.png'),
                        np.concatenate([label(im, f'{v} | frame {f:06d}'),
                                        label(pca_rgb(qf[vi] - mean, Vb, lo, hi, hq, wq, S),
                                              'ConvNeXt PCA (joint basis)')], 1))
        for m in range(M):
            flat, (ht, wt) = fv['tf_all'][m]
            strips = []
            for k in range(min(4, flat.shape[0])):
                tim = cv2.resize(cv2.cvtColor(
                    (cad_rgb[m, k].cpu().permute(1, 2, 0).numpy()
                     * NORM_STD + NORM_MEAN).clip(0, 1).astype(np.float32),
                    cv2.COLOR_RGB2BGR), (S, S)) * 255
                strips += [label(tim.astype(np.uint8), f'{names[m]} tmpl#{k}'),
                           pca_rgb(flat[k] - mean, Vb, lo, hi, ht, wt, S)]
            cv2.imwrite(os.path.join(pd, f'templates_{names[m]}.png'),
                        np.concatenate(strips, 1))

    def save_hull3d(pts, occ, f):
        """3D geometry snapshot: camera frustums + consensus voxels + dashed
        rays (camera center -> each object's voxel centroid). Saved to
        feat_viz/hull3d/. Runs synchronously (matplotlib is not thread-safe)."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        Ks = K_t.cpu().numpy(); Rs = R_t.cpu().numpy(); ts = t_t.cpu().numpy()
        cols = [(c[2] / 255, c[1] / 255, c[0] / 255) for c in COLORS]  # BGR->RGB
        # tight bounds: camera centers + occupied voxels (kills the whitespace)
        bpts = [np.stack([-Rs[vi].T @ ts[vi] for vi in range(len(views))])]
        for m in range(M):
            if occ[m].max() > 0:
                bpts.append(pts[occ[m] > 0.35 * occ[m].max()])
        bpts = np.concatenate(bpts, 0)
        lo_, hi_ = bpts.min(0), bpts.max(0)
        pad = 0.06 * float((hi_ - lo_).max())
        fig = plt.figure(figsize=(12, 6))
        for pi, (elev, azim, ttl) in enumerate([(28, -55, 'perspective'),
                                                (80, -90, 'top-down')]):
            axp = fig.add_subplot(1, 2, pi + 1, projection='3d')
            for vi, v in enumerate(views):                 # frustums
                Rv, tv = Rs[vi], ts[vi]
                C = -Rv.T @ tv
                Ki = np.linalg.inv(Ks[vi])
                corners = []
                for (u, w_) in [(0, 0), (S, 0), (S, S), (0, S)]:
                    xc = Ki @ np.array([u, w_, 1.0]) * 0.12        # 0.12m plane
                    corners.append(Rv.T @ (xc - tv))
                for c1 in corners:
                    axp.plot(*zip(C, c1), c='gray', lw=0.5)
                loop = corners + [corners[0]]
                axp.plot(*zip(*loop), c='gray', lw=0.5)
                axp.text(*C, v[-3:], fontsize=6, color='gray')
            ctrs = []
            for m in range(M):                             # consensus voxels
                o = occ[m]
                if o.max() <= 0:
                    ctrs.append(None); continue
                sel = o > 0.35 * o.max()
                p = pts[sel]
                axp.scatter(p[:, 0], p[:, 1], p[:, 2], s=1.5, alpha=0.35,
                            c=[cols[m % len(cols)]], label=names[m] if pi == 0 else None)
                ctrs.append(p.mean(0))
            for m, c_ in enumerate(ctrs):                  # dashed rays
                if c_ is None:
                    continue
                for vi in range(len(views)):
                    C = -Rs[vi].T @ ts[vi]
                    axp.plot(*zip(C, c_), ls='--', lw=0.6,
                             c=cols[m % len(cols)], alpha=0.55)
            axp.set_title(f'{ttl} | frame {f:06d}', fontsize=9, pad=0)
            axp.view_init(elev=elev, azim=azim)
            axp.set_xlim(lo_[0] - pad, hi_[0] + pad)
            axp.set_ylim(lo_[1] - pad, hi_[1] + pad)
            axp.set_zlim(lo_[2] - pad, hi_[2] + pad)
            axp.set_box_aspect(tuple(hi_ - lo_ + 2 * pad))  # true aspect ratio
            axp.set_axis_off()                             # no grid/panes/axes
        fig.subplots_adjust(left=0, right=1, top=0.98, bottom=0.04, wspace=0)
        fig.legend(loc='lower center', ncol=M, fontsize=8, frameon=False)
        od = os.path.join(fv['dir'], 'hull3d'); os.makedirs(od, exist_ok=True)
        fig.savefig(os.path.join(od, f'frame{f:06d}.png'), dpi=110,
                    bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)

    def save_featviz(viz, imgs, f):
        """Per-frame diagnostic panels (worker thread). Row 1 (always):
        [rgb | sim_pre | sim_post | init prob]. Row 2 (consensus ckpt only):
        [rgb | LOO consensus | coverage | refined prob]."""
        from viz_utils import diag_panel, consensus_panel
        ims = [cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA) for im in imgs]
        for m in range(M):
            od = os.path.join(fv['dir'], f'frame{f:06d}', names[m])
            os.makedirs(od, exist_ok=True)
            for vi, v in enumerate(views):
                row = diag_panel(ims[vi], names[m], v, viz['sim_pre'][m, vi],
                                 viz['sim_post'][m, vi], viz['prob'][m, vi])
                if 'cons' in viz:
                    row = np.concatenate([row, consensus_panel(
                        ims[vi], names[m], v, viz['cons'][m, vi],
                        viz['cover'][vi], viz['prob_ref'][m, vi])], 0)
                cv2.imwrite(os.path.join(od, f'{v}.png'), row, PNG_OPT)

    PNG_OPT = [cv2.IMWRITE_PNG_COMPRESSION, args.png_compression]

    def load_frame(f):
        imgs = [cv2.imread(os.path.join(args.scene, 'rgb', v, f'{f:06d}.png')) for v in views]
        rgb = torch.stack([norm_t(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA))
                           for im in imgs])
        return imgs, rgb

    def save_view(lab_v, img, v, f):
        """post-process + write one view's label mask and overlay (worker thread)."""
        lab_full = cv2.resize(lab_v, (W, H), interpolation=cv2.INTER_NEAREST)
        if args.fill_holes:
            lab_full = fill_object_holes(lab_full, M)
        # label mask (pixel = objects.yaml label id; competition argmax)
        out_lab = np.zeros((H, W), np.uint8)
        for j, lid in enumerate(lids):
            out_lab[lab_full == j + 1] = lid
        cv2.imwrite(os.path.join(args.out_dir, 'masks', v, f'{f:06d}.png'), out_lab, PNG_OPT)
        # colored competition overlay
        if args.no_vis:
            return
        vis = img.copy()
        for j in range(M):
            col = np.zeros_like(vis); col[lab_full == j + 1] = COLORS[j % len(COLORS)]
            vis = cv2.addWeighted(vis, 1.0, col, 0.5, 0)
        cv2.imwrite(os.path.join(args.out_dir, 'masks_vis', v, f'{f:06d}.png'), vis, PNG_OPT)

    ex = ThreadPoolExecutor(max_workers=args.io_workers)
    pending, t_model, t_start = [], [], time.perf_counter()
    nxt = ex.submit(load_frame, fids[0])
    for i, f in enumerate(fids):
        t0 = time.perf_counter()
        imgs, rgb_cpu = nxt.result()                       # prefetched during prev GPU work
        if i + 1 < len(fids):
            nxt = ex.submit(load_frame, fids[i + 1])
        rgb_t = rgb_cpu.to(dev)
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()

        if args.shape_diag:
            if priors is None:
                raise SystemExit('--shape_diag needs a fusion_ckpt with a ShapeDecoder')
            with torch.no_grad():
                V_ = rgb_t.shape[0]
                encs = [model._view_features(conds[m:m + 1], rgb_t, K_t, R_t, t_t, (S, S),
                                             tmpl=tmpls[m] if tmpls else None)[1]
                        for m in range(M)]
                rel, l_off, l_on = [], [], []
                for m in range(M):
                    d = model.shape_dec(encs[m], *priors[m])
                    rel.append((d.flatten(1).norm(dim=1)
                                / encs[m].flatten(1).norm(dim=1)).cpu())      # [V]
                    l_off.append(model.base.upsample_func(model.base.final(encs[m])))
                    l_on.append(model.base.upsample_func(model.base.final(encs[m] + d)))
                bg = model.bg_bias.view(1, 1, 1, 1).expand(V_, 1, S, S)
                a_off = torch.cat([bg] + l_off, 1).argmax(1)
                a_on = torch.cat([bg] + l_on, 1).argmax(1)
            print(f'\n[shape_diag] frame {f} | decoder correction size, and the area it moves')
            print('  object                     view    |d|/|enc_f|      argmax px  off -> on')
            for m in range(M):
                for v in range(V_):
                    po = int((a_off[v] == m + 1).sum()); pn = int((a_on[v] == m + 1).sum())
                    g = f'{pn / po:5.2f}x' if po else '   new'
                    print(f'  {names[m][:24]:24s} {views[v]:>10s}   {float(rel[m][v]):9.4f}   '
                          f'{po:8d} -> {pn:8d}  {g}')
                print(f'  {"":24s} {"mean":>10s}   {float(rel[m].mean()):9.4f}')
            print(f'\n  mean |d|/|enc_f| over all objects/views: '
                  f'{float(torch.stack(rel).mean()):.4f}')
            print('  compare with the GSO number from viz_shape_ab.py on the same checkpoint.')
            return

        do_viz = fv is not None and (i % args.feat_viz_every == 0)
        hull_buf.clear()
        hull_state['h_t'].clear()
        hull_state['pairs'] = bool(args.hull_pairs_frames) and f in args.hull_pairs_frames
        if do_viz:
            logits, viz = run_feats(rgb_t)                 # same math + intermediates
        else:
            logits = run(rgb_t)                            # [V,M+1,S,S]
        if args.capture_view:
            recs = model.fusion.capture['out']
            if len(recs) != M:
                raise SystemExit(f'--capture_view: {len(recs)} fusion calls for {M} objects')
            sv = {'views': np.asarray(views), 'names': np.asarray(names), 'lids': np.asarray(lids),
                  'S': np.int32(S), 'frame': np.int32(f), 'ref': np.asarray(args.capture_view),
                  'P': recs[0]['P'].numpy()}
            for m, rc in enumerate(recs):
                if rc['epi']:
                    js = sorted(rc['epi'])
                    sv['epi_js'] = np.asarray(js)
                    sv[f'epi_pix_{m}'] = np.stack([rc['epi'][j][0].numpy() for j in js]).astype(np.float16)
                    sv[f'epi_valid_{m}'] = np.stack([rc['epi'][j][1].numpy() for j in js])
                    sv[f'epi_w_{m}'] = np.stack([rc['epi'][j][2].numpy() for j in js]).astype(np.float16)
                if 'ray_w' in rc:
                    sv['ray_js'] = np.asarray(rc['js'])
                    sv[f'ray_pix_{m}'] = rc['ray_pix'].numpy().astype(np.float16)
                    sv[f'ray_valid_{m}'] = rc['ray_valid'].numpy()
                    sv[f'ray_w_{m}'] = rc['ray_w'].numpy().astype(np.float16)
            cp = os.path.join(args.out_dir, f'capture_{args.capture_view}_{f:06d}.npz')
            np.savez_compressed(cp, **sv)
            print(f'capture -> {cp}')
            model.fusion.capture = None
        if args.hull_logit and hull_state['h_t']:   # one fusion call per object, label order
            hh = torch.stack(hull_state['h_t'][-M:], 1)                    # [V,M,G,G]
            hh = F.interpolate(hh, size=logits.shape[-2:], mode='bilinear',
                               align_corners=False).clamp(1e-3, 1 - 1e-3)
            logits = logits.clone()
            logits[:, 1:] += args.hull_logit * torch.log(hh / (1 - hh)).to(logits.dtype)
        prob_np = (logits.softmax(1)[:, 1:].cpu().numpy()  # pre-feedback raw evidence
                   if args.save_probs else None)
        lab_pre = None
        if hull is not None:
            lab_pre = logits.argmax(1).cpu().numpy().astype(np.uint8)
            logits = hull_refine(logits)
        lab = logits.argmax(1).cpu().numpy().astype(np.uint8)
        indep = ((logits[:, 1:] > logits[:, :1]).cpu().numpy().astype(np.uint8)
                 if args.indep_masks else None)           # [V,M,S,S], no competition
        if args.hull_maps and hull_buf:        # one fusion call per object, in label order
            os.makedirs(os.path.join(args.out_dir, 'hull_maps'), exist_ok=True)
            np.savez_compressed(os.path.join(args.out_dir, 'hull_maps', f'{f:06d}.npz'),
                                h=np.stack([b[0] for b in hull_buf[-M:]]).astype(np.float16),
                                obj=np.stack([b[1] for b in hull_buf[-M:]]).astype(np.float16),
                                mij=np.stack([b[3][0] for b in hull_buf[-M:]]),   # [M,P,L]
                                ij=hull_buf[-1][3][1],
                                labels=np.asarray(lids), views=np.asarray(views))
            if hull_state['pairs']:
                bufs = hull_buf[-M:]
                np.savez_compressed(os.path.join(args.out_dir, 'hull_maps', f'{f:06d}_pairs.npz'),
                                    ij=bufs[0][2]['ij'],
                                    prob=np.stack([b[2]['prob'] for b in bufs]),     # [M,P,L,n]
                                    pix=np.stack([b[2]['pix'] for b in bufs]),       # [M,P,L,n,2]
                                    valid=np.stack([b[2]['valid'] for b in bufs]),   # [M,P,L,n]
                                    S=np.int32(S), labels=np.asarray(lids), views=np.asarray(views))
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        t2 = time.perf_counter()
        # saves run async in worker threads, overlapped with the next frames' GPU work
        for vi, v in enumerate(views):
            pending.append(ex.submit(save_view, lab[vi], imgs[vi], v, f))
        if lab_pre is not None:
            def save_prehull(lp, f):
                for vi, v in enumerate(views):
                    lf = cv2.resize(lp[vi], (W, H), interpolation=cv2.INTER_NEAREST)
                    out_lab = np.zeros((H, W), np.uint8)
                    for j, lid in enumerate(lids):
                        out_lab[lf == j + 1] = lid
                    cv2.imwrite(os.path.join(args.out_dir, 'masks_prehull', v,
                                             f'{f:06d}.png'), out_lab, PNG_OPT)
            pending.append(ex.submit(save_prehull, lab_pre, f))
        if indep is not None:
            def save_indep(ind, f):
                for vi, v in enumerate(views):
                    for j, lid in enumerate(lids):
                        cv2.imwrite(os.path.join(args.out_dir, 'masks_indep', v,
                                                 f'{f:06d}_{lid}.png'),
                                    cv2.resize(ind[vi, j], (W, H), interpolation=cv2.INTER_NEAREST),
                                    PNG_OPT)
            pending.append(ex.submit(save_indep, indep, f))
        if prob_np is not None:
            def save_probs_frame(pr, f):
                for vi, v in enumerate(views):
                    for j, lid in enumerate(lids):
                        cv2.imwrite(os.path.join(args.out_dir, 'probs', v,
                                                 f'{f:06d}_{lid}.png'),
                                    (pr[vi, j] * 255).astype(np.uint8), PNG_OPT)
            pending.append(ex.submit(save_probs_frame, prob_np, f))
        if do_viz:
            if fv['first']:
                save_featviz_pca(viz, imgs, f)             # one-off, needs GPU tensor
                fv['first'] = False
            viz.pop('qf', None)                            # drop GPU tensor before queueing
            if 'hull3d' in viz:
                save_hull3d(*viz.pop('hull3d'), f)         # sync (mpl not thread-safe)
            pending.append(ex.submit(save_featviz, viz, imgs, f))
        done = [p for p in pending if p.done()]
        pending = [p for p in pending if not p.done()]
        for p in done:
            p.result()                                     # surface worker exceptions
        while len(pending) > 4 * args.io_workers:          # backpressure: bound queue/RAM
            pending.pop(0).result()
        t_model.append(t2 - t1)
        print(f'  frame {f:06d}  load-wait {t1 - t0:.2f}s  model {t2 - t1:.2f}s  '
              f'save-queue {len(pending)}  (avg model {np.mean(t_model):.2f}s)')
    for p in pending:
        p.result()
    ex.shutdown(wait=True)
    wall = time.perf_counter() - t_start
    print(f'{len(fids)} frames, V={len(views)} views, M={M} objects: '
          f'avg model {np.mean(t_model):.2f}s/frame, '
          f'wall {wall:.1f}s = {wall / len(fids):.2f}s/frame (incl. async io)')
    print(f'done -> {args.out_dir}  (masks/' + ('' if args.no_vis else ' + masks_vis/') + ')  colors: '
          + ", ".join(f'{names[j]}={COLORS[j % len(COLORS)]}' for j in range(M)))


if __name__ == '__main__':
    main()
