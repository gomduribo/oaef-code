# coding=utf-8
"""Train the epipolar multi-view CCMP on DexYCB.

Base CCMP is frozen (loaded from best_test_miou.pth); only the EpipolarFusion
layer is trained by default (optionally unfreeze the last N backbone blocks).

Losses (per view): BCE + dice on the mask, BCE on the visibility (cls) head,
where the visibility target is "does this view's GT mask have >min_vis_px px".

Run in the `ccmp` env on a GPU node, from CCMP/epi/:
  python train_epi.py \
      --root $DATA/dexycb --index index_s01.json \
      --ckpt_path ../_ckpt_dl/best_test_miou.pth \
      --out_dir ../output/epi_run_s01 --image_size 256 --epochs 5
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


from mv_consistent_mask.nets.ccmp import build_multiview_ccmp, ConsensusHead
from mv_consistent_mask.nets.guided_upsampler import GuidedUpsampler
from mv_consistent_mask.nets.obj_mixer import ObjMixer
from mv_consistent_mask.nets.shape_prior import ShapeDecoder, corrupt_view_features
from mv_consistent_mask.nets.point_uv import (PointUVHead, uv_loss, symmetry_perms,
                                              centroid_baseline, uv_cls_loss)
from dexycb_dataset import DexYCBMultiView
from gso_dataset import GSOMultiView, GSOMultiObject
from train.losses import dice_loss_with_logits


def corrupt_logits(init, p, a_lo=-0.5, a_hi=0.3, min_clean=3, spatial_p=0.7):
    """Failure-mode augmentation: simulate transparent-like per-view failures.
    For each object, with prob p per view, pull the object logit toward (or past)
    the background level: obj <- bg + a*(obj-bg)+ with
      a ~ 0.3  : view sees the object faintly (loses the argmax by a hair)
      a <= 0   : view is confidently wrong (object below background)
    With prob `spatial_p` the attenuation `a` is a SMOOTH RANDOM FIELD instead of
    a scalar (coarse noise, bilinearly upsampled): parts of the object die while
    other parts survive faintly -> PATCHY partial masks, the dominant real
    transparent failure mode ("only the rim/head detected"). Otherwise a scalar
    a kills or keeps the whole view (also real: fully-dead views).
    Only the POSITIVE margin is scaled (a<0 on the negative margin would invert
    the map and spawn false positives). At least `min_clean` views per object
    stay untouched so the LOO consensus always has rescue material.
    Linear in the logits -> gradients pass through unchanged."""
    V = init.shape[0]; M = init.shape[1] - 1
    S = init.shape[-1]
    out = init.clone()
    bg = init[:, 0:1]
    for m in range(M):
        vsel = torch.rand(V, device=init.device) < p
        if int((~vsel).sum()) < min_clean:                 # keep >= min_clean clean
            keep = torch.randperm(V, device=init.device)[:min_clean]
            vsel[keep] = False
        for v in torch.nonzero(vsel).flatten().tolist():
            if float(torch.rand(())) < spatial_p:          # patchy partial failure
                g = int(torch.randint(3, 9, (1,)))         # blob scale 3..8 cells
                field = torch.rand(1, 1, g, g, device=init.device)
                a = nn.functional.interpolate(field, size=(S, S), mode='bilinear',
                                              align_corners=False)[0, 0] \
                    * (a_hi - a_lo) + a_lo                 # [S,S] in [a_lo, a_hi]
            else:                                          # whole-view failure
                a = float(torch.empty(1).uniform_(a_lo, a_hi))
            d = init[v, m + 1] - bg[v, 0]
            out[v, m + 1] = bg[v, 0] + a * d.clamp(min=0) + d.clamp(max=0)
    return out


def mo_dice_loss(logits, label):
    """Soft Dice of the competition's softmax against the label map, per (view,
    object) present in that view, averaged. CE weighs every pixel alike, so a mask
    that is right in the interior and off by a few pixels all round costs little;
    Dice is a ratio of the object's own area and so charges the rim in proportion."""
    C = logits.shape[1]
    p = logits.float().softmax(1)                                     # [V,C,S,S]
    oh = nn.functional.one_hot(label.long(), C).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((2, 3))
    den = p.sum((2, 3)) + oh.sum((2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)                            # [V,C]
    present = oh.sum((2, 3))[:, 1:] > 0                               # objects only
    return dice[:, 1:][present].mean() if present.any() else logits.sum() * 0


def boundary_band(label, C, px):
    """Pixels within px of a change of label (between objects, or object and
    background): [V,S,S] bool. Dilation minus erosion of each one-hot channel."""
    oh = nn.functional.one_hot(label.long(), C).permute(0, 3, 1, 2).float()
    k = 2 * px + 1
    dil = nn.functional.max_pool2d(oh, k, stride=1, padding=px)
    ero = -nn.functional.max_pool2d(-oh, k, stride=1, padding=px)
    return (dil - ero).sum(1) > 0


def boundary_ce(logits, label, px):
    """Cross-entropy averaged over the boundary band only. The full-image CE is
    dominated by background and object interiors, which the model already gets
    right; this term is the same loss restricted to where the outline is decided."""
    band = boundary_band(label, logits.shape[1], px)
    if not band.any():
        return logits.sum() * 0
    ce_px = nn.functional.cross_entropy(logits.float(), label.long(), reduction='none')
    return ce_px[band].mean()


def miou_multiobj(logits, label):
    """logits [V,M+1,S,S], label [V,S,S] (0=bg,1..M) -> mean IoU over present objects."""
    pred = logits.argmax(1)                              # [V,S,S]
    M = logits.shape[1] - 1
    ious = []
    for m in range(1, M + 1):
        g = (label == m)
        if g.sum() == 0:
            continue
        p = (pred == m)
        inter = (p & g).sum().item(); union = (p | g).sum().item()
        ious.append(inter / (union + 1e-6))
    return sum(ious) / max(len(ious), 1)


_BLACK = None


@torch.no_grad()
def view_templates(rgb, label, cad_rgb, cad_mask, fill=0.6, min_px=64, gen=None):
    """--tmpl_from_view: each object's template is one of the sample's own views
    instead of its CAD renders -- that view's image, square-cropped around the
    object's GT mask so it fills `fill` of the side (as the renders do), background
    black, at the same S. This is what the 1-view protocol hands the model at test
    time (infer_ccmpepi_1v.py crop_template), so training sees it too.

    rgb [V,3,S,S] (normalised), label [V,S,S] (0 = bg, m+1 = object m);
    cad_rgb [M,Kt,3,S,S] / cad_mask [M,Kt,1,S,S] -> [M,1,3,S,S] / [M,1,1,S,S].
    The source view is drawn among the views where the object has >= min_px
    pixels; an object visible in none keeps its first CAD template (it has no
    pixels to supervise anyway)."""
    global _BLACK
    import torch.nn.functional as F
    from mv_consistent_mask.constants import NORM_MEAN, NORM_STD
    if _BLACK is None or _BLACK.device != rgb.device:
        _BLACK = torch.from_numpy((0.0 - NORM_MEAN) / NORM_STD).float().view(1, 3, 1, 1).to(rgb.device)
    V, _, S, _ = rgb.shape
    M = cad_rgb.shape[0]
    out_r, out_m = [], []
    for m in range(M):
        area = (label == m + 1).flatten(1).sum(1)
        cand = torch.nonzero(area >= min_px)[:, 0].cpu()
        if len(cand) == 0:
            out_r.append(cad_rgb[m, :1].to(rgb.dtype)); out_m.append(cad_mask[m, :1].float())
            continue
        v = int(cand[torch.randint(len(cand), (1,), generator=gen)])
        mk = (label[v] == m + 1)
        ys, xs = torch.nonzero(mk, as_tuple=True)
        cy, cx = (ys.min() + ys.max()).float() / 2, (xs.min() + xs.max()).float() / 2
        side = torch.maximum(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1).float() / fill
        a = (side / S).item()
        theta = torch.tensor([[a, 0.0, ((2 * cx + 1) / S - 1).item()],
                              [0.0, a, ((2 * cy + 1) / S - 1).item()]],
                             device=rgb.device)[None]
        grid = F.affine_grid(theta, (1, 3, S, S), align_corners=False)
        img = F.grid_sample(rgb[v:v + 1].float(), grid, mode='bilinear', padding_mode='zeros',
                            align_corners=False)
        msk = F.grid_sample(mk[None, None].float(), grid, mode='nearest', padding_mode='zeros',
                            align_corners=False)
        out_r.append((img * msk + _BLACK * (1 - msk)).to(rgb.dtype)); out_m.append(msk)
    return torch.stack(out_r), torch.stack(out_m)


@torch.no_grad()
def validate_multiobj(model, val_dl, dev, max_n, consensus=False, hull_res=96,
                      corrupt=None, sym=None, tmpl_from_view=False):
    """Val mIoU. corrupt: optional fn(init_logits)->corrupted — measures RESCUE
    capability (how well the consensus path recovers artificially-failed views)."""
    model.fusion.eval(); model.tpool.eval()
    if consensus:
        model.consensus.eval()
    if model.shape_dec is not None:
        model.shape_dec.eval()
    if model.point_uv is not None:
        model.point_uv.eval()
    tot, cnt = 0.0, 0
    uv_l1 = uv_base = 0.0
    uv_n = 0
    cls_acc = {}
    sym = {} if sym is None else sym
    for i, item in enumerate(val_dl):
        if max_n and i >= max_n:
            break
        # the decoder must be in the val forward too, or val measures the model
        # without the thing being trained
        pri = ([(p_.to(dev), f_.to(dev)) for p_, f_ in item['priors']]
               if 'priors' in item else None)
        want_uv = model.point_uv is not None and 'uv_gt' in item
        if tmpl_from_view:
            # the pairwise 1-view setting, fixed per sample: views 0 and 1, each
            # object's template from one of them (seeded by the sample index)
            item = dict(item)
            for k_ in ('rgb', 'K', 'R', 't', 'label'):
                item[k_] = item[k_][:2]
            cr, cm = view_templates(item['rgb'].to(dev), item['label'].to(dev),
                                    item['cad_rgb'], item['cad_mask'],
                                    gen=torch.Generator().manual_seed(i))
            item['cad_rgb'], item['cad_mask'] = cr.cpu(), cm.cpu()
        out = model.forward_multiobj(
            item['rgb'].to(dev), item['cad_rgb'].to(dev), item['cad_mask'].to(dev),
            item['K'].to(dev), item['R'].to(dev), item['t'].to(dev), item['image_hw'],
            priors=pri, return_uv=want_uv)
        init, uvs = out if want_uv else (out, None)
        if uvs:
            # the number the run is gated on, measured where it counts: on scenes
            # the branch was not trained on
            for m, (uv_p, _, lg) in enumerate(uvs):
                g, vg = item['uv_gt'][m]
                g, vg = g.to(dev), vg.to(dev)
                if not bool(vg.any()):
                    continue
                if lg is not None:
                    # scored against the symmetry that fits best, as in training;
                    # the decoded uv below is then compared under the same one
                    _, p_, st = uv_cls_loss(lg, g, vg, *grid_of(lg),
                                            sym_for(sym, item['objs'][m], pri[m][0]))
                    g, vg = g[:, p_], vg[:, p_]
                    for k, v in st.items():
                        cls_acc[k] = cls_acc.get(k, 0.0) + v
                d = ((uv_p - g).abs().sum(-1) * vg.float()).sum() / vg.float().sum()
                uv_l1 += float(d)
                uv_base += float(centroid_baseline(g, vg))
                uv_n += 1
        if corrupt is not None:
            init = corrupt(init)
        logits = (model.refine_logits(init, item['K'].to(dev), item['R'].to(dev),
                                      item['t'].to(dev), hull_res=hull_res)
                  if consensus else init)
        tot += miou_multiobj(logits.float().cpu(), item['label']); cnt += 1
    model.fusion.train(); model.tpool.train()
    if consensus:
        model.consensus.train()
    if model.shape_dec is not None:
        model.shape_dec.train()
    if model.point_uv is not None:
        model.point_uv.train()
    uv = ({'uv_l1': uv_l1 / uv_n, 'uv_base': uv_base / uv_n,
           'uv_rel': uv_l1 / max(uv_base, 1e-9),
           **{f'cell_{k}': v / uv_n for k, v in cls_acc.items()}} if uv_n else {})
    return tot / max(cnt, 1), cnt, uv


def iou(logits, gt, thr=0.5):
    p = (torch.sigmoid(logits) > thr).float()
    inter = (p * gt).sum((1, 2, 3))
    union = ((p + gt) > 0).float().sum((1, 2, 3))
    return (inter / (union + 1e-6)).mean().item()


def ref_choice(label, gen=None, min_px=64):
    """--ref_view: one object and its prompted view for a 2-view sample. label
    [2,S,S] (0 = bg, m+1 = object m). The object is drawn among those with >=
    min_px pixels in some view, the prompted view among the views where it has
    them; the other view is the target, whether or not the object shows there
    (an absent target is what teaches an empty mask). -> (m, p, q) or None."""
    M = int(label.max())
    cand = [(m, v) for m in range(M) for v in range(2)
            if int((label[v] == m + 1).sum()) >= min_px]
    if not cand:
        return None
    m, p = cand[int(torch.randint(len(cand), (1,), generator=gen))]
    return m, p, 1 - p


@torch.no_grad()
def validate_ref(model, val_dl, dev, max_n, tmpl_max):
    """--ref_view val: views 0 and 1 of each sample, one object and prompted view
    drawn with the sample index as seed; IoU on the target view, over the samples
    whose target shows the object (as the DexYCB scoring counts visible views)."""
    model.fusion.eval()
    tot, cnt = 0.0, 0
    for i, item in enumerate(val_dl):
        if max_n and i >= max_n:
            break
        lab = item['label'][:2]
        ch = ref_choice(lab, gen=torch.Generator().manual_seed(i))
        if ch is None:
            continue
        m, p, q = ch
        gt = (lab[q] == m + 1).float()
        if gt.sum() == 0:
            continue
        src = (lab[p] == m + 1).float()[None, None].to(dev)
        lg = model.forward_ref(item['rgb'][:2].to(dev), p, src, item['K'][:2].to(dev),
                               item['R'][:2].to(dev), item['t'][:2].to(dev),
                               item['image_hw'], tmpl_max=tmpl_max)
        tot += iou(lg[q:q + 1].float().cpu(), gt[None, None]); cnt += 1
    model.fusion.train()
    return tot / max(cnt, 1), cnt


def grid_of(logits):
    """[V,N,h*w+1] -> (h, w). The model's input is square, so is its grid."""
    hw = logits.shape[-1] - 1
    h = int(round(hw ** 0.5))
    assert h * h == hw, f'{hw} tokens is not a square grid'
    return h, h


def sym_for(sym, name, P):
    if name not in sym:
        sym[name] = torch.from_numpy(
            symmetry_perms(P.detach().cpu().numpy())).to(P.device)
    return sym[name]


def epi_sup_loss(epi_out, item, args, dev, S):
    """CE on the fusion's choice among its epipolar samples.

    Each sample on the line is a depth on that token's ray, and the uv targets
    already say where every surface point lands in every view -- so the right
    sample is computable and the layer can simply be told. probe_epi_attn.py
    measured that it never picks it: within the samples that fall on the object
    the choice is at chance. Nothing had asked. The segmentation loss only ever
    asked whether a patch is the object, which is exactly what the layer learnt.

    A token the object does not cover has no right answer, so it is trained into
    the extra 'none' class rather than dropped -- the same class the gate reads
    as its confidence, and the same split uv_cls_loss makes between visible and
    invisible points.
    """
    ce_n = nn.functional.cross_entropy
    tot = torch.zeros((), device=dev)
    npair, acc, nacc = 0, 0.0, 0
    for m, aux in enumerate(epi_out):
        if m >= len(item['uv_gt']):
            break
        uv_g, vis_g = item['uv_gt'][m]
        uv_g, vis_g = uv_g.to(dev).float(), vis_g.to(dev)
        for a in aux:
            score, pix, valid, nil = a['score'], a['pix'], a['valid'], a['none']
            L, n = score.shape
            g = int(round(L ** 0.5))
            cell = S / g
            both = vis_g[a['i']] & vis_g[a['j']]
            tgt = torch.full((L,), n, dtype=torch.long, device=dev)
            has = torch.zeros(L, dtype=torch.bool, device=dev)
            if bool(both.any()):
                pi, pj = uv_g[a['i']][both] * S, uv_g[a['j']][both] * S
                tok = ((pi[:, 1] / cell).long().clamp(0, g - 1) * g
                       + (pi[:, 0] / cell).long().clamp(0, g - 1))
                rep = torch.zeros(L, 2, device=dev)
                rep[tok] = pj                       # 한 셀에 여러 점이면 아무거나
                has[tok] = True                     # vis 가 이미 가려진 점을 뺐다
                d = (pix - rep[:, None, :]).pow(2).sum(-1)
                d = d.masked_fill(~valid, float('inf'))
                best = d.argmin(-1)
                has = has & valid.any(-1)
                tgt = torch.where(has, best, tgt)
            logits = torch.cat([score.masked_fill(~valid, -1e4), -nil[:, None]], -1)
            e = ce_n(logits.float(), tgt, reduction='none')
            f = has.float()
            l_p = (e * f).sum() / f.sum().clamp(min=1.0)
            l_n = (e * (1 - f)).sum() / (1 - f).sum().clamp(min=1.0)
            tot = tot + l_p + args.epi_none_w * l_n
            npair += 1
            if bool(has.any()):
                with torch.no_grad():
                    acc += (logits.argmax(-1) == tgt)[has].float().mean().item()
                    nacc += 1
    return tot / max(npair, 1), (acc / nacc if nacc else 0.0)


def hull_loss(hull_out, label, image_hw):
    """BCE on the fusion's per-sample objectness (EpipolarFusion hull=True).

    o_j(p) says whether epipolar sample p lies on the object in view j, which the
    GT label of view j answers directly: read it at the sample. The object covers
    a small part of each line, so positives and negatives are averaged apart and
    summed, as in epi_sup_loss. label [V,S,S] with object m at value m+1; pix are
    image coordinates of image_hw."""
    S = label.shape[-1]
    H, W = int(image_hw[0]), int(image_hw[1])
    tot, n, acc = label.new_zeros((), dtype=torch.float32), 0, 0.0
    for m, hl in enumerate(hull_out):
        for a in hl['pairs']:
            obj = (label[a['j']] == m + 1).float()[None, None]           # [1,1,S,S]
            pix = a['pix']
            grid = torch.stack([pix[..., 0] / (W - 1), pix[..., 1] / (H - 1)], -1) * 2 - 1
            tgt = nn.functional.grid_sample(obj, grid[None].float(), mode='nearest',
                                            align_corners=True)[0, 0]    # [L,n]
            v = a['valid']
            if not bool(v.any()):
                continue
            lg, tg = a['olog'][v].float(), tgt[v]
            e = nn.functional.binary_cross_entropy_with_logits(lg, tg, reduction='none')
            pos = tg > 0.5
            l_p = e[pos].mean() if bool(pos.any()) else e.sum() * 0
            l_n = e[~pos].mean() if bool((~pos).any()) else e.sum() * 0
            tot = tot + l_p + l_n
            n += 1
            with torch.no_grad():
                acc += ((lg > 0) == pos).float().mean().item()
    return tot / max(n, 1), acc / max(n, 1)


def point_uv_step(uvs, item, pri, args, dev, sym):
    """uv loss over the scene's objects, and beside it what knowing only where the
    object is would have scored.

    The baseline is computed every step rather than once, because a falling loss
    says nothing on its own: predicting the object's centre for every point also
    makes the loss fall, and only the gap between the two says the branch is doing
    correspondence rather than detection.

    Symmetry permutations are derived from the point cloud and cached per object
    name -- they depend on the shape, not on the scene.
    """
    tot = torch.zeros((), device=dev)
    l1s = bases = 0.0
    n = 0
    cls = {}
    for m, (uv_p, vis_p, lg) in enumerate(uvs):
        uv_g, vis_g = item['uv_gt'][m]
        uv_g, vis_g = uv_g.to(dev), vis_g.to(dev)
        if not bool(vis_g.any()):
            continue
        perms = sym_for(sym, item['objs'][m], pri[m][0])
        if lg is None:
            l, l1, _ = uv_loss(uv_p, vis_p, uv_g, vis_g, perms, w_vis=args.vis_w)
        else:
            l, p_, st = uv_cls_loss(lg, uv_g, vis_g, *grid_of(lg), perms,
                                    w_inv=args.vis_w)
            # uv_l1 of the decoded cell centres, under the symmetry the CE chose,
            # so the old gate (uv_rel) still reads on the new head
            g, vg = uv_g[:, p_], vis_g[:, p_].float()
            l1 = ((uv_p.detach() - g).abs().sum(-1) * vg).sum() / vg.sum().clamp(min=1.0)
            for k, v in st.items():
                cls[k] = cls.get(k, 0.0) + v
        tot = tot + l
        l1s += float(l1)
        bases += float(centroid_baseline(uv_g, vis_g))
        n += 1
    n = max(n, 1)
    return tot / n, l1s / n, bases / n, {f'cell_{k}': v / n for k, v in cls.items()}


def _wants_prior(args):
    """Both branches read {P, F}: the decoder to correct the features, the point
    branch to have something to ask about. One flag would have been enough until
    the second arrived."""
    return bool(getattr(args, 'shape_decoder', False)
                or getattr(args, 'point_uv', False))


def make_dataset(args, index_path):
    if args.dataset == 'transpose':
        # TRansPose is multi-object by construction (a window keeps every object
        # that held still), so there is no single-object variant to fall back to.
        if not getattr(args, 'multiobj', False):
            raise SystemExit('--dataset transpose requires --multiobj')
        if not args.cad_src_root:
            raise SystemExit('--dataset transpose requires --cad_src_root '
                             '(render_cad_views.py output, one dir per object)')
        from transpose_dataset import TRansPoseMultiObject   # not shipped
        return TRansPoseMultiObject(index_path, args.cad_src_root,
                                    image_size=args.image_size,
                                    n_templates=args.n_templates,
                                    rand_templates=args.rand_templates,
                                    prior_name=(args.prior_name
                                                if _wants_prior(args) else None))
    if getattr(args, 'multiobj', False) and getattr(args, 'hc_root', None) \
            and index_path == args.index:
        from housecat6d_dataset import HouseCat6DMultiObject, MixedMultiObject
        gso = GSOMultiObject(index_path, os.path.join(args.root, 'objects'),
                             image_size=args.image_size, n_templates=args.n_templates,
                             rand_templates=args.rand_templates, cad_view=args.cad_view)
        hc = HouseCat6DMultiObject(args.hc_root, image_size=args.image_size,
                                   n_templates=args.n_templates,
                                   rand_templates=args.rand_templates,
                                   n_views=args.hc_views, min_angle=args.hc_min_angle,
                                   drop_untextured=args.hc_drop_untextured,
                                   length=len(gso))
        print(f'train data: GSO {len(gso)} + HouseCat6D {len(hc.scenes)} scenes, '
              f'{args.hc_frac:.0%} of the samples from HouseCat6D')
        return MixedMultiObject(gso, hc, args.hc_frac)
    if getattr(args, 'multiobj', False):
        return GSOMultiObject(index_path, os.path.join(args.root, 'objects'),
                              image_size=args.image_size, n_templates=args.n_templates,
                              rand_templates=args.rand_templates, cad_view=args.cad_view,
                              prior_name=(args.prior_name
                                          if _wants_prior(args) else None),
                              uv_name=(args.uv_name
                                       if (getattr(args, 'point_uv', False)
                                           or getattr(args, 'epi_sup', False))
                                       else None))
    if args.dataset == 'gso':
        return GSOMultiView(index_path, os.path.join(args.root, 'objects'),
                            image_size=args.image_size, n_templates=args.n_templates,
                            rand_templates=args.rand_templates, cad_view=args.cad_view)
    return DexYCBMultiView(args.root, index_path, image_size=args.image_size,
                           cad_view=args.cad_view, n_templates=args.n_templates,
                           rand_templates=args.rand_templates)


@torch.no_grad()
def validate(model, val_dl, dev, min_vis_px, max_n):
    """Mean mask IoU over visible views on the val set (fusion ON)."""
    model.fusion.eval(); model.vis_head.eval(); model.tpool.eval()
    tot, cnt = 0.0, 0
    for i, item in enumerate(val_dl):
        if max_n and i >= max_n:
            break
        masks, _, _ = model(item['rgb'].to(dev), item['cad_rgb'].to(dev),
                            item['cad_mask'].to(dev), item['K'].to(dev),
                            item['R'].to(dev), item['t'].to(dev), item['image_hw'])
        p = (torch.sigmoid(masks) > 0.5).float().cpu()
        gt = item['gt']
        for v in range(gt.shape[0]):
            if gt[v, 0].sum() <= min_vis_px:
                continue
            inter = (p[v, 0] * gt[v, 0]).sum().item()
            union = ((p[v, 0] + gt[v, 0]) > 0).float().sum().item()
            tot += inter / (union + 1e-6); cnt += 1
    model.fusion.train(); model.vis_head.train(); model.tpool.train()
    return tot / max(cnt, 1), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--dataset', choices=['dexycb', 'gso', 'transpose'], default='dexycb')
    ap.add_argument('--cad_src_root', default=None,
                    help='transpose: root of render_cad_views.py output, one dir per '
                         'object name (the same dirs inference takes as --cad_src_dirs)')
    ap.add_argument('--val_index', default=None, help='val index for per-epoch val IoU')
    ap.add_argument('--val_max', type=int, default=300, help='#val samples per epoch (0=all)')
    ap.add_argument('--ckpt_path', required=True, help='pretrained base CCMP')
    ap.add_argument('--resume', default=None,
                    help='continue a run from one of its own epi_epNNN.pth: every '
                         'trained module, bg_bias and (if saved) the optimizer, '
                         'then the epoch after the one it holds. Unlike --init_ckpt, '
                         'which only warm-starts fusion+tpool and counts from 0')
    ap.add_argument('--init_ckpt', default=None,
                    help='warm-start fusion+tpool from a prior epi ckpt (e.g. GSO run); '
                         'vis_head is left fresh (new matching head)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--image_size', type=int, default=256)
    ap.add_argument('--cad_view', type=int, default=0)
    ap.add_argument('--n_templates', type=int, default=1,
                    help='#CAD templates per sample (>1 = multi-template conditioning)')
    ap.add_argument('--rand_templates', action='store_true',
                    help='randomly sample the K templates each step (augmentation)')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--grad_accum', type=int, default=4)
    ap.add_argument('--n_samples', type=int, default=32,
                    help='EpipolarFusion 이 선 위에서 뽑는 후보 개수. 32 개 중 물체 위에 '
                         '떨어지는 것은 3 개뿐이라(probe_epi_attn.py) 올릴 여지가 있다. '
                         '메모리가 여기에 선형이므로 32 를 넘기면 grad checkpointing 이 켜진다')
    ap.add_argument('--epi_sup', action='store_true',
                    help='fusion 의 32 지선다에 정답을 준다 (epi_sup_loss). uv 타깃이 필요하다')
    ap.add_argument('--epi_template', type=int, default=0,
                    help='object-aware epipolar fusion: each view token reads the '
                         'object\'s dense template tokens (inside the template masks) '
                         'and adds what it finds to its query; the value is the '
                         'projected width (e.g. 256), 0 = off')
    ap.add_argument('--epi_template_heads', type=int, default=4)
    ap.add_argument('--epi_template_max', type=int, default=1024,
                    help='template tokens kept per object (evenly spaced); 0 = all')
    ap.add_argument('--epi_gate', action='store_true',
                    help='소스 뷰를 산술평균 대신 "이 선에 아무것도 없다" 로짓으로 '
                         '가중평균한다. 가려진 뷰가 보이는 뷰와 같은 표를 던지지 않게')
    ap.add_argument('--epi_w', type=float, default=0.1, help='epi_sup 손실 가중치')
    ap.add_argument('--epi_none_w', type=float, default=0.2,
                    help="정답이 없는 토큰('none' 클래스)의 가중치")
    ap.add_argument('--epi_hull', action='store_true',
                    help='epipolar hull evidence 를 fusion 안에 넣는다: 선 위 샘플마다 물체인지 '
                         '판정 -> 선 위 max -> view 평균(최저 하나 제외) -> update 에 per-channel '
                         'gate. gate 는 0-init 이라 step 0 은 지금 모델 그대로')
    ap.add_argument('--depth_shared', action='store_true',
                    help='fusion 이 각 ray 위 같은 3D 점들을 모든 뷰에서 읽고, 뷰 평균 score 에 '
                         '깊이 축 softmax 를 한 번 건다 (EpipolarFusion.depth_shared, 새 가중치 없음)')
    ap.add_argument('--depth_min_views', default='1',
                    help="--depth_shared: 이 깊이를 봐야 하는 다른 카메라 수 (정수, 'half', 'half_adapt')")
    ap.add_argument('--depth_spacing', choices=['inverse', 'depth'], default='inverse',
                    help='--depth_shared: 구간 안 샘플 간격 (역깊이 균등 / 깊이 균등)')
    ap.add_argument('--ray_hybrid', action='store_true',
                    help='--depth_shared 와 함께: 원래 epipolar 메시지 + depth-shared 메시지를 둘 다 쓰고, '
                         '깊이 softmax 에 null 슬롯을 둔다. agg = (1-w_null)*epipolar + ray_scale*ray '
                         '(EpipolarFusion.enable_ray_hybrid; 새 파라미터 ray_null, ray_scale 만 fresh)')
    ap.add_argument('--ray_null_bias', type=float, default=-4.0,
                    help='--ray_hybrid: null 로짓 초기값 (낮을수록 시작이 원래 layer 에 가깝다)')
    ap.add_argument('--hull_mode', choices=['gate', 'add'], default='gate',
                    help='gate: update 에 2σ(a·h+b) 를 곱한다. add: Linear 1->C (0-init) 로 h 를 '
                         'residual 에 직접 더한다 (F + W_o·update + w·h)')
    ap.add_argument('--hull_w', type=float, default=0.5,
                    help='hull 샘플 objectness BCE 가중치 (GT 마스크로 감독)')
    ap.add_argument('--fusion_grad_ckpt', action='store_true',
                    help='(i,j) 블록을 backward 때 재계산. n_samples 를 올릴 때 필요')
    ap.add_argument('--num_heads', type=int, default=4)
    ap.add_argument('--dice_w', type=float, default=1.0)
    ap.add_argument('--cls_w', type=float, default=1.0)
    ap.add_argument('--cls_pos_weight', type=float, default=1.0,
                    help='BCE pos_weight for visibility; <1 downweights the abundant '
                         '"visible" class so rare not-visible views matter more')
    ap.add_argument('--multiobj', action='store_true',
                    help='multi-object competition mode: all M scene objects, per-pixel '
                         'softmax over {bg, obj_1..M}, cross-entropy loss (GSO only)')
    ap.add_argument('--consensus_head', action='store_true',
                    help='(with --multiobj) add the layer-2 ConsensusHead: LOO hull '
                         'consensus from all views is fed back through a small learned '
                         'head that refines per-view logits; trains fusion + tpool + '
                         'bg_bias + consensus jointly, CE on refined (+aux on initial)')
    ap.add_argument('--no_fusion', action='store_true',
                    help='run without EpipolarFusion: the mask head reads each '
                         'view\'s own backbone features. The baseline the fusion '
                         'is measured against, so validation must not switch it '
                         'back on -- both validators used to force it')
    ap.add_argument('--point_uv', action='store_true',
                    help='train the point branch: each CAD surface point predicts '
                         'where it lands in each view and whether it is visible '
                         '(nets/point_uv.py). Needs the uv cache from '
                         'gen_data/build_uv_targets.py')
    ap.add_argument('--point_uv_only', action='store_true',
                    help='train ONLY that branch, trunk and fusion under no_grad. '
                         'The question it answers -- is the correspondence in the '
                         'fused features at all -- is confounded the moment the '
                         'features are allowed to move to suit it')
    ap.add_argument('--uv_name', default='uv_targets')
    ap.add_argument('--uv_w', type=float, default=1.0, help='weight on the uv loss')
    ap.add_argument('--vis_w', type=float, default=0.2,
                    help='weight on visibility inside the uv loss (cls: on the CE '
                         'of the invisible points, against 1 on the visible ones)')
    ap.add_argument('--uv_mode', default='reg', choices=['reg', 'cls'],
                    help='reg: regress each point\'s pixel (L1). cls: pick the token '
                         'it lands in or "not visible" (CE over h*w+1); see '
                         'point_uv.uv_cls_loss for why')
    ap.add_argument('--uv_dim', type=int, default=256)
    ap.add_argument('--uv_layers', type=int, default=2)
    ap.add_argument('--uv_heads', type=int, default=4)
    ap.add_argument('--shape_decoder', action='store_true',
                    help='ShapeDecoder between fusion and the mask head: CAD surface '
                         'points {P,F} injected per object so the head sees structure '
                         'the pooled cond token cannot carry. Needs a prior cache '
                         '(gen_data/build_shape_prior_cache.py)')
    ap.add_argument('--prior_name', default='shape_prior',
                    help='cache dir under objects/<obj>/')
    ap.add_argument('--shape_only', action='store_true',
                    help='train ONLY the ShapeDecoder (trunk under no_grad). The '
                         'clean ablation: nothing else moves, so any change is the '
                         'decoder')
    ap.add_argument('--shape_corrupt', type=float, default=0.0,
                    help='per-view probability of washing the spatial layout out of '
                         'the fused features BEFORE the decoder. --fail_aug corrupts '
                         'logits, which is after the decoder and so teaches it '
                         'nothing; this is the same idea one stage earlier, and it '
                         'is what asks the decoder to draw a shape whose evidence '
                         'is gone')
    ap.add_argument('--shape_corrupt_hi', type=float, default=0.4)
    ap.add_argument('--shape_min_clean', type=int, default=3)
    ap.add_argument('--shape_dim', type=int, default=256)
    ap.add_argument('--shape_layers', type=int, default=2)
    ap.add_argument('--shape_heads', type=int, default=4)
    ap.add_argument('--guided_up', type=int, default=0,
                    help='(with --multiobj) RGB-guided upsampler after the mask head\'s '
                         'bilinear x16 (nets/guided_upsampler.py); the value is its '
                         'width, e.g. 32. 0 = off')
    ap.add_argument('--guided_up_only', action='store_true',
                    help='train ONLY the guided upsampler: trunk and fusion under '
                         'no_grad, fusion/tpool/bg_bias frozen at --init_ckpt')
    ap.add_argument('--obj_mixer', type=int, default=0,
                    help='(with --multiobj) cross-object decoder blocks before the mask '
                         'head (nets/obj_mixer.py): the objects\' features attend to '
                         'each other per pixel. 0 = off')
    ap.add_argument('--obj_mixer_dim', type=int, default=256)
    ap.add_argument('--obj_mixer_heads', type=int, default=4)
    ap.add_argument('--unfreeze_head', action='store_true',
                    help='(with --multiobj) train the mask head (base.final), frozen '
                         'since single-view CCMP; saved as mask_head')
    ap.add_argument('--decoder_only', action='store_true',
                    help='(with --multiobj) train only what follows the fused '
                         'features -- obj_mixer, the head if unfrozen, the guided '
                         'upsampler if on, bg_bias -- with trunk and fusion under '
                         'no_grad at --init_ckpt')
    ap.add_argument('--hc_root', default=None,
                    help='(with --multiobj, GSO) also train on HouseCat6D real multi-view '
                         'scenes (housecat6d_prep.py output + templates/); val stays as given')
    ap.add_argument('--hc_frac', type=float, default=0.2,
                    help='share of the training samples drawn from HouseCat6D')
    ap.add_argument('--hc_views', type=int, default=6)
    ap.add_argument('--hc_min_angle', type=float, default=20.0,
                    help='degrees between the optical axes of the views of one sample')
    ap.add_argument('--hc_drop_untextured', action='store_true',
                    help='leave out the objects rendered without texture (cutlery, glass): '
                         'they are not conditioned on, so their pixels count as background')
    ap.add_argument('--train_objs', type=int, default=0,
                    help='(with --multiobj) keep only this many of the objects visible in '
                         'the sample, at random, and relabel the rest as background. 1 = '
                         'one object per step: the softmax over {bg, obj} is then a '
                         'per-object sigmoid with no other object to compete with '
                         '(infer with infer_multiobj --solo_objects). 0 = all objects')
    ap.add_argument('--mo_dice_w', type=float, default=0.0,
                    help='(with --multiobj) weight of a soft Dice term on the softmax, '
                         'per (view, object). --dice_w is the single-object one and '
                         'defaults to 1, so it is kept apart to leave old runs as they were')
    ap.add_argument('--boundary_w', type=float, default=0.0,
                    help='(with --multiobj) weight of CE restricted to the boundary band')
    ap.add_argument('--boundary_px', type=int, default=3,
                    help='half-width of the boundary band, in pixels at --image_size')
    ap.add_argument('--hull_res', type=int, default=96, help='consensus voxel grid side')
    ap.add_argument('--hull_clip', type=float, default=3.0)
    ap.add_argument('--consensus_only', action='store_true',
                    help='train ONLY the ConsensusHead: backbone/fusion run under '
                         'no_grad (no activation memory -> all views usable at 512), '
                         'fusion/tpool/bg_bias frozen (warm-start via --init_ckpt)')
    ap.add_argument('--fail_aug', type=float, default=0.0,
                    help='failure-mode augmentation: per (view,object) prob of '
                         'pulling the object logit toward/past background '
                         '(simulates transparent-like dead views; try 0.35)')
    ap.add_argument('--fail_alpha_lo', type=float, default=-0.5)
    ap.add_argument('--fail_alpha_hi', type=float, default=0.3)
    ap.add_argument('--fail_min_clean', type=int, default=3,
                    help='min untouched views per object (consensus material)')
    ap.add_argument('--fail_spatial', type=float, default=0.7,
                    help='prob that attenuation is a smooth spatial field '
                         '(patchy partial masks) vs a scalar (whole-view kill)')
    ap.add_argument('--aux_w', type=float, default=0.5,
                    help='aux CE weight on the pre-consensus logits (keeps the '
                         'consensus input distribution meaningful)')
    ap.add_argument('--ref_view', action='store_true',
                    help='the 1-view protocol on plain CCMP (forward_ref): 2 views, one '
                         'object, the prompted view\'s own image and GT mask as the '
                         'condition (no crop, no tpool), CCMP\'s sigmoid head, BCE+Dice '
                         'on the target view only; only the fusion is trained. Needs '
                         '--multiobj (for the multi-object scenes) and --max_views 2')
    ap.add_argument('--res_gate', action='store_true',
                    help='(with --ref_view) a zero-init per-channel gate on the fusion\'s '
                         'change to the features, so step 0 is exactly plain CCMP')
    ap.add_argument('--tmpl_from_view', action='store_true',
                    help='multiobj: condition each object on one of the sampled views '
                         '(its image cropped around its GT mask) instead of the CAD '
                         'renders -- the 1-view prompt protocol; pair it with '
                         '--max_views 2 for the pairwise (one-to-all) setting')
    ap.add_argument('--max_views', type=int, default=0,
                    help='randomly subsample to N views per step (0 = all; memory '
                         'guard for 8-view scenes — use the SAME value for baseline '
                         'and consensus runs to keep the comparison fair)')
    ap.add_argument('--unfreeze_last', type=int, default=0,
                    help='also train the last N backbone blocks (0 = fusion only)')
    ap.add_argument('--freeze_fusion', action='store_true',
                    help='freeze fusion+tpool (train ONLY the new vis_head); pair with '
                         '--init_ckpt to keep warm-started masks intact')
    ap.add_argument('--min_vis_px', type=int, default=20)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--log_every', type=int, default=10)
    ap.add_argument('--save_every', type=int, default=1)
    ap.add_argument('--save_steps', type=int, default=0,
                    help='also checkpoint every N steps — a 512 epoch runs hours, '
                         'and epoch-only saves lose all of it if the job is cut')
    ap.add_argument('--val_first', action='store_true',
                    help='validate once before training: the decoder starts at '
                         'identity, so this is the clean before number to compare against')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--wandb', action='store_true', help='log to Weights & Biases')
    ap.add_argument('--wandb_project', default='epi-ccmp')
    ap.add_argument('--wandb_name', default=None, help='run name (default: out_dir basename)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out_dir, 'train_config.json'), 'w'), indent=2)

    use_wandb = args.wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(project=args.wandb_project,
                       name=args.wandb_name or os.path.basename(args.out_dir.rstrip('/')),
                       config=vars(args),
                       settings=wandb.Settings(init_timeout=180))
        except Exception as e:
            # worker nodes fail the online init (CommError 'NoneType' ... 'get') while
            # the same wandb works from a login node: log offline next to the run and
            # sync it from a login node afterwards
            print(f'[warn] wandb online init failed ({type(e).__name__}: {e}); trying offline')
            try:
                wandb.init(project=args.wandb_project,
                           name=args.wandb_name or os.path.basename(args.out_dir.rstrip('/')),
                           config=vars(args), mode='offline', dir=args.out_dir)
                print(f'wandb offline -> {args.out_dir}/wandb; from a login node: '
                      f'wandb sync {args.out_dir}/wandb/offline-run-*')
            except Exception as e2:
                print(f'[warn] wandb offline init failed too ({type(e2).__name__}: {e2}); '
                      f'continuing with jsonl logging only')
                use_wandb = False

    torch.backends.cudnn.benchmark = True
    dev = torch.device(args.device)

    model = build_multiview_ccmp(
        ckpt_path=args.ckpt_path, image_size=args.image_size, device=dev,
        n_samples=args.n_samples, num_heads=args.num_heads, freeze_base=True,
        fusion_aux=(args.epi_sup or args.epi_gate), fusion_gate=args.epi_gate,
        fusion_ckpt=(args.fusion_grad_ckpt or args.n_samples > 32),
        fusion_tmpl=args.epi_template, fusion_tmpl_heads=args.epi_template_heads,
        fusion_tmpl_max=args.epi_template_max,
        fusion_hull=(args.hull_mode if args.epi_hull else False))

    if args.depth_shared:
        if args.epi_hull or args.epi_sup or args.epi_gate or args.no_fusion:
            raise SystemExit('--depth_shared replaces the per-view sampling: no hull, epi_sup, '
                             'epi_gate or no_fusion with it')
        model.fusion.depth_shared = True
        model.fusion.depth_min_views = (args.depth_min_views
                                        if args.depth_min_views in ('half', 'half_adapt')
                                        else int(args.depth_min_views))
        model.fusion.depth_spacing = args.depth_spacing
        print(f'fusion: depth-shared sampling (shared 3D samples, one softmax over depth), '
              f'min_views={model.fusion.depth_min_views}, spacing={args.depth_spacing}')
        if args.ray_hybrid:
            model.fusion.enable_ray_hybrid(null_bias=args.ray_null_bias)
            print(f'fusion: ray_hybrid (epipolar + depth-shared, null slot bias {args.ray_null_bias})')
    elif args.ray_hybrid:
        raise SystemExit('--ray_hybrid needs --depth_shared (min_views / spacing of the ray branch)')
    if args.epi_hull and (args.ref_view or not args.multiobj or args.no_fusion):
        raise SystemExit('--epi_hull is supervised in the --multiobj loop, with the fusion on')
    model.use_fusion = not args.no_fusion
    if args.hc_root and (not args.multiobj or args.dataset != 'gso' or _wants_prior(args)
                         or args.point_uv or args.epi_sup):
        raise SystemExit('--hc_root mixes HouseCat6D into --dataset gso --multiobj training, '
                         'without priors or uv targets (HouseCat6D has neither)')
    if args.train_objs and (not args.multiobj or args.ref_view or args.consensus_head
                            or args.point_uv or args.epi_sup or args.epi_hull
                            or _wants_prior(args) or args.tmpl_from_view):
        # these read per-object targets (uv, priors, hulls) by the sample's own
        # object order, which the subset would no longer match
        raise SystemExit('--train_objs is for the plain --multiobj mask loss only')
    if args.ref_view:
        if not args.multiobj or args.max_views != 2:
            raise SystemExit('--ref_view needs --multiobj and --max_views 2')
        if args.init_ckpt or args.obj_mixer or args.unfreeze_head or args.guided_up \
                or args.consensus_head or args.shape_decoder or args.point_uv:
            raise SystemExit('--ref_view is plain CCMP + the fusion: no init_ckpt, '
                             'obj_mixer, head, upsampler, consensus, shape or uv branches')
    if args.res_gate:
        if not args.ref_view:
            raise SystemExit('--res_gate is wired into forward_ref; add --ref_view')
        model.res_gate = nn.Parameter(torch.zeros(model.base.projector.out_channels,
                                                  device=dev))
    if args.no_fusion:
        print('no_fusion: the mask head reads per-view features; K/R/t go unused')

    # warm-start fusion+tpool from a prior run (e.g. GSO); keep vis_head fresh
    if args.init_ckpt:
        ick = torch.load(args.init_ckpt, map_location='cpu')
        if args.epi_hull:
            # a run without the hull: the new head and gate start fresh, which
            # with the gate at 1 is exactly that run
            miss, unexp = model.fusion.load_state_dict(ick['fusion'], strict=False)
            if unexp or any(not k.startswith(('obj.', 'hull_')) for k in miss):
                raise SystemExit(f'init_ckpt fusion mismatch: missing {miss}, unexpected {unexp}')
            print(f'init_ckpt: hull parameters fresh ({", ".join(miss) or "none"})')
        elif args.ray_hybrid:
            # a run without the hybrid: ray_null / ray_scale start fresh (layer = that run)
            miss, unexp = model.fusion.load_state_dict(ick['fusion'], strict=False)
            if unexp or any(not k.startswith(('ray_null', 'ray_scale')) for k in miss):
                raise SystemExit(f'init_ckpt fusion mismatch: missing {miss}, unexpected {unexp}')
            print(f'init_ckpt: ray_hybrid parameters fresh ({", ".join(miss) or "none"})')
        else:
            model.fusion.load_state_dict(ick['fusion'])
        if 'tpool' in ick:
            model.tpool.load_state_dict(ick['tpool'])
        print(f'warm-start fusion+tpool <- {args.init_ckpt} '
              f'(epoch {ick.get("epoch")}); vis_head = fresh matching head')
        del ick

    if args.point_uv:
        model.point_uv = PointUVHead(
            embed_dim=model.base.projector.out_channels, feat_dim=model.base.feat_dim,
            dim=args.uv_dim, n_layers=args.uv_layers, n_heads=args.uv_heads,
            mode=args.uv_mode).to(dev)
        if args.init_ckpt:
            ick = torch.load(args.init_ckpt, map_location='cpu')
            mode0 = ick.get('uv_cfg', {}).get('mode', 'reg')
            if 'point_uv' in ick and mode0 == args.uv_mode:
                model.point_uv.load_state_dict(ick['point_uv'])
                print('warm-start point branch <- init_ckpt')
            elif 'point_uv' in ick:
                # a reg head has no match projections and a cls head no uv
                # output, so the two cannot share a state dict
                print(f'point branch in init_ckpt is {mode0}, this run is '
                      f'{args.uv_mode}: starting it fresh')
            del ick
        print(f'point_uv: + point branch '
              f'({sum(q.numel() for q in model.point_uv.parameters()) / 1e6:.2f}M), '
              f'uv targets "{args.uv_name}", mode {args.uv_mode}')

    if args.shape_decoder:
        model.shape_dec = ShapeDecoder(
            embed_dim=model.base.projector.out_channels,
            feat_dim=model.base.feat_dim, dim=args.shape_dim,
            n_layers=args.shape_layers, n_heads=args.shape_heads).to(dev)
        if args.init_ckpt:
            ick = torch.load(args.init_ckpt, map_location='cpu')
            if 'shape_dec' in ick:
                model.shape_dec.load_state_dict(ick['shape_dec'])
                print('warm-start shape decoder <- init_ckpt')
            del ick

    if args.guided_up:
        if not args.multiobj:
            raise SystemExit('--guided_up is wired into forward_multiobj; add --multiobj')
        model.guided_up = GuidedUpsampler(args.guided_up).to(dev)
        if args.init_ckpt:
            ick = torch.load(args.init_ckpt, map_location='cpu')
            if 'guided_up' in ick:
                model.guided_up.load_state_dict(ick['guided_up'])
                print('warm-start guided upsampler <- init_ckpt')
            # the plain warm start leaves bg_bias at 0; refining a trained model's
            # masks needs that model's background level too
            if 'bg_bias' in ick:
                model.bg_bias.data.copy_(ick['bg_bias'].to(dev))
                print(f'warm-start bg_bias <- init_ckpt ({float(ick["bg_bias"]):.3f})')
            del ick
        print(f'guided_up: + RGB-guided upsampler, width {args.guided_up} '
              f'({sum(q.numel() for q in model.guided_up.parameters()) / 1e3:.1f}K)')

    if args.obj_mixer or args.unfreeze_head or args.decoder_only:
        if not args.multiobj:
            raise SystemExit('--obj_mixer / --unfreeze_head / --decoder_only are '
                             'wired into forward_multiobj; add --multiobj')
        if args.decoder_only and args.guided_up_only:
            raise SystemExit('--decoder_only already trains the guided upsampler')
    if args.obj_mixer:
        model.obj_mixer = ObjMixer(model.base.projector.out_channels, dim=args.obj_mixer_dim,
                                   n_blocks=args.obj_mixer, heads=args.obj_mixer_heads).to(dev)
        print(f'obj_mixer: + cross-object decoder, {args.obj_mixer} blocks, dim '
              f'{args.obj_mixer_dim} ({sum(q.numel() for q in model.obj_mixer.parameters()) / 1e6:.2f}M)')
    if args.init_ckpt and (args.obj_mixer or args.unfreeze_head):
        ick = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        if args.obj_mixer and 'obj_mixer' in ick:
            model.obj_mixer.load_state_dict(ick['obj_mixer'])
            print('warm-start obj_mixer <- init_ckpt')
        if args.unfreeze_head and 'mask_head' in ick:
            model.base.final.load_state_dict(ick['mask_head'])
            print('warm-start mask head <- init_ckpt')
        # the decoder is fitted to that model's masks, background level included
        if 'bg_bias' in ick:
            model.bg_bias.data.copy_(ick['bg_bias'].to(dev))
            print(f'warm-start bg_bias <- init_ckpt ({float(ick["bg_bias"]):.3f})')
        del ick

    # trainable set
    if args.multiobj:                       # fusion + tpool + background logit (no vis_head)
        trainable = ([] if args.no_fusion else list(model.fusion.parameters())) \
            + list(model.tpool.parameters()) + [model.bg_bias]
        if args.consensus_head:
            model.consensus = ConsensusHead().to(dev)
            if args.init_ckpt:                  # warm-start head+bg_bias too, if saved
                ick = torch.load(args.init_ckpt, map_location='cpu')
                if 'consensus' in ick:
                    model.consensus.load_state_dict(ick['consensus'])
                    print('warm-start consensus head <- init_ckpt')
                if 'bg_bias' in ick:
                    model.bg_bias.data.copy_(ick['bg_bias'].to(dev))
                del ick
            if args.consensus_only:
                for p_ in trainable:
                    p_.requires_grad_(False)
                trainable = list(model.consensus.parameters())
                print('consensus_only: training ONLY ConsensusHead (fusion frozen, '
                      f'no_grad forward; fail_aug={args.fail_aug})')
            else:
                trainable += list(model.consensus.parameters())
                print('multiobj+consensus: training fusion + tpool + bg_bias + '
                      f'ConsensusHead (hull_res={args.hull_res}, aux_w={args.aux_w}, '
                      f'fail_aug={args.fail_aug})')
        elif args.shape_decoder and args.shape_only:
            for p_ in trainable:
                p_.requires_grad_(False)
            trainable = list(model.shape_dec.parameters())
            print('shape_only: training ONLY the ShapeDecoder (trunk frozen, '
                  'no_grad forward)')
        elif args.shape_decoder:
            trainable += list(model.shape_dec.parameters())
            print('multiobj + shape decoder: training fusion + tpool + bg_bias + '
                  'ShapeDecoder')
        else:
            print('multiobj: training fusion + tpool + bg_bias (softmax competition)')
        if args.point_uv:
            if args.point_uv_only:
                for p_ in trainable:
                    p_.requires_grad_(False)
                trainable = list(model.point_uv.parameters())
                print('point_uv_only: training ONLY the point branch (trunk and '
                      'fusion frozen, no_grad forward) -- this asks whether the '
                      'correspondence is already in the fused features, and letting '
                      'them move would answer a different question')
            else:
                trainable += list(model.point_uv.parameters())
                print('point_uv: + point branch, trained alongside the mask')
        if args.guided_up:
            if args.guided_up_only:
                for p_ in trainable:
                    p_.requires_grad_(False)
                trainable = list(model.guided_up.parameters())
                print('guided_up_only: training ONLY the guided upsampler (trunk '
                      'and fusion frozen, no_grad forward)')
            else:
                trainable += list(model.guided_up.parameters())
        head = list(model.base.final.parameters()) if args.unfreeze_head else []
        for p_ in head:
            p_.requires_grad_(True)
        mixer = list(model.obj_mixer.parameters()) if args.obj_mixer else []
        if args.decoder_only:
            for p_ in trainable:
                p_.requires_grad_(False)
            model.bg_bias.requires_grad_(True)
            trainable = (mixer + head + [model.bg_bias]
                         + (list(model.guided_up.parameters()) if args.guided_up else []))
            print('decoder_only: training obj_mixer / head / guided_up / bg_bias '
                  '(trunk and fusion frozen, no_grad forward)')
        else:
            trainable += mixer + head
        if head:
            print(f'unfreeze_head: + mask head ({sum(q.numel() for q in head) / 1e6:.2f}M)')
    elif args.freeze_fusion:
        for p in model.fusion.parameters():
            p.requires_grad_(False)
        for p in model.tpool.parameters():
            p.requires_grad_(False)
        trainable = list(model.vis_head.parameters())
        print('freeze_fusion: training ONLY vis_head (fusion+tpool frozen)')
    else:
        trainable = (list(model.fusion.parameters()) + list(model.vis_head.parameters())
                     + list(model.tpool.parameters()))
    if args.unfreeze_last > 0:
        blocks = model.base.backbone.blocks[-args.unfreeze_last:]
        for b in blocks:
            for p in b.parameters():
                p.requires_grad_(True)
                trainable.append(p)
    if args.ref_view:                       # only the fusion (+ its gate)
        for p_ in trainable:
            p_.requires_grad_(False)
        trainable = list(model.fusion.parameters()) + \
            ([model.res_gate] if model.res_gate is not None else [])
        for p_ in trainable:
            p_.requires_grad_(True)
        print('ref_view: plain CCMP + fusion, training the fusion only'
              + (' (+ zero-init res_gate)' if model.res_gate is not None else ''))
    n_tr = sum(p.numel() for p in trainable)
    print(f'trainable params: {n_tr / 1e6:.2f}M (fusion + {args.unfreeze_last} blocks)')

    ds = make_dataset(args, args.index)
    dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=args.num_workers,
                    collate_fn=lambda b: b[0])
    val_dl = None
    if args.val_index:
        val_ds = make_dataset(args, args.val_index)
        val_dl = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, collate_fn=lambda b: b[0])
        print(f'val set: {len(val_ds)} samples')
    print(f'dataset: {len(ds)} samples')

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    start_epoch = 0
    if args.resume:
        rk = torch.load(args.resume, map_location='cpu', weights_only=False)
        ra = rk.get('args') or {}
        # a run continued under different settings is a different run with the
        # first run's weights; refuse rather than mix them in one log
        for k in ('n_samples', 'epi_sup', 'epi_gate', 'epi_template', 'epi_hull', 'hull_mode',
                  'depth_shared', 'depth_min_views', 'depth_spacing', 'ray_hybrid',
                  'shape_decoder', 'point_uv',
                  'guided_up', 'obj_mixer', 'obj_mixer_dim', 'unfreeze_head',
                  'uv_mode', 'multiobj', 'no_fusion', 'max_views', 'image_size'):
            if k in ra and ra[k] != getattr(args, k, None):
                raise SystemExit(f'--resume: {k}={ra[k]} in the checkpoint, '
                                 f'{getattr(args, k, None)} now')
        model.fusion.load_state_dict(rk['fusion'])
        model.tpool.load_state_dict(rk['tpool'])
        model.bg_bias.data.copy_(rk['bg_bias'].to(dev))
        if 'vis_head' in rk:
            model.vis_head.load_state_dict(rk['vis_head'])
        for name in ('shape_dec', 'point_uv', 'consensus', 'guided_up', 'obj_mixer'):
            mod = getattr(model, name, None)
            if mod is not None and name in rk:
                mod.load_state_dict(rk[name])
        if 'mask_head' in rk:
            model.base.final.load_state_dict(rk['mask_head'])
        if 'opt' in rk:
            opt.load_state_dict(rk['opt'])
        start_epoch = int(rk['epoch']) + 1
        print(f'resume <- {args.resume}: epoch {rk["epoch"]} done, continuing at '
              f'{start_epoch}; optimizer state '
              + ('restored' if 'opt' in rk else 'NOT in the checkpoint (Adam restarts)'))
        del rk
    # symmetry depends on the shape, so it is derived once per object, not per scene
    sym_cache = {}
    scaler = torch.cuda.amp.GradScaler()
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()          # multi-object per-pixel competition
    # visibility loss: pos_weight<1 downweights the abundant "visible" class so the
    # rare not-visible views (occlusion/frame-out) actually drive the matching head.
    cls_pw = (torch.tensor([args.cls_pos_weight], device=dev)
              if args.cls_pos_weight != 1.0 else None)
    cls_bce = nn.BCEWithLogitsLoss(pos_weight=cls_pw)

    log_path = os.path.join(args.out_dir, 'log.jsonl')
    logf = open(log_path, 'a')

    def save_ckpt(name, epoch):
        ckpt = {'fusion': model.fusion.state_dict(),
                'vis_head': model.vis_head.state_dict(),
                'tpool': model.tpool.state_dict(),
                'bg_bias': model.bg_bias.detach().cpu(),
                'epoch': epoch, 'args': vars(args), 'opt': opt.state_dict()}
        if args.consensus_head:
            ckpt['consensus'] = model.consensus.state_dict()
        if args.point_uv:
            ckpt['point_uv'] = model.point_uv.state_dict()
            ckpt['uv_cfg'] = {'dim': args.uv_dim, 'n_layers': args.uv_layers,
                              'n_heads': args.uv_heads, 'mode': args.uv_mode}
        if args.shape_decoder:
            ckpt['shape_dec'] = model.shape_dec.state_dict()
            ckpt['shape_cfg'] = {'dim': args.shape_dim, 'n_layers': args.shape_layers,
                                 'n_heads': args.shape_heads}
        if args.guided_up:
            ckpt['guided_up'] = model.guided_up.state_dict()
            ckpt['guided_up_cfg'] = {'ch': args.guided_up}
        if args.obj_mixer:
            ckpt['obj_mixer'] = model.obj_mixer.state_dict()
            ckpt['obj_mixer_cfg'] = {'dim': args.obj_mixer_dim, 'n_blocks': args.obj_mixer,
                                     'heads': args.obj_mixer_heads}
        if args.unfreeze_head:
            ckpt['mask_head'] = model.base.final.state_dict()
        if args.unfreeze_last > 0:
            ckpt['backbone_blocks'] = \
                model.base.backbone.blocks[-args.unfreeze_last:].state_dict()
        if model.res_gate is not None:
            ckpt['res_gate'] = model.res_gate.detach().cpu()
        pth = os.path.join(args.out_dir, name)
        torch.save(ckpt, pth)
        return pth

    fcor = (None if not args.shape_corrupt else
            (lambda e: corrupt_view_features(e, args.shape_corrupt,
                                             args.shape_corrupt_hi,
                                             args.shape_min_clean)))
    if fcor is not None:
        print(f'shape_corrupt={args.shape_corrupt}: regions erased from views '
              f'BEFORE the decoder (alpha_hi={args.shape_corrupt_hi}, '
              f'min_clean={args.shape_min_clean})')

    if args.val_first and val_dl is not None and args.ref_view:
        v0, n0 = validate_ref(model, val_dl, dev, args.val_max, args.epi_template_max)
        print(f'  [before training] ref val IoU={v0:.4f} (n={n0})')
        logf.write(json.dumps({'epoch': -1, 'val_iou': v0, 'n': n0}) + '\n'); logf.flush()
    elif args.val_first and val_dl is not None and args.multiobj:
        v0, n0, uv0 = validate_multiobj(model, val_dl, dev, args.val_max, tmpl_from_view=args.tmpl_from_view, sym=sym_cache,
                                   consensus=args.consensus_head, hull_res=args.hull_res)
        print(f'  [before training] val IoU={v0:.4f} (n={n0})'
              + (f"  uv L1={uv0['uv_l1']:.4f} vs baseline {uv0['uv_base']:.4f} "
                 f"({uv0['uv_rel']:.2f}x)" if uv0 else ''))
        logf.write(json.dumps({'epoch': -1, 'val_iou': v0, 'n': n0,
                               **{f'val_{k}': v for k, v in uv0.items()}}) + '\n')
        logf.flush()

    step = start_epoch * len(dl)
    for epoch in range(start_epoch, args.epochs):
        model.fusion.train()
        run, run_n = {}, 0
        opt.zero_grad()
        t0 = time.time()
        for it, item in enumerate(dl):
            rgb = item['rgb'].to(dev)
            K = item['K'].to(dev); R = item['R'].to(dev); t = item['t'].to(dev)
            cad_rgb = item['cad_rgb'].to(dev); cad_mask = item['cad_mask'].to(dev)
            if args.max_views > 0 and rgb.shape[0] > args.max_views:
                vi = torch.randperm(rgb.shape[0])[:args.max_views]
                rgb, K, R, t = rgb[vi], K[vi], R[vi], t[vi]
                if 'label' in item:
                    item = dict(item); item['label'] = item['label'][vi]
                if 'gt' in item:
                    item = dict(item); item['gt'] = item['gt'][vi]
                if 'uv_gt' in item:
                    # The uv targets are per view too. Subsampling the images and
                    # not these leaves the loss comparing a [6,N,2] prediction
                    # with an [8,N,2] target, which is where --max_views and
                    # --point_uv first met.
                    item = dict(item)
                    item['uv_gt'] = [(uv[vi], vis[vi]) for uv, vis in item['uv_gt']]

            if args.ref_view:
                label = item['label'].to(dev)                      # [2,S,S]
                ch = ref_choice(label)
                if ch is None:                                     # nothing visible
                    continue
                m, p, q = ch
                gt = (label[q] == m + 1).float()[None, None]       # [1,1,S,S]
                src = (label[p] == m + 1).float()[None, None]
                with torch.cuda.amp.autocast():
                    lg = model.forward_ref(rgb, p, src, K, R, t, item['image_hw'],
                                           tmpl_max=args.epi_template_max)[q:q + 1]
                    mbce = bce(lg, gt)
                    dice = dice_loss_with_logits(lg, gt).mean()
                    loss = mbce + args.dice_w * dice
                with torch.no_grad():
                    stepmsg = {'loss': loss.item(), 'mbce': mbce.item(), 'dice': dice.item(),
                               'iou': iou(lg.detach().float(), gt)}
                    if model.res_gate is not None:
                        stepmsg['gate'] = model.res_gate.abs().mean().item()
            elif args.multiobj:
                label = item['label'].to(dev)                      # [V,S,S]
                if args.train_objs:
                    vis = [m for m in range(cad_rgb.shape[0]) if (label == m + 1).any()]
                    if not vis:
                        continue
                    sel = [vis[i] for i in torch.randperm(len(vis))[:args.train_objs].tolist()]
                    new = torch.zeros_like(label)
                    for j, m in enumerate(sel):
                        new[label == m + 1] = j + 1
                    label, cad_rgb, cad_mask = new, cad_rgb[sel], cad_mask[sel]
                if args.tmpl_from_view:
                    cad_rgb, cad_mask = view_templates(rgb, label, cad_rgb, cad_mask)
                uvmsg = {}
                with torch.cuda.amp.autocast():
                    if args.consensus_head:
                        if args.consensus_only:                    # frozen trunk
                            with torch.no_grad():
                                init = model.forward_multiobj(
                                    rgb, cad_rgb, cad_mask, K, R, t, item['image_hw'])
                        else:
                            init = model.forward_multiobj(
                                rgb, cad_rgb, cad_mask, K, R, t, item['image_hw'])
                        init_in = (corrupt_logits(init, args.fail_aug,
                                                  args.fail_alpha_lo, args.fail_alpha_hi,
                                                  args.fail_min_clean, args.fail_spatial)
                                   if args.fail_aug > 0 else init)
                        logits = model.refine_logits(init_in, K, R, t,
                                                     hull_res=args.hull_res,
                                                     hull_clip=args.hull_clip)
                        loss = ce(logits, label)
                        if not args.consensus_only:
                            loss = loss + args.aux_w * ce(init, label)
                    else:
                        pri = ([(p_.to(dev), f_.to(dev)) for p_, f_ in item['priors']]
                               if _wants_prior(args) else None)
                        out = model.forward_multiobj(
                            rgb, cad_rgb, cad_mask, K, R, t, item['image_hw'],
                            priors=pri, feat_corrupt=fcor,
                            trunk_no_grad=((args.shape_decoder and args.shape_only)
                                           or args.point_uv_only or args.guided_up_only
                                           or args.decoder_only),
                            return_uv=args.point_uv, return_epi=args.epi_sup)
                        if args.point_uv and args.epi_sup:
                            logits, uvs, epis = out
                        elif args.epi_sup:
                            logits, epis = out; uvs = None
                        elif args.point_uv:
                            logits, uvs = out; epis = None
                        else:
                            logits, uvs, epis = out, None, None
                        ce_l = ce(logits, label)
                        # with the mask path frozen its loss is a constant; keep it
                        # for the log, out of the optimised sum
                        loss = ce_l.detach() * 0 if args.point_uv_only else ce_l
                        if args.mo_dice_w:
                            ld = mo_dice_loss(logits, label)
                            loss = loss + args.mo_dice_w * ld
                            uvmsg['dice'] = float(ld.detach())
                        if args.boundary_w:
                            lb = boundary_ce(logits, label, args.boundary_px)
                            loss = loss + args.boundary_w * lb
                            uvmsg['bnd_ce'] = float(lb.detach())
                        if uvs:
                            luv, uv_l1, uv_base, cellmsg = point_uv_step(
                                uvs, item, pri, args, dev, sym_cache)
                            loss = loss + args.uv_w * luv
                            uvmsg = {'uv_l1': uv_l1, 'uv_base': uv_base,
                                     'uv_rel': uv_l1 / max(uv_base, 1e-9), **cellmsg}
                        if args.epi_hull:
                            lh, h_acc = hull_loss(model.hull_out, label, item['image_hw'])
                            loss = loss + args.hull_w * lh
                            uvmsg.update({'hull_bce': float(lh.detach()), 'hull_acc': h_acc})
                        if epis:
                            lepi, epi_acc = epi_sup_loss(epis, item, args, dev,
                                                         int(item['image_hw'][0]))
                            loss = loss + args.epi_w * lepi
                            uvmsg.update({'epi_ce': float(lepi.detach()),
                                          'epi_top1': epi_acc})
                with torch.no_grad():
                    stepmsg = {'loss': loss.item(),
                               'miou': miou_multiobj(logits.detach().float(), label)}
                    if args.epi_template:
                        # how far the object-aware path has opened from its 0 start
                        stepmsg['tmpl_o'] = model.fusion.t_o.weight.abs().mean().item()
                    if args.epi_hull:
                        # how far the gate has moved from its constant 1
                        stepmsg['hull_a'] = (model.fusion.hull_a.abs().mean().item()
                                             if args.hull_mode == 'gate' else
                                             model.fusion.hull_w.weight.abs().mean().item())
                    stepmsg.update(uvmsg)
            else:
                gt = item['gt'].to(dev)
                exist = (gt.flatten(1).sum(1) > args.min_vis_px).float()   # [V]
                with torch.cuda.amp.autocast():
                    masks, vis, _ = model(rgb, cad_rgb, cad_mask, K, R, t, item['image_hw'])
                    mbce = bce(masks, gt)
                    dice = dice_loss_with_logits(masks, gt).mean()
                    cls = cls_bce(vis, exist)
                    loss = mbce + args.dice_w * dice + args.cls_w * cls
                with torch.no_grad():
                    stepmsg = {'loss': loss.item(), 'mbce': mbce.item(), 'dice': dice.item(),
                               'cls': cls.item(), 'iou': iou(masks.detach().float(), gt)}
            scaler.scale(loss / args.grad_accum).backward()
            if (it + 1) % args.grad_accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
            if args.save_steps and step and step % args.save_steps == 0:
                save_ckpt('latest.pth', epoch)

            for k, v in stepmsg.items():
                run[k] = run.get(k, 0.0) + v
            run_n += 1
            step += 1
            if step % args.log_every == 0:
                msg = {'epoch': epoch, 'step': step}
                msg.update({k: run[k] / run_n for k in run})
                print(f"[e{epoch} s{step}] " +
                      " ".join(f"{k}={msg[k]:.4f}" for k in run))
                logf.write(json.dumps(msg) + '\n'); logf.flush()
                if use_wandb:
                    import wandb
                    wl = {f'train/{k}': v for k, v in msg.items() if k not in ('epoch', 'step')}
                    wl['epoch'] = msg['epoch']
                    wandb.log(wl, step=step)
                run, run_n = {}, 0

        # ---- per-epoch validation (mean IoU; multiobj = mean IoU over objects) ----
        if val_dl is not None:
            if args.ref_view:
                v_iou, v_n = validate_ref(model, val_dl, dev, args.val_max,
                                          args.epi_template_max)
                v_uv = None
            elif args.multiobj:
                v_iou, v_n, v_uv = validate_multiobj(model, val_dl, dev, args.val_max, tmpl_from_view=args.tmpl_from_view,
                                               sym=sym_cache,
                                               consensus=args.consensus_head,
                                               hull_res=args.hull_res)
            else:
                v_iou, v_n = validate(model, val_dl, dev, args.min_vis_px, args.val_max)
            vmsg = {'epoch': epoch, 'val_iou': v_iou, 'val_n': v_n}
            if args.multiobj and v_uv:
                vmsg.update({f'val_{k}': v for k, v in v_uv.items()})
                print(f"  [epoch {epoch}] uv L1={v_uv['uv_l1']:.4f} vs centroid "
                      f"baseline {v_uv['uv_base']:.4f}  -> {v_uv['uv_rel']:.2f}x. "
                      + ('below 0.5 the branch is doing correspondence'
                         if v_uv['uv_rel'] < 0.5 else
                         'near 1 it is only saying where the object is'))
                if 'cell_top1' in v_uv:
                    print(f"  [epoch {epoch}] cell top1={v_uv['cell_top1']:.3f} "
                          f"top3={v_uv['cell_top3']:.3f} top1+-1={v_uv['cell_top1_nb']:.3f}"
                          f" vs chance {v_uv['cell_chance']:.3f}  "
                          f"vis acc={v_uv['cell_vis_acc']:.3f}")
            # rescue val: same set with artificially failed views — how much does
            # the consensus path actually recover? (the metric fail_aug targets)
            if args.multiobj and args.consensus_head and args.fail_aug > 0:
                def cfn(ini):
                    return corrupt_logits(ini, args.fail_aug, args.fail_alpha_lo,
                                          args.fail_alpha_hi, args.fail_min_clean,
                                          args.fail_spatial)
                vr_iou, _, _ = validate_multiobj(model, val_dl, dev, args.val_max, tmpl_from_view=args.tmpl_from_view,
                                              consensus=True, hull_res=args.hull_res,
                                              corrupt=cfn)
                vc_iou, _, _ = validate_multiobj(model, val_dl, dev, args.val_max, tmpl_from_view=args.tmpl_from_view,
                                              consensus=False, corrupt=cfn)
                vmsg.update({'val_rescue_iou': vr_iou, 'val_corrupt_iou': vc_iou})
                print(f'  [epoch {epoch}] val IoU={v_iou:.4f} | corrupted: '
                      f'no-rescue={vc_iou:.4f} -> rescued={vr_iou:.4f} (n={v_n})')
            else:
                print(f'  [epoch {epoch}] val IoU={v_iou:.4f} (n={v_n})')
            logf.write(json.dumps(vmsg) + '\n')
            logf.flush()
            if use_wandb:
                import wandb
                wandb.log({'val/iou': v_iou, 'epoch': epoch,
                           **{f'val/{k[4:]}': v for k, v in vmsg.items()
                              if k.startswith('val_') and k not in
                              ('val_iou', 'val_n', 'val_rescue_iou',
                               'val_corrupt_iou')},
                           **({'val/rescue_iou': vmsg['val_rescue_iou'],
                               'val/corrupt_iou': vmsg['val_corrupt_iou']}
                              if 'val_rescue_iou' in vmsg else {})}, step=step)

        # ---- checkpoint (trainable params only) ----
        if (epoch + 1) % args.save_every == 0:
            p = save_ckpt(f'epi_ep{epoch:03d}.pth', epoch)
            print(f'  saved {p}  (epoch time {time.time()-t0:.0f}s)')

    logf.close()
    print('done.')


if __name__ == '__main__':
    main()
