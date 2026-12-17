# coding=utf-8
"""Multi-view CCMP: pretrained pairwise CCMP + one Epipolar cross-view fusion.

Pipeline per (multi-view) sample:
  1. CAD source (rgb+mask) -> conditional feature   (once, reused for all views)
  2. each view target -> CCMP backbone -> patch feature map + cls token
  3. stack views' patch maps -> EpipolarFusion (cross-view along epipolar lines)
  4. fused per-view maps -> mask head + upsample -> per-view mask logits
     per-view cls token -> cls head -> per-view visibility logit

Only the fusion layer is new; the CCMP backbone/heads reuse pretrained weights
(freeze by default -> train the fusion first).

Self-test (CPU, random weights, small):  python -m mv_consistent_mask.nets.ccmp
"""
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from .csegmentor import ConditionalSegmentationModel
from .epipolar_fusion import EpipolarFusion
from .hull_consensus import hull_consensus


class ConsensusHead(nn.Module):
    """Layer-2 shape prior head: per (view, object), fuse [own logit,
    LOO hull consensus, view coverage] into a residual logit correction.
    Zero-initialized last conv -> at init the model EXACTLY equals the
    no-consensus baseline (safe warm start)."""

    def __init__(self, ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 1, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):                    # [B,3,S,S] -> [B,1,S,S]
        return self.net(x)


class TemplatePool(nn.Module):
    """Attention-pool K template conditional features into one, via a learnable
    query. For K=1 this is the identity (softmax over 1 = weight 1)."""
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, dim) * 0.02)

    def forward(self, conds):                # conds [K, C] -> [1, C]
        w = (self.q @ conds.t()) / (conds.shape[1] ** 0.5)   # [1, K]
        w = w.softmax(-1)
        self.last_w = w.detach()             # [1, K] attention weights (for viz)
        return w @ conds                     # [1, C]


class VisMatchHead(nn.Module):
    """Visibility by MATCHING the CAD cond against each view's (per-view) feature.
    Answers "does THIS view contain the conditioned object?" -> occlusion/frame-out.
    Uses the PRE-fusion per-view feature so cross-view leakage can't make an
    occluded view look visible."""
    def __init__(self, dim):
        super().__init__()
        self.proj_c = nn.Linear(dim, dim)
        self.proj_f = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 3, dim // 2), nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1))

    def forward(self, cond, feat):           # cond [1,C], feat [V,C] -> [V]
        f = self.proj_f(feat)                # [V,C]
        c = self.proj_c(cond).expand_as(f)   # broadcast cond over V -> [V,C]
        x = torch.cat([c, f, c * f], dim=-1)  # [V,3C]  (c*f = matching signal)
        return self.mlp(x).reshape(-1)       # [V] logits


class MultiViewCCMP(nn.Module):
    def __init__(self, base: ConditionalSegmentationModel, n_samples=32,
                 num_heads=4, freeze_base=True, fusion_aux=False, fusion_gate=False,
                 fusion_ckpt=False, fusion_tmpl=0, fusion_tmpl_heads=4,
                 fusion_tmpl_max=1024, fusion_hull=False):
        super().__init__()
        self.tmpl_max = fusion_tmpl_max
        self.base = base
        embed_dim = base.projector.out_channels          # backbone token dim
        self.fusion = EpipolarFusion(embed_dim, n_samples=n_samples,
                                     num_heads=num_heads, aux=fusion_aux,
                                     gate=fusion_gate, grad_ckpt=fusion_ckpt,
                                     tmpl_dim=fusion_tmpl, tmpl_in=base.feat_dim,
                                     tmpl_heads=fusion_tmpl_heads, hull=fusion_hull)
        self.hull_out = []        # per object: fusion.last_hull of the last forward_multiobj
        self.tpool = TemplatePool(embed_dim)             # multi-template conditioning
        # visibility by matching the CAD cond against each view's PRE-fusion feature
        # ("is the conditioned object in THIS view?"). Replaces base.cls_branch,
        # which judged visibility from a single view's cls token with no CAD compare.
        self.vis_head = VisMatchHead(embed_dim)
        # learnable per-pixel background logit for multi-object competition
        # (M objects + background -> softmax picks one object per pixel)
        self.bg_bias = nn.Parameter(torch.zeros(1))
        self.use_fusion = True    # set False for the no-fusion (pairwise CCMP) baseline
        self.shape_dec = None     # optional ShapeDecoder (epi/shape_prior.py)
        self.point_uv = None      # optional PointUVHead (nets/point_uv.py)
        self.guided_up = None     # optional GuidedUpsampler (nets/guided_upsampler.py)
        self.obj_mixer = None     # optional ObjMixer (nets/obj_mixer.py), before the head
        self.res_gate = None      # optional per-channel gate on the fusion update (forward_ref)
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)

    def template_tokens(self, cad_rgb, cad_mask, thr=0.5, feats=None, max_tokens=None):
        """The dense template features the conditioning mask-pools, kept: every
        template token inside its template's mask -> [N_t, feat_dim]. No gradient:
        the extractor is frozen and these are read, not trained."""
        with torch.no_grad():
            if feats is None:
                feats = self.base.encoder(cad_rgb)
            f = feats[self.base.extractor_depth]                       # [K,fd,h,w]
            m = F.interpolate(cad_mask.float(), size=f.shape[-2:], mode='bilinear',
                              align_corners=False)[:, 0]                # [K,h,w]
            tok = f.permute(0, 2, 3, 1)[m > thr]                       # [N_t,fd]
            if tok.shape[0] == 0:                                      # empty masks
                tok = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])
            # GSO objects keep ~2.9k tokens inside 16 masks (up to 4.2k), and the
            # fusion was already near 80 GB at 6 views; an evenly spaced subset
            # keeps every template represented and is the same set every call
            cap = self.tmpl_max if max_tokens is None else max_tokens
            if cap and tok.shape[0] > cap:
                idx = torch.linspace(0, tok.shape[0] - 1, cap, device=tok.device).long()
                tok = tok[idx]
        return tok.detach()

    def forward_ref(self, rgb, src_idx, src_mask, K, R, t, image_hw, tmpl_max=0):
        """The 1-view protocol on plain CCMP, one object: view src_idx of rgb
        [V,3,S,S] is the prompted view, src_mask [1,1,S,S] the object's mask in it.

        Everything before the fusion is CCMP's own forward: the condition is the
        prompted view's encoder features mask-averaged and projected
        (compute_conditional_feature + projector -- no tpool), and every view goes
        through the backbone with it. The object-aware fusion's object tokens are
        that same encoder pass read inside the mask (template_tokens). After the
        fusion, CCMP's own head; logits [V,1,S,S], read with a sigmoid.

        res_gate (zero-init, per channel), when set, scales the fusion's change to
        the features, so an untrained gate is exactly plain CCMP."""
        V = rgb.shape[0]
        with torch.no_grad():                 # the CCMP trunk is frozen
            feats = self.base.encoder(rgb[src_idx:src_idx + 1])
            cond = self.base.projector(self.base.compute_conditional_feature(feats, src_mask))
            enc_list, _, _ = self.base.backbone(cond.expand(V, -1, -1, -1), rgb, 0)
            enc = enc_list[-1]                                    # [V,C,h,w]
        tok = (self.template_tokens(None, src_mask, feats=feats, max_tokens=tmpl_max)
               if self.fusion.tmpl_dim else None)
        if self.use_fusion:
            f = self.fusion(enc, K, R, t, image_hw, tmpl=tok)
            enc = (enc + self.res_gate.view(1, -1, 1, 1) * (f - enc)
                   if self.res_gate is not None else f)
        return self.base.upsample_func(self.base.final(enc))

    def encode_source(self, cad_rgb, cad_mask, return_tokens=False):
        """cad_rgb [K,3,S,S], cad_mask [K,1,S,S] (K templates) -> cond [1,C,1,1].
        Each template -> pooled conditional feature; attention-pool over K."""
        feats = self.base.encoder(cad_rgb)                    # batch of K
        cond = self.base.compute_conditional_feature(feats, cad_mask)  # [K,fd,1,1]
        cond = self.base.projector(cond)                      # [K,C,1,1]
        pooled = self.tpool(cond.flatten(1))                  # [K,C] -> [1,C]
        if return_tokens:
            return pooled[:, :, None, None], self.template_tokens(
                cad_rgb, cad_mask, feats=feats)
        return pooled[:, :, None, None]                       # [1,C,1,1]

    def _view_features(self, cond, rgb, K, R, t, image_hw, return_aux=False, tmpl=None):
        """cond [1,C,1,1], rgb [V,3,S,S] -> (enc [V,C,h,w], enc_f [V,C,h,w], cls [V,C]).
        All V views go through the backbone as ONE batch (cond replicated per
        view; prepare_tokens concatenates cond per-sample, so batching is exact)."""
        V = rgb.shape[0]
        enc_list, cls_list, _ = self.base.backbone(cond.expand(V, -1, -1, -1), rgb, 0)
        enc = enc_list[-1]                                # [V,C,h,w]
        aux = None
        if self.use_fusion:
            out = self.fusion(enc, K, R, t, image_hw, return_aux=return_aux, tmpl=tmpl)
            enc_f, aux = out if return_aux else (out, None)
        else:
            enc_f = enc
        return (enc, enc_f, cls_list[-1], aux) if return_aux else \
            (enc, enc_f, cls_list[-1])

    def forward_multiobj(self, rgb, cad_rgb, cad_mask, K, R, t, image_hw, conds=None,
                         priors=None, trunk_no_grad=False, feat_corrupt=None,
                         return_uv=False, return_epi=False, tmpls=None):
        """Multi-object competition. rgb [V,3,S,S]; cad_rgb [M,Kt,3,S,S],
        cad_mask [M,Kt,1,S,S] (M objects, Kt templates each). conds [M,C,1,1]
        (precomputed per-object encode_source outputs) skips template encoding —
        pass when templates are fixed across calls (inference loops).

        priors: per-object (P [N,3], F [N,Cf]) for self.shape_dec, which corrects
        the fused features before the mask head sees them.
        trunk_no_grad: run the backbone and fusion under no_grad while the shape
        decoder and mask head stay in the graph — the head-only training mode.
        feat_corrupt: optional fn(enc_f)->enc_f applied BEFORE the decoder, so the
        decoder is the thing that has to recover from the damage (see
        shape_prior.corrupt_view_features).
        Doing this inside the loop (rather than wrapping the whole call) is what
        lets gradients reach the decoder while the frozen trunk costs no memory.

        return_uv: also run self.point_uv on each object's fused features and
        return its (uv, visibility logit, cell logits or None) per object. It reads the SAME enc_f the
        mask head does, so the two branches share everything up to the split and
        one of them cannot quietly train on different features from the other.

        Returns logits [V, M+1, S, S] (channel 0 = background, 1..M = objects);
        per-pixel softmax over these = mutually-exclusive object assignment."""
        ctx = torch.no_grad if trunk_no_grad else contextlib.nullcontext
        want_tmpl = getattr(self.fusion, 'tmpl_dim', 0) and self.use_fusion
        if conds is None:
            with ctx():
                if want_tmpl:
                    enc_out = [self.encode_source(cad_rgb[m], cad_mask[m],
                                                  return_tokens=True)
                               for m in range(cad_rgb.shape[0])]
                    conds = torch.cat([c for c, _ in enc_out], 0)       # [M,C,1,1]
                    tmpls = [tk for _, tk in enc_out]
                else:
                    conds = torch.cat([self.encode_source(cad_rgb[m], cad_mask[m])
                                       for m in range(cad_rgb.shape[0])], 0)
        if want_tmpl and tmpls is None:
            raise ValueError('object-aware fusion needs tmpls with precomputed conds')
        M, V = conds.shape[0], rgb.shape[0]
        obj_masks, uv_out, epi_out, feats = [], [], [], []
        self.hull_out = []
        # one RGB guide per view, shared by every object's mask. Outside ctx: the
        # upsampler is trained even when the trunk runs under no_grad
        guide = self.guided_up.encode(rgb) if self.guided_up is not None else None
        for m in range(M):
            with ctx():
                if return_epi:
                    _, enc_f, _, a = self._view_features(
                        conds[m:m + 1], rgb, K, R, t, image_hw, return_aux=True,
                        tmpl=tmpls[m] if want_tmpl else None)
                    epi_out.append(a)
                else:
                    _, enc_f, _ = self._view_features(
                        conds[m:m + 1], rgb, K, R, t, image_hw,
                        tmpl=tmpls[m] if want_tmpl else None)
            if getattr(self.fusion, 'hull', False) and self.use_fusion:
                self.hull_out.append(self.fusion.last_hull)
            if return_uv and self.point_uv is not None and priors is not None:
                # before the shape decoder's correction: the point branch is being
                # asked what the fused features say, not what the decoder made of
                # them, and keeping the split here leaves the mask path untouched.
                # Before feat_corrupt too: the washing-out exists to give the
                # decoder something to repair, and the point branch repairs
                # nothing -- with it, a shape-prior run would ask the branch a
                # harder question than the run without, and the two would not
                # compare.
                uv_out.append(self.point_uv(enc_f, priors[m][0], priors[m][1],
                                            return_logits=True))
            if feat_corrupt is not None:
                enc_f = feat_corrupt(enc_f)
            if self.shape_dec is not None and priors is not None:
                P_m, F_m = priors[m]
                enc_f = enc_f + self.shape_dec(enc_f, P_m, F_m)
            feats.append(enc_f)
        # the objects meet here, before the head, instead of only in the softmax
        if self.obj_mixer is not None:
            Fs = torch.stack(feats, 1)                                   # [V,M,C,h,w]
            feats = list((Fs + self.obj_mixer(Fs)).unbind(1))
        for enc_f in feats:
            mask_m = self.base.upsample_func(self.base.final(enc_f))    # [V,1,S,S]
            if guide is not None:
                mask_m = self.guided_up(mask_m, guide)
            obj_masks.append(mask_m)
        obj_logits = torch.cat(obj_masks, 1)                            # [V,M,S,S]
        bg = self.bg_bias.view(1, 1, 1, 1).expand(V, 1, *obj_logits.shape[-2:])
        out = torch.cat([bg, obj_logits], 1)                            # [V,M+1,S,S]
        if return_uv and return_epi:
            return out, uv_out, epi_out
        if return_epi:
            return out, epi_out
        return (out, uv_out) if return_uv else out

    def refine_logits(self, init, K, R, t, hull_res=96, hull_clip=3.0,
                      return_maps=False, delta_gain=1.0):
        """The consensus tail alone: init logits [V,M+1,S,S] -> refined logits.
        fp32 (stable log under amp); gradients flow through the hull ops back
        into whatever produced `init`. With return_maps also returns the LOO
        consensus [V,M,S,S] and coverage [V,1,S,S] (for visualization)."""
        V, S = init.shape[0], init.shape[-1]
        M = init.shape[1] - 1
        with torch.cuda.amp.autocast(enabled=False):
            prob = init.float().softmax(1)
            bias, cover = hull_consensus(prob[:, 1:], K, R, t, S,
                                         res=hull_res, clip=hull_clip)
            own = init.float()[:, 1:]                                # [V,M,S,S]
            # run the head at S/4: all three inputs are intrinsically low-res
            # (logits are x16-upsampled from the ViT grid, consensus comes from
            # an S/4 canvas) -> ~16x less head activation memory, no info lost
            s4 = max(S // 4, 64)
            x = torch.stack([own, bias, cover.expand(-1, M, -1, -1)],
                            2).reshape(V * M, 3, S, S)
            x = nn.functional.interpolate(x, size=(s4, s4), mode='bilinear',
                                          align_corners=False)
            delta = nn.functional.interpolate(self.consensus(x), size=(S, S),
                                              mode='bilinear', align_corners=False)
            refined = torch.cat([init.float()[:, :1],
                                 own + delta_gain * delta.reshape(V, M, S, S)], 1)
        return (refined, bias, cover) if return_maps else refined

    def forward_multiobj_refined(self, rgb, cad_rgb, cad_mask, K, R, t, image_hw,
                                 conds=None, hull_res=96, hull_clip=3.0):
        """forward_multiobj + LOO hull consensus + ConsensusHead residual.
        Requires self.consensus (ConsensusHead). Returns (refined, init)."""
        init = self.forward_multiobj(rgb, cad_rgb, cad_mask, K, R, t, image_hw,
                                     conds=conds)                    # [V,M+1,S,S]
        refined = self.refine_logits(init, K, R, t, hull_res, hull_clip)
        return refined, init

    def forward(self, rgb, cad_rgb, cad_mask, K, R, t, image_hw):
        """rgb [V,3,S,S]; cad_rgb [3,S,S] or [1,3,S,S]; cad_mask [1,S,S] or [1,1,S,S];
        K [V,3,3], R/t world->cam. Returns (mask_logits [V,1,S,S], vis_logits [V])."""
        if cad_rgb.dim() == 3:
            cad_rgb = cad_rgb[None]
        if cad_mask.dim() == 3:
            cad_mask = cad_mask[None]
        cond = self.encode_source(cad_rgb, cad_mask)      # [1,C,1,1]

        V = rgb.shape[0]
        encs, clss = [], []
        for i in range(V):
            enc_list, cls_list, _ = self.base.backbone(cond, rgb[i:i + 1], 0)
            encs.append(enc_list[-1])                     # [1,C,h,w]
            clss.append(cls_list[-1])                     # [1,C] per-view cls token
        enc = torch.cat(encs, 0)                          # [V,C,h,w]

        # cross-view fused, or the per-view baseline (fusion off)
        enc_f = self.fusion(enc, K, R, t, image_hw) if self.use_fusion else enc

        masks = torch.cat([self.base.upsample_func(self.base.final(enc_f[i:i + 1]))
                           for i in range(V)], 0)         # [V,1,S,S] logits
        # visibility by matching the CAD cond against each view's PRE-fusion feature
        vis = self.vis_head(cond.flatten(1), enc.mean(dim=(-1, -2)))   # [V] logits
        # pretrained per-view cls head (from CCMP) -> usable without training vis_head
        vis_base = torch.cat([self.base.cls_branch(clss[i]).reshape(1)
                              for i in range(V)], 0)      # [V] logits
        return masks, vis, vis_base


def build_multiview_ccmp(ckpt_path=None, image_size=256, device='cuda',
                         n_samples=32, num_heads=4, freeze_base=True,
                         backbone_size='large', backbone_type='dinov3',
                         extractor_type='dinov3_cn_large',
                         fusion_aux=False, fusion_gate=False, fusion_ckpt=False,
                         fusion_tmpl=0, fusion_tmpl_heads=4, fusion_tmpl_max=1024,
                         fusion_hull=False):
    base = ConditionalSegmentationModel(
        feat_extractor=extractor_type, extractor_depth=2, backbone_size=backbone_size,
        image_size=image_size, upsampler='bilinear', backbone_type=backbone_type,
        num_register_tokens=4)
    if ckpt_path:
        param = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        base.load_state_dict(param['encoder'], strict=True)
        del param
    model = MultiViewCCMP(base, n_samples=n_samples, num_heads=num_heads,
                          freeze_base=freeze_base, fusion_aux=fusion_aux,
                          fusion_gate=fusion_gate, fusion_ckpt=fusion_ckpt,
                          fusion_tmpl=fusion_tmpl,
                          fusion_tmpl_heads=fusion_tmpl_heads,
                          fusion_tmpl_max=fusion_tmpl_max,
                          fusion_hull=fusion_hull).to(device)
    return model


# ---------------------------------------------------------------- self-test
if __name__ == '__main__':
    torch.manual_seed(0)
    dev = 'cpu'
    S, V = 128, 2
    # small random-weight base (no ckpt) just to validate wiring end-to-end
    model = build_multiview_ccmp(ckpt_path=None, image_size=S, device=dev,
                                 n_samples=8, freeze_base=True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f'trainable params (fusion only): {n_train/1e6:.2f}M / total {n_total/1e6:.1f}M')

    # NOTE: with ckpt_path=None the DINOv3 backbone is randomly initialised and
    # emits NaN features (untrained ViT). That is NOT a bug in the fusion/heads.
    # To validate the integration wiring + gradient flow deterministically on CPU
    # we mock the backbone to return finite features; real runs load the ckpt.
    C = model.base.projector.out_channels
    hh = S // (14 if model.base.backbone_type == 'dinov2' else 16)
    def fake_backbone(cond, tgt, n_aux):
        return [torch.randn(1, C, hh, hh)], [torch.randn(1, C)], [None]
    del model.base._modules['backbone']          # allow assigning a plain fn
    model.base.backbone = fake_backbone

    rgb = torch.randn(V, 3, S, S)
    cad_rgb = torch.randn(3, S, S); cad_mask = (torch.rand(1, S, S) > 0.5).float()
    # fronto-parallel stereo: R=I, small x-baseline -> horizontal in-image epilines
    K = torch.tensor([[[100., 0, S / 2], [0, 100., S / 2], [0, 0, 1]]]).repeat(V, 1, 1)
    R = torch.stack([torch.eye(3) for _ in range(V)])
    t = torch.stack([torch.tensor([0.1 * i, 0., 0.]) for i in range(V)])

    masks, vis, vis_base = model(rgb, cad_rgb, cad_mask, K, R, t, (S, S))
    print('masks', tuple(masks.shape), '| vis', tuple(vis.shape))
    loss = masks.mean() + vis.mean(); loss.backward()
    g = model.fusion.q.weight.grad
    print('backward OK | fusion grad:', g is not None and torch.isfinite(g).all().item())

    # ---- multi-object competition forward ----
    M, Kt = 3, 2
    cad_rgb_mo = torch.randn(M, Kt, 3, S, S)
    cad_mask_mo = (torch.rand(M, Kt, 1, S, S) > 0.5).float()
    logits = model.forward_multiobj(rgb, cad_rgb_mo, cad_mask_mo, K, R, t, (S, S))
    print('multiobj logits', tuple(logits.shape), '(expect [V, M+1, S, S])')
    gt = torch.randint(0, M + 1, (V, S, S))
    ce = nn.CrossEntropyLoss()(logits, gt); ce.backward()
    print('multiobj CE backward OK | bg_bias grad:',
          model.bg_bias.grad is not None and torch.isfinite(model.bg_bias.grad).all().item())
