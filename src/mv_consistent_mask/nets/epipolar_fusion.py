# coding=utf-8
"""Epipolar cross-view fusion layer for multi-view CCMP.

Given per-view patch-feature maps + calibration, each query view's patches pull
features from the OTHER views along their epipolar lines (not the whole image),
attention-weighted, and add them back (residual). Inspired by
"Epipolar Transformer for Multi-view Human Pose Estimation" (He et al., CVPR'20),
adapted to feature-token maps and N views.

Calibration convention: K [V,3,3], R [V,3,3], t [V,3] are WORLD->CAM.
The feature map is assumed to cover the full image (image_hw), so image pixels
map linearly to the Hf x Wf feature grid.

Self-test:  python epipolar_fusion.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def skew(v):  # [...,3] -> [...,3,3]
    z = torch.zeros_like(v[..., 0])
    return torch.stack([
        torch.stack([z, -v[..., 2], v[..., 1]], -1),
        torch.stack([v[..., 2], z, -v[..., 0]], -1),
        torch.stack([-v[..., 1], v[..., 0], z], -1),
    ], -2)


def fundamental_matrices(K, R, t):
    """All ordered pairs. Returns Fmat [V,V,3,3] with x_j^T F[i,j] x_i = 0."""
    V = K.shape[0]
    Kinv = torch.inverse(K)
    Fmat = K.new_zeros(V, V, 3, 3)
    for i in range(V):
        for j in range(V):
            if i == j:
                continue
            Rij = R[j] @ R[i].transpose(-1, -2)
            tij = t[j] - Rij @ t[i]
            E = skew(tij) @ Rij
            Fmat[i, j] = Kinv[j].transpose(-1, -2) @ E @ Kinv[i]
    return Fmat


def grid_pixel_centers(Hf, Wf, H, W, device):
    """Image-pixel coords (homogeneous) of each feature-grid cell center. [L,3]"""
    ys = (torch.arange(Hf, device=device) + 0.5) * (H / Hf)
    xs = (torch.arange(Wf, device=device) + 0.5) * (W / Wf)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    ones = torch.ones_like(gx)
    return torch.stack([gx.reshape(-1), gy.reshape(-1), ones.reshape(-1)], -1)  # [L,3]


class EpipolarFusion(nn.Module):
    """Cross-view fusion along epipolar lines.

    aux=True adds one logit per (query token, source view) that says "nothing on
    this line matches". Two things need it and neither can be had without it:

      gate    the sources are averaged arithmetically, so a view where the point
              is behind the object or behind a hand votes as loudly as one that
              sees it. With the logit the mean is weighted by that confidence.
      sup     the softmax over samples is a choice of DEPTH and the GT pose knows
              which one is right, but only for tokens the object covers. The
              logit is the class the other tokens are trained into, so the loss
              has somewhere to put "this token has no correspondent".

    hull=True adds the epipolar hull evidence. A small head reads every sample's
    feature and says whether that sample is on the object in its own view (o_j,
    [L, n] logits); the max along the line says whether token x's ray hits the
    object in view j at all (m_ij), and the mean over the source views without
    the lowest one (one view may have a hand in front) is h_i(x). That is a soft
    visual hull, and it gates the averaged update per channel,
    g = 2 sigmoid(a h + b), with a, b zero-initialised so the layer at step 0
    is the plain one. A stray blob whose rays miss the object in the other
    views gets a different update from a part the other views see. Sources whose
    line leaves the image count as 1 (a camera does not carve what it does not
    see). o_j is supervised from the GT masks by the training script, which
    reads self.last_hull after the forward.

    hull='add' feeds h_i to the features instead of gating the update: a
    Linear 1 -> C (zero-init) of h_i is added to the residual next to the
    update, F' = LN(F + W_o update + w h). The gate only rescales what the
    other views send, and with a small update that is a small change whatever
    the gate does; here the hull signal reaches the head on its own. hull=True
    is the gate, as in the runs that predate the option.

    grad_ckpt recomputes each (i, j) block on the backward pass instead of
    keeping it. The sampled features are [L, n, C] and there are V(V-1) of them,
    so memory is linear in n_samples -- at 128 the activations alone are four
    times what the layer was written for.
    """

    def __init__(self, dim, n_samples=32, num_heads=4, aux=False, gate=False,
                 grad_ckpt=False, tmpl_dim=0, tmpl_in=768, tmpl_heads=4, hull=False):
        super().__init__()
        self.n_samples = n_samples
        self.nh = num_heads
        self.aux, self.gate, self.grad_ckpt = aux or gate, gate, grad_ckpt
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        # near-identity start (fusion adds ~0 at init so the pretrained per-view
        # behavior is preserved) but NON-zero so gradients still reach q/k/v.
        nn.init.normal_(self.proj.weight, std=1e-4)
        nn.init.zeros_(self.proj.bias)
        # "no match on this line". Starts at zero, i.e. confidence 0.5 for every
        # source, which makes the weighted mean identical to the plain one.
        self.none = nn.Linear(dim, 1) if self.aux else None
        if self.none is not None:
            nn.init.zeros_(self.none.weight)
            nn.init.zeros_(self.none.bias)
        # Object-aware query (tmpl_dim > 0). Before a view's tokens query the other
        # views' epipolar lines, each token first reads the object's templates:
        # the dense template features inside the template masks, [N_t, tmpl_in],
        # the very tensor the multi-template conditioning mask-pools into its one
        # cond vector. Token p attends over those N_t template tokens -- "which
        # part of THIS object do I look like" -- and the answer is added to its
        # query. The epipolar match is then made with part-aware queries, so a
        # sample on the same part of the same object scores higher, which a
        # pooled cond vector cannot say (two wine glasses pool to cos 0.96).
        # Both sides are projected to tmpl_dim; t_o is zero-initialised, so the
        # layer at step 0 is the plain one.
        self.tmpl_dim = tmpl_dim
        if tmpl_dim:
            assert tmpl_dim % tmpl_heads == 0
            self.tmpl_heads = tmpl_heads
            self.t_q = nn.Linear(dim, tmpl_dim)
            self.t_k = nn.Linear(tmpl_in, tmpl_dim)
            self.t_v = nn.Linear(tmpl_in, tmpl_dim)
            self.t_o = nn.Linear(tmpl_dim, dim)
            nn.init.zeros_(self.t_o.weight)
            nn.init.zeros_(self.t_o.bias)
        if hull not in (False, True, 'gate', 'add'):
            raise ValueError(f'hull must be False, True / "gate" or "add", not {hull!r}')
        self.hull_mode = None if not hull else ('add' if hull == 'add' else 'gate')
        self.hull = bool(hull)
        # depth_shared (inference switch, no weights): sample the SAME 3D points
        # on view i's pixel ray in every other view and take one softmax over
        # depth on the view-averaged scores (see _ray_samples / forward).
        self.depth_shared = False
        self.depth_min_views = 1
        self.depth_spacing = 'inverse'
        # ray_hybrid (enable_ray_hybrid): BOTH messages -- the per-view epipolar
        # one and the depth-shared one -- with a null slot in the depth softmax
        self.ray_hybrid = False
        # inference dial, no weights: added to the null logit. < 0 weakens the null
        # (more of the epipolar message kept); -20 is the plain layer + full ray
        self.ray_null_offset = 0.0
        # inference diagnostic: {'i': view, 'out': []} -> for that view, every call
        # appends where each patch's samples land and the weights they got
        self.capture = None
        self.last_hull = None      # per forward: [{i, j, olog, pix, valid}], h [V,L]
        if hull:
            self.obj = nn.Linear(dim, 1)
        if self.hull_mode == 'gate':
            self.hull_a = nn.Parameter(torch.zeros(dim))
            self.hull_b = nn.Parameter(torch.zeros(dim))
        elif self.hull_mode == 'add':
            self.hull_w = nn.Linear(1, dim)
            nn.init.zeros_(self.hull_w.weight)
            nn.init.zeros_(self.hull_w.bias)

    def enable_ray_hybrid(self, null_bias=-4.0):
        """Per-view epipolar message (fills the object from any one view) + the
        depth-shared message (needs the views to agree on a depth), and a null
        slot in the depth softmax: w_null = "no depth the views agree on".

          c   = 1 - w_null                           agreement, per token
          agg = c * mean_j(epipolar_j) + ray_scale * ray

        so the epipolar evidence is kept where the views agree on the object and
        damped where they agree on nothing (stray blobs, a look-alike elsewhere).
        Adds ray_null (Linear C->1 on the query) and ray_scale [C]. At init the
        null logit is null_bias (low: c ~ 1) and ray_scale is 0, so the layer
        starts as the plain per-view one -- an existing fusion checkpoint loads
        with only these two fresh."""
        dim = self.q.in_features
        dev = self.q.weight.device
        self.ray_hybrid = True
        self.depth_shared = True
        self.ray_null = nn.Linear(dim, 1).to(dev)
        nn.init.zeros_(self.ray_null.weight)
        nn.init.constant_(self.ray_null.bias, float(null_bias))
        self.ray_scale = nn.Parameter(torch.zeros(dim, device=dev))
        return self

    def _tmpl_message(self, q, tk, tv):
        """q [L,C], tk/tv [N_t,d] -> [L,C]: what the template tokens q resembles
        say, mapped back into the query space."""
        L, h = q.shape[0], self.tmpl_heads
        dh = self.tmpl_dim // h
        Q = self.t_q(q).view(L, h, dh).transpose(0, 1)               # [h,L,dh]
        Kt = tk.view(-1, h, dh).transpose(0, 1)                      # [h,N_t,dh]
        Vt = tv.view(-1, h, dh).transpose(0, 1)
        m = F.scaled_dot_product_attention(Q, Kt.to(Q.dtype), Vt.to(Q.dtype))
        return self.t_o(m.transpose(0, 1).reshape(L, self.tmpl_dim))

    def _sample_along_lines(self, lines, H, W):
        """lines [L,3] (a,b,c) -> sample pixels [L,n,2] + valid mask [L,n]."""
        L = lines.shape[0]
        n = self.n_samples
        a, b, c = lines[:, 0], lines[:, 1], lines[:, 2]
        horiz = a.abs() <= b.abs()                       # more horizontal -> sweep x
        # sweep x
        xs = torch.linspace(0, W - 1, n, device=lines.device)[None].expand(L, n)
        ys = -(a[:, None] * xs + c[:, None]) / (b[:, None] + 1e-9)
        # sweep y (for steep lines)
        ys2 = torch.linspace(0, H - 1, n, device=lines.device)[None].expand(L, n)
        xs2 = -(b[:, None] * ys2 + c[:, None]) / (a[:, None] + 1e-9)
        X = torch.where(horiz[:, None], xs, xs2)
        Y = torch.where(horiz[:, None], ys, ys2)
        pix = torch.stack([X, Y], -1)                    # [L,n,2]
        valid = (X >= 0) & (X <= W - 1) & (Y >= 0) & (Y <= H - 1)
        return pix, valid

    def _gather(self, feat_j, pix, H, W):
        """feat_j [C,Hf,Wf], pix [L,n,2] image coords -> [C,L,n] via bilinear sample."""
        C = feat_j.shape[0]
        gx = pix[..., 0] / (W - 1) * 2 - 1
        gy = pix[..., 1] / (H - 1) * 2 - 1
        grid = torch.stack([gx, gy], -1)[None]           # [1,L,n,2]
        out = F.grid_sample(feat_j[None], grid, mode='bilinear',
                            align_corners=True, padding_mode='zeros')  # [1,C,L,n]
        return out[0]

    @staticmethod
    def _project(X, K, R, t, H, W):
        """World points X [...,3] -> pixels [...,2] and in-image / in-front mask."""
        Xc = X @ R.transpose(0, 1) + t
        z = Xc[..., 2]
        uv = (Xc @ K.transpose(0, 1))[..., :2] / z[..., None].clamp(min=1e-9)
        valid = (z > 1e-9) & (uv[..., 0] >= 0) & (uv[..., 0] <= W - 1) \
            & (uv[..., 1] >= 0) & (uv[..., 1] <= H - 1)
        return uv, valid

    def _ray_samples(self, i, K, R, t, P, H, W, n_cand=256, min_views=None, spacing=None):
        """n 3D points on each of view i's pixel rays, shared by every other view.

        The depth range is found from the cameras, not set in metres: depths are
        tried from 0.02 to 50 times the mean baseline (so the range scales with
        the scene, as the fundamental matrices do), and per ray the n samples
        span, uniformly in inverse depth, the stretch some other camera sees.
        min_views (default self.depth_min_views = 1): how many other cameras must
        see a depth for it to count; 'half' = at least half of them, which on a
        rig looking at a shared workspace keeps the workspace and drops the
        stretch right in front of a camera that only the opposite camera sees;
        'half_adapt' = the same, but lowered per ray to the most cameras that see
        any depth of it, so a ray off the shared workspace (seen by two at most)
        still gets its samples instead of no message at all.
        spacing (default self.depth_spacing = 'inverse'): 'inverse' spaces the n
        samples uniformly in inverse depth, 'depth' uniformly in depth. Returns X [L,n,3] and has [L] (False: no
        depth is seen by that many cameras)."""
        V, n = K.shape[0], self.n_samples
        Rt = R[i].transpose(0, 1)
        Ci = -Rt @ t[i]                                                   # [3]
        D = (Rt @ (torch.inverse(K[i]) @ P.transpose(0, 1))).transpose(0, 1)  # [L,3], cam-i z = 1
        others = [j for j in range(V) if j != i]
        base = torch.stack([(-R[j].transpose(0, 1) @ t[j] - Ci).norm() for j in others]).mean()
        inv = torch.linspace(1 / (0.02 * base.item()), 1 / (50 * base.item()), n_cand,
                             device=P.device)                             # near -> far
        Xc = Ci + (1 / inv)[None, :, None] * D[:, None, :]                # [L,n_cand,3]
        nseen = torch.zeros(Xc.shape[:2], device=P.device)
        for j in others:
            nseen += self._project(Xc, K[j], R[j], t[j], H, W)[1].float()
        mv = self.depth_min_views if min_views is None else min_views
        if mv in ('half', 'half_adapt'):
            thr = torch.full_like(nseen[:, 0], float(-(-len(others) // 2)))
            if mv == 'half_adapt':
                thr = torch.minimum(thr, nseen.max(-1).values).clamp(min=1)
        else:
            thr = torch.full_like(nseen[:, 0], float(min(int(mv), len(others))))
        seen = nseen >= thr[:, None]
        idx = torch.arange(n_cand, device=P.device)
        first = torch.where(seen, idx, n_cand).min(-1).values
        last = torch.where(seen, idx, -1).max(-1).values
        has = last >= first
        lo = inv[first.clamp(max=n_cand - 1)]
        hi = inv[last.clamp(min=0)]
        u = torch.linspace(0, 1, n, device=P.device)
        if (self.depth_spacing if spacing is None else spacing) == 'depth':
            d = 1 / lo[:, None] + (1 / hi - 1 / lo)[:, None] * u          # [L,n]
        else:
            d = 1 / (lo[:, None] + (hi - lo)[:, None] * u)
        return Ci + d[..., None] * D[:, None, :], has

    def forward(self, feats, K, R, t, image_hw, return_aux=False, tmpl=None):
        """feats [V,C,Hf,Wf], K/R/t world->cam. Returns fused feats [V,C,Hf,Wf].

        return_aux also returns, per ordered pair, the raw scores over the
        samples and where those samples sit -- what a depth supervision needs.
        tmpl [N_t, tmpl_in]: the object's template tokens, required when
        tmpl_dim > 0.
        """
        V, C, Hf, Wf = feats.shape
        H, W = image_hw
        L = Hf * Wf
        dev = feats.device
        Fmat = fundamental_matrices(K, R, t)
        P = grid_pixel_centers(Hf, Wf, H, W, dev)        # [L,3]
        flat = feats.reshape(V, C, L)                    # [V,C,L]

        def pair(q, feat_j, pix, valid):
            """One (i, j) -> (fused [L,C], score [L,n], objectness logits [L,n] or None)."""
            samp = self._gather(feat_j, pix, H, W).permute(1, 2, 0)       # [L,n,C]
            k = self.k(samp); v = self.v(samp)                            # [L,n,C]
            score = (q[:, None, :] * k).sum(-1) / (C ** 0.5)              # [L,n]
            # softmax over samples; rows with no valid sample -> zero weights
            # (masked softmax without -inf, so no NaN and grad still flows to q)
            w = torch.exp(score - score.max(dim=-1, keepdim=True).values)
            w = w * valid.float()
            w = w / (w.sum(-1, keepdim=True) + 1e-9)                      # [L,n]
            olog = self.obj(samp)[..., 0] if self.hull else None          # [L,n]
            return (w[..., None] * v).sum(1), score, olog

        tk = tv = None
        if self.tmpl_dim:
            if tmpl is None or tmpl.shape[0] == 0:
                raise ValueError('tmpl_dim > 0 needs the object\'s template tokens')
            tk, tv = self.t_k(tmpl), self.t_v(tmpl)      # [N_t,d], once per object
        out_views, aux, hull_pairs, hs = [], [], [], []
        for i in range(V):
            q = self.q(flat[i].transpose(0, 1))          # [L,C]
            if tk is not None:
                q = q + self._tmpl_message(q, tk, tv)    # object-aware query
            fused_sources, confs, hits = [], [], []
            cap = self.capture is not None and i == self.capture['i']
            rec = {'P': P[:, :2].float().cpu(), 'epi': {}} if cap else None
            if self.depth_shared:
                # one set of 3D points per ray; a depth is scored by every view
                # that sees it, the scores are averaged over those views and a
                # single softmax over depth weights all views alike. The value
                # is the mean over the views that see each depth; folding that
                # mean into the weight (w / cnt) lets every view be reduced to
                # [L,C] on its own, so with grad_ckpt only the inputs are kept.
                # geometry in fp32 outside autocast: in fp16 the z clamp (1e-9)
                # is 0 and pixels of points near a camera plane overflow to inf;
                # unseen samples are moved into the image (their weight is 0)
                # because an inf grid makes grid_sample return NaN and NaN * 0 = NaN
                with torch.no_grad(), torch.autocast(dev.type, enabled=False):
                    Kf, Rf, tf, Pf = K.float(), R.float(), t.float(), P.float()
                    X, has = self._ray_samples(i, Kf, Rf, tf, Pf, H, W)   # [L,n,3]
                    js = [j for j in range(V) if j != i]
                    pv = []
                    for j in js:
                        pix, valid = self._project(X, Kf[j], Rf[j], tf[j], H, W)
                        valid = valid & has[:, None]
                        pv.append((torch.where(valid[..., None], pix, torch.zeros_like(pix)), valid))
                ck = self.grad_ckpt and self.training

                def score_j(q_, f_, pix_):
                    samp = self._gather(f_, pix_, H, W).permute(1, 2, 0)      # [L,n,C]
                    return (q_[:, None, :] * self.k(samp)).sum(-1) / (C ** 0.5)

                def value_j(w_, f_, pix_):
                    samp = self._gather(f_, pix_, H, W).permute(1, 2, 0)
                    return (w_[..., None] * self.v(samp)).sum(1)               # [L,C]

                scs = [checkpoint(score_j, q, feats[j], pix, use_reentrant=False) if ck
                       else score_j(q, feats[j], pix) for j, (pix, _) in zip(js, pv)]
                # the depth softmax in fp32 (in fp16 the 1e-9 below is 0 -> 0/0)
                Sv = torch.stack(scs, 0).float()                               # [V-1,L,n]
                Mv = torch.stack([m for _, m in pv], 0).float()
                cnt = Mv.sum(0)
                sm = (Sv * Mv).sum(0) / cnt.clamp(min=1)                       # [L,n]
                # mask before exp: a ray no other camera sees (all cnt == 0) would
                # otherwise give exp(0 + 1e4) = inf, and inf * 0 = NaN
                sm = sm.masked_fill(cnt == 0, -1e4)
                ok = (cnt > 0).to(sm.dtype)
                if self.ray_hybrid:
                    # null slot: always available, so a ray with no seen depth
                    # puts all its weight there (c = 0) instead of nowhere
                    s0 = self.ray_null(q).float() + self.ray_null_offset      # [L,1]
                    sm = torch.cat([sm, s0], 1)
                    ok = torch.cat([ok, torch.ones_like(s0)], 1)
                w = torch.exp(sm - sm.max(-1, keepdim=True).values)
                w = w * ok
                w = w / (w.sum(-1, keepdim=True) + 1e-9)
                if cap:      # w over depth (+ null last when hybrid), shared by all views
                    rec.update(js=js, ray_w=w.float().cpu(),
                               ray_pix=torch.stack([q_ for q_, _ in pv]).float().cpu(),
                               ray_valid=torch.stack([m_ for _, m_ in pv]).cpu())
                if self.ray_hybrid:
                    agree = 1 - w[:, -1]                                       # [L]
                    w = w[:, :-1]
                wn = w / cnt.clamp(min=1)
                acc = 0
                for j, (pix, m) in zip(js, pv):
                    wj = wn * m.to(wn.dtype)
                    acc = acc + (checkpoint(value_j, wj, feats[j], pix, use_reentrant=False) if ck
                                 else value_j(wj, feats[j], pix))
                if self.ray_hybrid:
                    ray_msg = acc
                else:
                    fused_sources.append(acc)
            for j in range(V):
                if i == j or (self.depth_shared and not self.ray_hybrid):
                    continue
                with torch.no_grad():
                    lines = (Fmat[i, j] @ P.transpose(0, 1)).transpose(0, 1)  # [L,3]
                    pix, valid = self._sample_along_lines(lines, H, W)        # [L,n,2],[L,n]
                if self.grad_ckpt and self.training and not (return_aux or self.aux):
                    f, olog = checkpoint(lambda a, b, c, d: (lambda r: (r[0], r[2]))(pair(a, b, c, d)),
                                         q, feats[j], pix, valid, use_reentrant=False)
                    score = None
                else:
                    f, score, olog = pair(q, feats[j], pix, valid)
                    if cap:  # the per-view softmax over the line's samples, as pair() takes it
                        we = torch.exp(score - score.max(-1, keepdim=True).values) * valid.float()
                        we = we / (we.sum(-1, keepdim=True) + 1e-9)
                        rec['epi'][j] = (pix.float().cpu(), valid.cpu(), we.float().cpu())
                fused_sources.append(f)
                if self.hull:
                    hull_pairs.append(dict(i=i, j=j, olog=olog, pix=pix, valid=valid))
                    hit = torch.sigmoid(olog.masked_fill(~valid, -1e4).max(-1).values)
                    hits.append(torch.where(valid.any(-1), hit, torch.ones_like(hit)))
                if self.aux:
                    # log-odds of "some sample" against "none of them"
                    lse = torch.logsumexp(score.masked_fill(~valid, -1e4), -1)  # [L]
                    nil = self.none(q)[..., 0]                                  # [L]
                    confs.append(torch.sigmoid(lse - nil))                      # [L]
                    if return_aux:
                        aux.append(dict(i=i, j=j, score=score, pix=pix,
                                        valid=valid, none=nil))
            if self.gate and confs:
                cw = torch.stack(confs, 0)                                # [V-1,L]
                cw = cw / (cw.sum(0, keepdim=True) + 1e-6)
                agg = (torch.stack(fused_sources, 0) * cw[..., None]).sum(0)
            else:
                agg = torch.stack(fused_sources, 0).mean(0)               # [L,C]
            if self.ray_hybrid:
                agg = agree[:, None].to(agg.dtype) * agg + self.ray_scale.to(agg.dtype) * ray_msg.to(agg.dtype)
            if self.hull:
                hm = torch.stack(hits, 0)                                 # [V-1,L]
                if hm.shape[0] > 1:                                       # drop the lowest
                    hm = hm.sort(0).values[1:]
                h = hm.mean(0)                                            # [L]
                hs.append(h)
                if self.hull_mode == 'gate':
                    g = 2 * torch.sigmoid(h[:, None] * self.hull_a + self.hull_b)  # [L,C]
                    agg = agg * g.to(agg.dtype)
            if cap:
                self.capture['out'].append(rec)
            upd = self.proj(agg)                                         # residual
            if self.hull_mode == 'add':
                upd = upd + self.hull_w(h[:, None].to(upd.dtype))        # w h, [L,C]
            new = self.norm(flat[i].transpose(0, 1) + upd)               # [L,C]
            out_views.append(new.transpose(0, 1).reshape(C, Hf, Wf))
        out = torch.stack(out_views, 0)
        if self.hull:
            self.last_hull = dict(pairs=hull_pairs, h=torch.stack(hs, 0) if hs else None)
        return (out, aux) if return_aux else out


# ---------------------------------------------------------------- self-test
if __name__ == '__main__':
    torch.manual_seed(0)
    V, C, Hf, Wf = 3, 32, 8, 8
    H, W = 128, 128
    feats = torch.randn(V, C, Hf, Wf, requires_grad=True)
    # synthetic calibration: 3 cams around origin looking at it
    import math
    K = torch.tensor([[[100., 0, W / 2], [0, 100., H / 2], [0, 0, 1]]]).repeat(V, 1, 1)
    R = torch.zeros(V, 3, 3); t = torch.zeros(V, 3)
    for i in range(V):
        ang = i * 0.6
        Ry = torch.tensor([[math.cos(ang), 0, math.sin(ang)],
                           [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
        R[i] = Ry
        t[i] = torch.tensor([0., 0., 1.0])   # 1m in front
    layer = EpipolarFusion(C, n_samples=16, num_heads=4)
    out = layer(feats, K, R, t, (H, W))
    print('in ', tuple(feats.shape), '-> out', tuple(out.shape))
    loss = out.mean(); loss.backward()
    print('backward OK | grad on feats:', feats.grad is not None,
          '| grad on q.weight:', layer.q.weight.grad is not None)
    print('output finite:', torch.isfinite(out).all().item())
    # hull: at init the gate is 1, so the output equals the plain layer's
    hl = EpipolarFusion(C, n_samples=16, num_heads=4, hull=True)
    sd = {k: v for k, v in hl.state_dict().items()}
    sd.update(layer.state_dict())
    hl.load_state_dict(sd)
    out_h = hl(feats, K, R, t, (H, W))
    print('hull at init == plain:', torch.allclose(out_h, out, atol=1e-6),
          '| h', tuple(hl.last_hull['h'].shape), '| pairs', len(hl.last_hull['pairs']))
    out_h.mean().backward()
    print('grad on hull_a:', hl.hull_a.grad.abs().sum().item() > 0,
          '| grad on obj:', hl.obj.weight.grad is not None)
    hl.grad_ckpt = True
    hl.zero_grad()
    out_c = hl(feats, K, R, t, (H, W))
    out_c.mean().backward()
    print('grad_ckpt same output:', torch.allclose(out_c, out_h, atol=1e-6))
    # hull='add': also the plain layer at init, and the hull signal has a path
    ha = EpipolarFusion(C, n_samples=16, num_heads=4, hull='add')
    sd = {k: v for k, v in ha.state_dict().items()}
    sd.update(layer.state_dict())
    ha.load_state_dict(sd)
    out_a = ha(feats, K, R, t, (H, W))
    print('hull=add at init == plain:', torch.allclose(out_a, out, atol=1e-6))
    out_a.mean().backward()
    print('grad on hull_w:', ha.hull_w.weight.grad.abs().sum().item() > 0)
    # depth_shared: same weights, shared 3D samples; same scene scaled x10 -> same output
    layer.depth_shared = True
    with torch.no_grad():
        o1 = layer(feats, K, R, t, (H, W))
        o2 = layer(feats, K, R, t * 10, (H, W))
    print('depth_shared finite:', torch.isfinite(o1).all().item(),
          '| scale-free:', torch.allclose(o1, o2, atol=1e-4))
    # training path: grad checkpointing gives the same output and gradients
    layer.train(); layer.depth_shared = True
    f1 = feats.detach().clone().requires_grad_(True)
    layer.grad_ckpt = False; o3 = layer(f1, K, R, t, (H, W)); o3.square().mean().backward()
    g3 = f1.grad.clone(); f1.grad = None
    layer.grad_ckpt = True; o4 = layer(f1, K, R, t, (H, W)); o4.square().mean().backward()
    print('depth_shared grad_ckpt same output / grad:', torch.allclose(o3, o4, atol=1e-6),
          torch.allclose(g3, f1.grad, atol=1e-6))
    layer.grad_ckpt = False
    # ray_hybrid: starts as the plain layer (ray_scale 0, null low), both new
    # parameters get gradients, finite, grad_ckpt gives the same output
    hy = EpipolarFusion(C, n_samples=16, num_heads=4)
    hy.load_state_dict(layer.state_dict())
    hy.enable_ray_hybrid(null_bias=-20.0)          # c = 1 exactly -> plain output
    hy.depth_min_views = 'half'
    hy.eval()
    with torch.no_grad():
        layer.depth_shared = False
        o_plain = layer(feats, K, R, t, (H, W))
        o_hy = hy(feats, K, R, t, (H, W))
    print('ray_hybrid at init == plain (null -20):', torch.allclose(o_plain, o_hy, atol=1e-5))
    hy.enable_ray_hybrid()                          # default null_bias
    hy.load_state_dict(layer.state_dict(), strict=False)
    hy.train()
    f2 = feats.detach().clone().requires_grad_(True)
    o5 = hy(f2, K, R, t, (H, W)); o5.square().mean().backward()
    print('ray_hybrid finite:', torch.isfinite(o5).all().item(),
          '| grad ray_null:', hy.ray_null.weight.grad.abs().sum().item() > 0,
          '| grad ray_scale:', hy.ray_scale.grad.abs().sum().item() > 0)
    hy.zero_grad(); hy.grad_ckpt = True
    f3 = feats.detach().clone().requires_grad_(True)
    o6 = hy(f3, K, R, t, (H, W)); o6.square().mean().backward()
    print('ray_hybrid grad_ckpt same output:', torch.allclose(o5, o6, atol=1e-6))
    # the shared 3D samples must land on the same epipolar lines the plain
    # layer samples: pixel distance of their projections to l = F x
    Fm = fundamental_matrices(K, R, t)
    Pc = grid_pixel_centers(Hf, Wf, H, W, feats.device)
    Xs, has = layer._ray_samples(0, K, R, t, Pc, H, W)
    for j in (1, 2):
        uv, ok = layer._project(Xs, K[j], R[j], t[j], H, W)
        ln = (Fm[0, j] @ Pc.transpose(0, 1)).transpose(0, 1)               # [L,3]
        d = ((ln[:, None, :2] * uv).sum(-1) + ln[:, None, 2]).abs() / ln[:, :2].norm(dim=-1)[:, None]
        print(f'view 0 -> {j}: rays seen {has.float().mean():.2f}, samples in image '
              f'{ok.float().mean():.2f}, max distance to epipolar line {d[ok].max():.2e} px')
