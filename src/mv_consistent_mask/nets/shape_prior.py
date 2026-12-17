# coding=utf-8
"""Shape prior: lift the DENSE template features onto the CAD surface.

The conditioning path pools `dense [Kt,C,h,w]` down to a single vector, which
destroys every bit of spatial layout the templates carry. This module taps the
dense map *before* that pooling and attaches it to 3D surface points instead:

    {P [Mp,3] (object frame, mm), F [Mp,C]}

P holds the geometry (silhouette, proportions), F holds part identity ("this
point is the stem"). Templates are fixed per object, so this is computed once
and cached.

Extracted from infer_multiobj.save_template_cloud_viz (the --feat_viz check).
"""
import os
import glob
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def template_indices(cad_dir, Kt):
    """The same evenly-spaced template subset load_templates() picks, so the
    dense features handed in here line up with the loaded template images."""
    n_all = len(glob.glob(os.path.join(cad_dir, 'rgb', '*.png')))
    if n_all == 0:
        raise SystemExit(f'no templates in {cad_dir}/rgb')
    return ([round(j * (n_all - 1) / max(Kt - 1, 1)) for j in range(Kt)]
            if Kt > 1 else [0])


def unproject_to_surface(mesh_path, scale, views, K_cad, S_cad, feat,
                         n_pts=4096, device='cuda', seed=0, nvv=None):
    """Core lifting: sample the CAD surface, render each template view's depth
    for an occlusion test, and average the dense feature over the views that
    actually see each point.

    mesh_path/scale: mesh and the unit scale it was rendered at.
    views: list of dicts with 'R_co' and 't_co' (in the order feat's first axis
           is in). K_cad/S_cad: template intrinsics and size.
    feat: [Kt,C,h,w] dense features for exactly those views.

    Returns (P [Mp,3] mm object frame, Fp [Mp,C] on `device`, cnt [Mp]).
    """
    import trimesh
    from ..onboarding.nvdr_view import NvdrView

    mesh = trimesh.load(mesh_path, force='mesh')
    np.random.seed(seed)                                     # trimesh uses np.random
    P = np.asarray(trimesh.sample.sample_surface(mesh, n_pts)[0], np.float32) * scale

    dev = torch.device(device)
    if nvv is None:
        nvv = NvdrView(mesh_path, mesh_unit_scale=scale, device=str(dev))
    Pt = torch.tensor(P, dtype=torch.float32, device=dev)
    K_t = torch.tensor(np.asarray(K_cad, np.float32), device=dev)
    acc = torch.zeros(P.shape[0], feat.shape[1], device=dev)
    cnt = torch.zeros(P.shape[0], device=dev)

    for k, vm in enumerate(views):
        R = np.asarray(vm['R_co'], np.float32)
        t = np.asarray(vm['t_co'], np.float32)
        _, dmap, _ = nvv.render(R, t, np.asarray(K_cad, np.float32), S_cad, S_cad)
        dmap = torch.tensor(dmap, device=dev)
        Xc = Pt @ torch.tensor(R, device=dev).T + torch.tensor(t, device=dev)
        z = Xc[:, 2]
        uvw = Xc @ K_t.T
        u, w_ = uvw[:, 0] / z, uvw[:, 1] / z
        inb = (z > 0) & (u >= 0) & (u < S_cad - 1) & (w_ >= 0) & (w_ < S_cad - 1)
        dz = dmap[w_.long().clamp(0, S_cad - 1), u.long().clamp(0, S_cad - 1)]
        # visible = in frame, has depth, and on the first surface along the ray
        vis = inb & (dz > 0) & ((z - dz).abs() < torch.clamp(0.01 * z, min=3.0))
        if not bool(vis.any()):
            continue
        grid = torch.stack([u / (S_cad - 1) * 2 - 1,
                            w_ / (S_cad - 1) * 2 - 1], -1)[None, :, None]
        fs = F.grid_sample(feat[k:k + 1], grid, align_corners=True)[0, :, :, 0].T
        acc[vis] += fs[vis]
        cnt[vis] += 1

    keep = cnt > 0
    if not bool(keep.any()):
        raise RuntimeError(f'{mesh_path}: no surface point visible in any template')
    return (P[keep.cpu().numpy()], acc[keep] / cnt[keep, None],
            cnt[keep].cpu().numpy().astype(int))


def build_object_cloud(cad_dir, feat, n_pts=4096, device='cuda', seed=0):
    """Disk-based wrapper: read cad_dir/poses.json and lift `feat` onto the mesh.

    feat must be the dense features of exactly the templates that
    template_indices(cad_dir, feat.shape[0]) selects (= what load_templates loads).
    """
    pj = os.path.join(cad_dir, 'poses.json')
    if not os.path.exists(pj):
        raise SystemExit(f'no poses.json in {cad_dir}')
    meta = json.load(open(pj))

    # the scale the templates were rendered at. Newer poses.json records it;
    # older ones are recovered from the stored extent (self-consistent either way,
    # since the depth render and the sampled points use the same scale).
    if 'mesh_unit_scale' in meta:
        scale = float(meta['mesh_unit_scale'])
    else:
        import trimesh
        m = trimesh.load(meta['mesh'], force='mesh')
        raw = float((m.vertices.max(0) - m.vertices.min(0)).max())
        scale = float(meta['extent_mm']) / max(raw, 1e-9)

    vmeta = {v['id']: v for v in meta['views']}
    views = [vmeta[i] for i in template_indices(cad_dir, feat.shape[0])]
    return unproject_to_surface(meta['mesh'], scale, views, meta['K'],
                                int(meta['image_size']), feat,
                                n_pts=n_pts, device=device, seed=seed)


# ------------------------------------------------------------------ parts
def axis_parts(P, Fp, k=3, iters=60):
    """Split the cloud into k parts and return (labels [Mp], stats).

    Clustering runs on the 2-D (axial position, radius) profile, NOT on the
    axial coordinate alone: a stem carries very little surface area, so a 1-D
    split by axial position hands it to whichever neighbour has more points and
    the stem never forms its own cluster. Radius is what makes it separable.

    Parts come back ordered along the axis, sign fixed so index 0 is the flat
    end (small axial extent) -- the base of a glass. `stem_idx` in the returned
    stats flags the smallest-radius cluster, which is the check that the split
    actually found the stem.
    """
    c = P.mean(0)
    X = P - c
    axis = np.linalg.svd(X, full_matrices=False)[2][0]        # principal direction
    h = X @ axis
    radial = np.linalg.norm(X - h[:, None] * axis[None], axis=1)

    # normalise both axes so neither dominates the distance
    hn = (h - h.min()) / max(h.ptp(), 1e-9)
    rn = radial / max(radial.max(), 1e-9)
    Z = np.stack([hn, rn], 1)

    # k-means++ style init on the axial axis, then Lloyd in 2-D
    cent = np.stack([np.linspace(0.1, 0.9, k),
                     np.full(k, float(rn.mean()))], 1)
    for _ in range(iters):
        d = ((Z[:, None, :] - cent[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            if (lab == j).any():
                cent[j] = Z[lab == j].mean(0)

    order = np.argsort(cent[:, 0])                            # bottom -> top
    lab = np.argsort(order)[lab]

    def ext(j):
        hj = h[lab == j]
        return float(hj.max() - hj.min()) if hj.size else 0.0

    if ext(k - 1) < ext(0):                                   # flat end -> index 0
        lab = (k - 1) - lab

    stats = []
    for j in range(k):
        m = lab == j
        stats.append(dict(idx=j, n=int(m.sum()),
                          radius=float(radial[m].mean()) if m.any() else 0.0,
                          extent=ext(j),
                          mean_feat=Fp[torch.from_numpy(m).to(Fp.device)].mean(0)))
    stem_idx = int(np.argmin([s['radius'] for s in stats]))
    for s_ in stats:
        s_['is_stem'] = (s_['idx'] == stem_idx)
    return lab, stats


# ------------------------------------------------------------------ sampling
def fps(P, n, seed=0):
    """Farthest point sampling: indices of n points spread over the surface.

    trimesh samples proportional to AREA, so a wine glass's stem -- long but
    thin -- gets almost nothing. FPS spreads geometrically instead, which pulls
    the stem back up to a fair share. That matters here: the stem is the
    structure the shape prior exists to draw.
    """
    Pt = torch.as_tensor(P, dtype=torch.float32)
    N = Pt.shape[0]
    if n >= N:
        return np.arange(N)
    idx = torch.zeros(n, dtype=torch.long)
    idx[0] = int(seed) % N
    d = torch.full((N,), float('inf'))
    for i in range(1, n):
        d = torch.minimum(d, (Pt - Pt[idx[i - 1]]).pow(2).sum(1))
        idx[i] = int(d.argmax())
    return idx.numpy()


# ------------------------------------------------------------------ corruption
def _damage_field(enc_f, p, alpha_hi, min_clean, field, global_frac, generator):
    """Pick which views are damaged and how, shared by every corruption mode.

    Returns (idx [n], keep [n,1,h,w]) or None when nothing is damaged. keep is 1
    where the view is intact and alpha where the damage is fully on, so alpha is
    the FRACTION OF THE DEVIATION THAT SURVIVES -- a lower alpha_hi is harsher,
    and alpha_hi=0 is a total erase.
    """
    V, C, h, w_ = enc_f.shape
    n_max = max(0, V - int(min_clean))
    if p <= 0 or n_max == 0:
        return None
    dev, dt = enc_f.device, enc_f.dtype
    r = torch.rand(V, device=dev, generator=generator)
    idx = (r < p).nonzero().flatten()
    if idx.numel() == 0:
        return None
    if idx.numel() > n_max:
        idx = idx[torch.randperm(idx.numel(), device=dev, generator=generator)[:n_max]]
    n = idx.numel()

    alpha = torch.rand(n, 1, 1, 1, device=dev, generator=generator).to(dt) * alpha_hi
    g = torch.rand(n, 1, field, field, device=dev, generator=generator).to(dt)
    wf = F.interpolate(g, size=(h, w_), mode='bilinear', align_corners=False)
    wf = ((wf - 0.35) / 0.3).clamp(0, 1)                        # smooth blobs, 0..1
    if global_frac > 0:
        whole = (torch.rand(n, 1, 1, 1, device=dev, generator=generator) < global_frac)
        wf = torch.where(whole, torch.ones_like(wf), wf)
    return idx, 1.0 - wf * (1.0 - alpha)                        # 1 = intact, alpha = erased


def bg_target(enc_f, bg_mask):
    """[V,C,h,w] + bg_mask [V,h,w] -> [V,C,1,1] mean of that view's BACKGROUND tokens.

    Pass as `target` to make the damage pull toward background instead of the
    view's own spatial mean. The spatial mean is a signature no real failure
    produces; a transparent object's tokens look like the background behind it.
    So this is the out-of-distribution damage that tells apart a decoder that
    reconstructs shape from one that learned to undo `corrupt_view_features`.

    A view with no background tokens keeps its spatial mean.
    """
    V, C, h, w = enc_f.shape
    m = bg_mask.reshape(V, 1, h * w).to(enc_f.dtype)
    n = m.sum(-1, keepdim=True)
    flat = enc_f.reshape(V, C, h * w)
    bg = (flat * m).sum(-1, keepdim=True) / n.clamp(min=1.0)
    mu = flat.mean(-1, keepdim=True)
    return torch.where(n > 0, bg, mu)[..., None]                # [V,C,1,1]


def corrupt_view_features(enc_f, p=0.35, alpha_hi=0.4, min_clean=3,
                          field=4, global_frac=0.15, generator=None, target=None):
    """Erase the object's layout from PARTS of a random subset of views.

    The existing failure augmentation corrupts LOGITS, which sit after the shape
    decoder -- it teaches the consensus tail to rescue a dead view, but the
    decoder never sees the damage and so is never asked to compensate. This is
    the same idea one stage earlier, which is what turns "the evidence here is
    gone, draw the shape anyway" into a gradient the decoder receives.

    The damage is SPATIAL, not whole-view. Flattening an entire view leaves the
    decoder nothing to work with: every token becomes identical, so CA returns
    the same answer everywhere, SA has no neighbour that knows anything, and the
    CAD prior alone cannot say where in the image the object is (that is exactly
    what the ungrounded variant lacks). Cross-view consensus can rescue a fully
    dead view; a shape decoder cannot. Damaging a region instead leaves intact
    tokens around it, which is both learnable and the failure we actually target:
    the bowl is visible, the stem is not, and the shape has to come from the
    neighbours plus the CAD structure.

    Per corrupted view a low-frequency field w in [0,1] decides where the damage
    lands, and enc_f is pulled toward its spatial mean by (1 - w*(1-alpha)).
    global_frac of the corrupted views are flattened whole anyway, so a run with
    the consensus tail still sees that case.

    At least min_clean views are left untouched.

    target [V,C,1,1]: pull the damaged regions toward this instead of the view's
    spatial mean (see bg_target). None reproduces the training-time damage
    exactly, so the default path is unchanged.
    """
    dmg = _damage_field(enc_f, p, alpha_hi, min_clean, field, global_frac, generator)
    if dmg is None:
        return enc_f
    idx, keep = dmg
    mu = (enc_f[idx].mean(dim=(-1, -2), keepdim=True) if target is None
          else target[idx].to(enc_f.dtype))                     # [n,C,1,1]
    out = enc_f.clone()
    out[idx] = mu + keep * (enc_f[idx] - mu)
    return out


def corrupt_view_features_tokens(enc_f, p=0.35, alpha_hi=0.4, min_clean=3,
                                 field=4, global_frac=0.15, src_mask=None,
                                 generator=None):
    """Damage a region by replacing it with REAL tokens from elsewhere in the view.

    Every corruption that pulls a region toward a mean -- the view's spatial mean
    or its background mean, which are nearly the same vector because background
    fills ~97% of a GSO frame -- destroys that region's variance. One trigger
    covers all of them ("this patch collapsed, redraw it from the prior"), so a
    decoder can survive every such corruption while learning nothing about shape.

    A transparent glass does not collapse its tokens: it shows the background
    THROUGH itself, so the tokens carry real, high-variance background content
    that is merely the WRONG content. This reproduces that failure -- same view
    selection, same blob geometry, same alpha semantics, but each damaged token
    is blended toward a token drawn at random from src_mask (the view's
    background) instead of toward a constant.

    src_mask [V,h,w]: where replacement tokens are drawn from. None = anywhere.
    """
    dmg = _damage_field(enc_f, p, alpha_hi, min_clean, field, global_frac, generator)
    if dmg is None:
        return enc_f
    idx, keep = dmg
    V, C, h, w_ = enc_f.shape
    dev = enc_f.device
    flat = enc_f.reshape(V, C, h * w_)
    out = enc_f.clone()
    for k, v in enumerate(idx.tolist()):
        pool = (src_mask[v].reshape(-1).nonzero().flatten()
                if src_mask is not None else None)
        if pool is None or pool.numel() == 0:
            pool = torch.arange(h * w_, device=dev)
        pick = pool[torch.randint(pool.numel(), (h * w_,), device=dev,
                                  generator=generator)]
        src = flat[v][:, pick].reshape(C, h, w_)
        out[v] = keep[k] * enc_f[v] + (1.0 - keep[k]) * src
    return out


# ------------------------------------------------------------------ decoder
def fourier_pe(x, n_freqs=10):
    """x [..., D] in roughly [-1,1] -> [..., D*2*n_freqs] sin/cos features.

    A raw coordinate through a linear layer can only express an almost-linear
    function of position; Fourier features let the network say "am I near THIS
    spot". The dot product of two such encodings is a function of their
    difference, which is what makes the positional term act as a proximity
    kernel -- the property the grounded (B) variant relies on.
    """
    f = 2.0 ** torch.arange(n_freqs, device=x.device, dtype=x.dtype) * np.pi
    a = x[..., None] * f                                    # [...,D,n_freqs]
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class ShapeDecoder(nn.Module):
    """Inject CAD surface structure into the fused view features.

    Sits between EpipolarFusion and the mask head, once per object:

        enc_f' = enc_f + ShapeDecoder(enc_f, P, F)

    Query  = the view's tokens.
    Key/Value = one token per CAD surface point, W_f*F_j + PE(P_j).

      CA  "which part of the object am I"  -- matches tokens to surface points
      SA  "my neighbour is the bowl bottom, so I am the stem" -- propagates that
          along the token grid, which is how a structure with no local evidence
          (a transparent stem) gets drawn at all

    P enters the KEY and the VALUE. On the key side it only helps once it is in
    the same frame as the query (the grounded variant, `uv=`); on the value side
    it always helps, because the token receives "where on the object I am",
    which is what lets SA follow the object's structure.

    The output projection is zero-initialised: at step 0 the module is exactly
    the identity, so training starts from the current model's behaviour.
    """

    def __init__(self, embed_dim=1024, feat_dim=768, dim=256, n_layers=2,
                 n_heads=4, n_freqs=10, mlp_ratio=2.0):
        super().__init__()
        self.dim = dim
        self.n_freqs = n_freqs
        self.q_proj = nn.Linear(embed_dim, dim)
        self.f_proj = nn.Linear(feat_dim, dim)
        self.p_proj = nn.Linear(3 * 2 * n_freqs, dim)
        # grounded variant (B): image-space position on BOTH sides, same encoder,
        # so <PE(token uv), PE(point uv)> is a proximity term. Unused when uv=None.
        self.uv_proj = nn.Linear(2 * 2 * n_freqs, dim)

        self.ca = nn.ModuleList()
        self.sa = nn.ModuleList()
        self.mlp = nn.ModuleList()
        self.n_ca = nn.ModuleList()
        self.n_kv = nn.ModuleList()
        self.n_sa = nn.ModuleList()
        self.n_mlp = nn.ModuleList()
        for _ in range(n_layers):
            self.ca.append(nn.MultiheadAttention(dim, n_heads, batch_first=True))
            self.sa.append(nn.MultiheadAttention(dim, n_heads, batch_first=True))
            h = int(dim * mlp_ratio)
            self.mlp.append(nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim)))
            self.n_ca.append(nn.LayerNorm(dim))
            self.n_kv.append(nn.LayerNorm(dim))
            self.n_sa.append(nn.LayerNorm(dim))
            self.n_mlp.append(nn.LayerNorm(dim))

        self.out = nn.Linear(dim, embed_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def point_tokens(self, P, Fp, uv=None):
        """P [N,3] normalised to ~[-1,1], Fp [N,Cf] -> [N,dim] (or [V,N,dim] with uv)."""
        tok = self.f_proj(Fp) + self.p_proj(fourier_pe(P, self.n_freqs))
        if uv is not None:                                  # grounded (B)
            tok = tok[None] + self.uv_proj(fourier_pe(uv, self.n_freqs))
        return tok

    def forward(self, enc_f, P, Fp, uv=None, token_uv=None, return_attn=False):
        """enc_f [V,C,h,w]; P [N,3]; Fp [N,Cf].
        uv [V,N,2] and token_uv [h*w,2] (both normalised) enable the grounded
        variant; leave them None for the ungrounded (A) one.
        Returns delta [V,C,h,w]. With return_attn, also a dict carrying every
        way the image tokens and the surface tokens can be compared:

          attn  list of each layer's cross-attention [V,h*w,N]
          q0    the query before any layer, [V,h*w,dim]
          qf    the query after all of them, [V,h*w,dim]
          kv    the surface tokens, [V,N,dim]

        They are not interchangeable. By the second layer the query has been
        mixed across tokens by self-attention, so a per-token correspondence can
        exist in layer 0 and be averaged away by the last. And q0 is the pair kv
        was actually built to be compared against, while qf has accumulated
        residuals and need not stay in that space at all."""
        V, C, h, w = enc_f.shape
        q = self.q_proj(enc_f.permute(0, 2, 3, 1).reshape(V, h * w, C))
        if token_uv is not None:
            q = q + self.uv_proj(fourier_pe(token_uv, self.n_freqs))[None]

        kv = self.point_tokens(P, Fp, uv)
        kv = kv[None].expand(V, -1, -1) if kv.dim() == 2 else kv

        attn_all = []
        q0 = q
        for i in range(len(self.ca)):
            k = self.n_kv[i](kv)
            a, attn_w = self.ca[i](self.n_ca[i](q), k, k,
                                   need_weights=return_attn, average_attn_weights=True)
            if return_attn:
                attn_all.append(attn_w)
            q = q + a
            s = self.n_sa[i](q)
            q = q + self.sa[i](s, s, s, need_weights=False)[0]
            q = q + self.mlp[i](self.n_mlp[i](q))

        d = self.out(q).reshape(V, h, w, C).permute(0, 3, 1, 2)
        if return_attn:
            return d, {'attn': attn_all, 'q0': q0, 'qf': q, 'kv': kv}
        return d


if __name__ == '__main__':                                  # CPU self-test
    torch.manual_seed(0)
    V, C, h, w, N, Cf = 3, 64, 8, 8, 40, 32
    dec = ShapeDecoder(embed_dim=C, feat_dim=Cf, dim=32, n_layers=2, n_heads=4)
    enc = torch.randn(V, C, h, w)
    P = torch.randn(N, 3).clamp(-1, 1)
    Fp = torch.randn(N, Cf)

    d = dec(enc, P, Fp)
    print('A: delta', tuple(d.shape), '| zero-init -> identity at step 0:',
          bool((d == 0).all()))

    (enc + dec(enc, P, Fp)).pow(2).mean().backward()
    g = sum(float(p.grad.abs().sum()) for p in dec.parameters() if p.grad is not None)
    print('   gradients reach the decoder:', g > 0)

    uv = torch.rand(V, N, 2) * 2 - 1
    tuv = torch.stack(torch.meshgrid(torch.linspace(-1, 1, h),
                                     torch.linspace(-1, 1, w), indexing='ij'),
                      -1).reshape(-1, 2)
    d2, rd = dec(enc, P, Fp, uv=uv, token_uv=tuv, return_attn=True)
    aw = rd['attn'][-1]
    print('B: delta', tuple(d2.shape), '| attn', tuple(aw.shape), '| rows sum to 1:',
          bool(torch.allclose(aw.sum(-1), torch.ones(V, h * w), atol=1e-4)))

    # FPS must not let a thin structure vanish the way area sampling does
    rng = np.random.RandomState(0)
    pts = np.concatenate([rng.randn(400, 3) * [1, 1, .1],       # wide bowl-ish disc
                          rng.randn(20, 3) * [.05, .05, 2]])    # thin stem-ish rod
    sel = fps(pts, 40)
    thin = np.abs(pts[:, 2]) > 1.0
    print(f'   fps: thin part {thin.mean():.1%} of input -> {thin[sel].mean():.1%} of picks')

    print('   params @ (embed 1024, feat 768, dim 256, 2 layers):',
          f'{sum(p.numel() for p in ShapeDecoder().parameters()) / 1e6:.2f}M')

    # corruption must damage PART of a view, not all of it: a flattened view has
    # no intact neighbour to reason from and the decoder cannot recover it
    torch.manual_seed(3)
    e = torch.randn(8, 16, 32, 32)
    c = corrupt_view_features(e, p=0.5, alpha_hi=0.4, min_clean=3)
    var_before = e.var(dim=(-1, -2)).mean(1)
    var_after = c.var(dim=(-1, -2)).mean(1)
    hit = (var_after < 0.95 * var_before)
    print(f'\n   corrupt: {int(hit.sum())}/8 views touched '
          f'(min_clean=3 -> at most 5)')
    for v in torch.nonzero(hit).flatten()[:2]:
        d = (c[v] - e[v]).abs().mean(0)                     # [h,w] damage map
        frac = float((d > d.max() * 0.25).float().mean())
        print(f'     view {int(v)}: spatial variance {float(var_after[v]/var_before[v]):.2f}x, '
              f'{frac:.0%} of the grid damaged  <- partial, not the whole view')
