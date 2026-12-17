# coding=utf-8
"""Point queries that say where each CAD surface point lands, in every view.

The ShapeDecoder asks an image token which surface point it is. That question
was measured and the answer carries nothing: the attention's picks did not beat
a permutation of themselves in any view (viz_attn_matches.py), because the
segmentation loss only ever asked whether a patch is the object and never which
part of it. This module asks the question the other way round, and supervises it.

    ShapeDecoder   query = image tokens (1024 per view)  -> which point am I
    here           query = surface points (512)          -> where do I land

Reversing it is not a preference. It removes, by construction, each thing that
was measured to be broken:

  resolution   the object covers 10-60 of the 32x32 tokens, too few for a stable
               PnP. The number of correspondences is now set by the point cloud,
               not by the feature grid.
  collapse     a softmax over 512 points put 3-5 of them under every token. There
               is no softmax over points here; each point regresses a coordinate.
  the hub      a dominant query mean biases every token toward the same point.
               With no matching there is no such term.
  supervision  uv and visibility come from the GT pose (gen_data/build_uv_targets)
               so the correspondence is taught rather than hoped for.

Cross-view mixing is a self-attention over the V views of one point, so a point
hidden in this view can take its place from the views that see it -- the reason
for keeping all views in one module instead of running a single-view head eight
times.

Symmetry is the part that cannot be designed away. A rotationally symmetric can
has several equally correct answers, and an L1 to one of them trains the model
toward their average, which is no answer at all. The group acts on the points as
a permutation, so uv_loss takes those permutations and scores the best one.
"""
import numpy as np
import torch
import torch.nn as nn

from .shape_prior import fourier_pe


class PointUVHead(nn.Module):
    """[V,C,h,w] + (P, F) -> per point and view, a pixel and a visibility logit.

    Per layer, in this order:

      CA        each view's point queries read that view's image tokens. Weights
                are shared across views, so nothing depends on how the views are
                ordered.
      SA-point  points talk along the surface. This is what lets a point with no
                evidence of its own -- a transparent stem, a hidden face -- be
                placed by its neighbours.
      SA-view   the V copies of one point talk to each other. Multi-view fusion
                happens inside the point rather than after PnP, which is the
                whole reason the rig is calibrated.

    Image tokens carry their own pixel position (Fourier, same encoder as the
    ShapeDecoder's), since a query asking "where am I" cannot be answered by
    features that do not know where they are.
    """

    def __init__(self, embed_dim=1024, feat_dim=768, dim=256, n_layers=2,
                 n_heads=4, n_freqs=10, mlp_ratio=2.0, mode='reg'):
        super().__init__()
        if mode not in ('reg', 'cls'):
            raise ValueError(f'mode must be reg or cls, not {mode!r}')
        self.dim, self.n_freqs, self.mode = dim, n_freqs, mode
        self.f_proj = nn.Linear(feat_dim, dim)              # point identity
        self.p_proj = nn.Linear(3 * 2 * n_freqs, dim)       # point position
        self.k_proj = nn.Linear(embed_dim, dim)             # image tokens
        self.uv_proj = nn.Linear(2 * 2 * n_freqs, dim)      # their pixel position

        self.ca, self.sa_p, self.sa_v, self.mlp = (nn.ModuleList() for _ in range(4))
        self.n_q, self.n_kv, self.n_p, self.n_v, self.n_m = (
            nn.ModuleList() for _ in range(5))
        for _ in range(n_layers):
            self.ca.append(nn.MultiheadAttention(dim, n_heads, batch_first=True))
            self.sa_p.append(nn.MultiheadAttention(dim, n_heads, batch_first=True))
            self.sa_v.append(nn.MultiheadAttention(dim, n_heads, batch_first=True))
            h = int(dim * mlp_ratio)
            self.mlp.append(nn.Sequential(nn.Linear(dim, h), nn.GELU(),
                                          nn.Linear(h, dim)))
            for lst in (self.n_q, self.n_kv, self.n_p, self.n_v, self.n_m):
                lst.append(nn.LayerNorm(dim))

        if mode == 'reg':
            # (u, v, visibility). uv through a sigmoid, matching the [0,1] targets;
            # visibility stays a logit so the loss can use BCE-with-logits.
            self.out = nn.Linear(dim, 3)
        else:
            # Which token, or none. A point scores every image token by a dot
            # product and one more logit says "not in this view"; see uv_cls_loss
            # for why a choice among cells replaces the regressed pixel.
            self.n_out = nn.LayerNorm(dim)     # both sides normed: the dot starts
            self.m_q = nn.Linear(dim, dim)     # small and the softmax near uniform
            self.m_k = nn.Linear(dim, dim)
            self.inv = nn.Linear(dim, 1)

    def token_uv(self, h, w, device, dtype):
        """Pixel centres of the token grid, normalised to [-1,1] for the encoder."""
        y, x = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                              torch.arange(w, device=device, dtype=dtype),
                              indexing='ij')
        return torch.stack([(x + 0.5) / w * 2 - 1, (y + 0.5) / h * 2 - 1],
                           -1).reshape(-1, 2)

    def forward(self, enc_f, P, Fp, return_feat=False, return_logits=False):
        """enc_f [V,C,h,w]; P [N,3] in ~[-1,1]; Fp [N,Cf].

        Returns (uv [V,N,2] in [0,1], vis_logit [V,N]), and with return_feat the
        point features [V,N,dim] as well -- what a mask branch would splat back
        onto the image grid.

        mode='cls' returns the same two, decoded: uv is the centre of the
        highest-scoring cell and vis_logit the log-odds of "some cell" against
        "not in this view", so PnP and every reader of (uv, vis) is unchanged.
        return_logits appends the raw [V,N,h*w+1] scores (last = not visible)
        that the loss needs; it is None in 'reg' mode.
        """
        V, C, h, w = enc_f.shape
        kv = self.k_proj(enc_f.permute(0, 2, 3, 1).reshape(V, h * w, C))
        kv = kv + self.uv_proj(fourier_pe(
            self.token_uv(h, w, enc_f.device, kv.dtype), self.n_freqs))[None]

        q = (self.f_proj(Fp) + self.p_proj(fourier_pe(P, self.n_freqs)))  # [N,dim]
        q = q[None].expand(V, -1, -1).contiguous()                        # [V,N,dim]
        N = q.shape[1]

        for i in range(len(self.ca)):
            k = self.n_kv[i](kv)
            q = q + self.ca[i](self.n_q[i](q), k, k, need_weights=False)[0]
            s = self.n_p[i](q)
            q = q + self.sa_p[i](s, s, s, need_weights=False)[0]
            # [V,N,d] -> [N,V,d]: the sequence is the views, one point at a time
            t = self.n_v[i](q).transpose(0, 1)
            q = q + self.sa_v[i](t, t, t, need_weights=False)[0].transpose(0, 1)
            q = q + self.mlp[i](self.n_m[i](q))

        if self.mode == 'reg':
            o = self.out(q)                                               # [V,N,3]
            uv, vis_logit, logits = o[..., :2].sigmoid(), o[..., 2], None
        else:
            k = self.m_k(self.n_kv[-1](kv))                               # [V,hw,d]
            s = torch.einsum('vnd,vkd->vnk', self.m_q(self.n_out(q)), k) / self.dim ** 0.5
            inv = self.inv(q)                                             # [V,N,1]
            logits = torch.cat([s, inv], -1)                              # [V,N,hw+1]
            uv = cell_centres(s.argmax(-1), h, w)
            vis_logit = torch.logsumexp(s, -1) - inv[..., 0]
        out = (uv, vis_logit)
        if return_feat:
            out = out + (q,)
        if return_logits:
            out = out + (logits,)
        return out


def cell_centres(idx, h, w):
    """Flat token index -> the centre of that cell as uv in [0,1]."""
    return torch.stack([(idx % w).float() + 0.5, (idx // w).float() + 0.5],
                       -1) / torch.tensor([w, h], device=idx.device,
                                          dtype=torch.float32)


def uv_to_cell(uv, h, w):
    """uv [...,2] in [0,1] -> (flat index, column, row) of the token it falls in.

    uv is normalised by the ORIGINAL image and the model sees it resized to a
    square, so a token is 1/w of the width and 1/h of the height whatever the
    aspect; check_uv_pnp.py --quantize measured this exact grid."""
    c = (uv[..., 0] * w).long().clamp(0, w - 1)
    r = (uv[..., 1] * h).long().clamp(0, h - 1)
    return r * w + c, c, r


# ------------------------------------------------------------------ symmetry
def symmetry_perms(P, max_fold=12, tol=0.02, axis=None):
    """Point permutations the object's shape cannot distinguish.

    A rotationally symmetric object has several equally correct poses, so a point
    has several equally correct pixels, and an L1 to one of them pulls the
    prediction toward their average. Each symmetry maps the cloud onto itself,
    which on the sampled points is a permutation -- so the ambiguity is expressed
    as a list of index permutations and the loss keeps the best.

    Rotations about the principal axis are tested from max_fold DOWNWARDS, and
    the first fold that fits wins: a 12-fold ring also satisfies 6, 4, 3 and 2,
    and stopping at the smallest would keep half the ambiguity while claiming to
    have handled it. A fold counts when every rotated point has a neighbour
    within `tol` of the cloud's extent; the identity is always first.

    Returns [K,N] int64. K=1 means nothing symmetric was found, and the loss then
    costs the same as a plain L1.
    """
    P = np.asarray(P, np.float64)
    c = P.mean(0)
    X = P - c
    if axis is None:
        axis = np.linalg.svd(X, full_matrices=False)[2][0]
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    ext = float(np.abs(X).max()) * 2.0
    perms = [np.arange(len(P))]
    for fold in range(max_fold, 1, -1):
        ok = True
        cand = []
        for step in range(1, fold):
            th = 2 * np.pi * step / fold
            K = np.array([[0, -axis[2], axis[1]],
                          [axis[2], 0, -axis[0]],
                          [-axis[1], axis[0], 0]])
            R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
            Y = X @ R.T
            d = ((Y[:, None, :] - X[None]) ** 2).sum(-1)
            j = d.argmin(1)
            if np.sqrt(d[np.arange(len(P)), j]).max() > tol * ext:
                ok = False
                break
            cand.append(j)
        if ok:
            perms.extend(cand)
            break                       # largest fold that fits; it generates the rest
    return np.stack(perms).astype(np.int64)


# ------------------------------------------------------------------ loss
def uv_loss(uv, vis_logit, uv_gt, vis_gt, sym_perms=None, w_vis=0.2):
    """L1 on the pixels of visible points + BCE on visibility.

    uv/uv_gt [V,N,2], vis_logit/vis_gt [V,N]. sym_perms [K,N] scores every
    symmetry and keeps the best -- per SAMPLE, not per point, because a pose is
    one hypothesis for the whole object and mixing permutations point by point
    would invent a shape no rotation produces.

    Only visible points are supervised: an invisible point has no pixel, and the
    visibility head is what says so at inference.
    """
    m = vis_gt.float()
    denom = m.sum().clamp(min=1.0)
    if sym_perms is None or len(sym_perms) == 1:
        l1 = ((uv - uv_gt).abs().sum(-1) * m).sum() / denom
    else:
        cands = []
        for p_ in sym_perms:
            mp = vis_gt[:, p_].float()
            cands.append(((uv - uv_gt[:, p_]).abs().sum(-1) * mp).sum()
                         / mp.sum().clamp(min=1.0))
        l1 = torch.stack(cands).min()
    bce = nn.functional.binary_cross_entropy_with_logits(vis_logit, m)
    return l1 + w_vis * bce, l1.detach(), bce.detach()


def uv_cls_loss(logits, uv_gt, vis_gt, h, w, sym_perms=None, w_inv=1.0):
    """CE over which token each point lands in, or "not in this view".

    Regressing the pixel with L1 has a known optimum when the answer is unknown:
    the median of the candidates, which for a point that could be anywhere on
    the object is the object's centre -- and every point collapsing there is what
    uv_rel ~ 1 measured. A softmax over cells has no such optimum; not knowing
    spreads the mass instead of inventing one answer, and a symmetric object can
    put it on several cells at once. The cost is the cell: --quantize 32 on the
    GSO targets put the joint-PnP ceiling at 0.42 deg / 1.0 mm.

    logits [V,N,h*w+1], last = not visible. uv_gt [V,N,2], vis_gt [V,N].
    Visible points are the question and are averaged on their own; the invisible
    ones only teach the last logit and are weighted by w_inv, since about half of
    every view is the far side and would otherwise dominate the mean.

    The symmetry that scores best is chosen per sample, as in uv_loss.
    Returns (loss, best permutation [N], stats) where stats are under no_grad:
      top1 / top3   GT cell in the top-k of the h*w+1, visible points only
      top1_nb       argmax within one cell of the GT cell (Chebyshev)
      vis_acc       "not visible" argmax or not, against vis_gt, every point
      chance        1 / (cells the visible points occupy), per view, averaged --
                    what picking a cell on the object at random scores
    """
    V, N, C = logits.shape
    hw = h * w
    assert C == hw + 1, (C, h, w)
    perms = (sym_perms if sym_perms is not None and len(sym_perms) > 1
             else torch.arange(N, device=logits.device)[None])
    lf = logits.float().reshape(V * N, C)
    best = None
    for p_ in perms:
        vg = vis_gt[:, p_]
        tgt = torch.where(vg, uv_to_cell(uv_gt[:, p_], h, w)[0],
                          torch.full_like(vg, hw, dtype=torch.long))
        ce = nn.functional.cross_entropy(lf, tgt.reshape(-1),
                                         reduction='none').reshape(V, N)
        m = vg.float()
        l_v = (ce * m).sum() / m.sum().clamp(min=1.0)
        l_i = (ce * (1 - m)).sum() / (1 - m).sum().clamp(min=1.0)
        loss = l_v + w_inv * l_i
        if best is None or float(loss) < float(best[0]):
            best = (loss, p_, tgt, vg)
    loss, p_, tgt, vg = best

    with torch.no_grad():
        top3 = lf.topk(3, -1).indices.reshape(V, N, 3)
        arg = top3[..., 0]
        m = vg
        nv = m.float().sum().clamp(min=1.0)
        top1 = float(((arg == tgt) & m).float().sum() / nv)
        top3a = float(((top3 == tgt[..., None]).any(-1) & m).float().sum() / nv)
        ac, ar = arg % w, arg // w
        tc, tr = tgt % w, tgt // w
        nb = (arg < hw) & ((ac - tc).abs() <= 1) & ((ar - tr).abs() <= 1)
        top1_nb = float((nb & m).float().sum() / nv)
        vis_acc = float(((arg < hw) == m).float().mean())
        ch = []
        for v in range(V):
            if bool(m[v].any()):
                ch.append(1.0 / len(torch.unique(tgt[v][m[v]])))
        chance = sum(ch) / max(len(ch), 1)
    return loss, p_, {'top1': top1, 'top3': top3a, 'top1_nb': top1_nb,
                      'vis_acc': vis_acc, 'chance': chance}


def centroid_baseline(uv_gt, vis_gt):
    """The score of knowing the object is there and nothing else.

    Every point predicted at the visible points' mean pixel. The branch has to
    beat this by a wide margin before anything it produces is a correspondence
    rather than a detection, so it is logged next to the loss rather than
    computed once and forgotten.
    """
    m = vis_gt.float()[..., None]
    mu = (uv_gt * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1.0)
    return (((uv_gt - mu).abs().sum(-1) * vis_gt.float()).sum()
            / vis_gt.float().sum().clamp(min=1.0))


if __name__ == '__main__':                                  # CPU self-test
    torch.manual_seed(0)
    V, C, h, w, N, Cf = 8, 64, 8, 8, 40, 32
    net = PointUVHead(embed_dim=C, feat_dim=Cf, dim=32, n_layers=2, n_heads=4)
    enc = torch.randn(V, C, h, w)
    P = torch.randn(N, 3).clamp(-1, 1)
    Fp = torch.randn(N, Cf)

    uv, vl = net(enc, P, Fp)
    print('uv', tuple(uv.shape), 'vis', tuple(vl.shape),
          '| uv inside [0,1]:', bool(((uv >= 0) & (uv <= 1)).all()))

    # a view must be able to disagree with the others: if the output did not
    # depend on that view's image, the branch would be predicting the CAD alone
    e2 = enc.clone(); e2[3] = torch.randn(C, h, w)
    uv2, _ = net(e2, P, Fp)
    d = (uv2 - uv).abs().mean(dim=(1, 2))
    print('changing view 3 moves it most in view 3:', bool(d.argmax() == 3),
          '| other views also move (cross-view SA):', bool(d.sum() > d[3]))

    # symmetry: a ring of points is n-fold symmetric, a random cloud is not
    th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], 1)
    print('ring -> perms', symmetry_perms(ring, axis=np.array([0., 0., 1.])).shape[0],
          '| random ->', symmetry_perms(np.random.randn(64, 3)).shape[0])

    uv_gt = torch.rand(V, N, 2)
    vis_gt = torch.rand(V, N) > 0.3
    loss, l1, bce = uv_loss(uv, vl, uv_gt, vis_gt)
    print(f'loss {float(loss):.4f} (l1 {float(l1):.4f}, bce {float(bce):.4f})'
          f' | centroid baseline {float(centroid_baseline(uv_gt, vis_gt)):.4f}')
    loss.backward()
    g = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
    print('gradients reach the branch:', g > 0)
    # cls: the same questions of the token-choice head
    cnet = PointUVHead(embed_dim=C, feat_dim=Cf, dim=32, n_layers=2, n_heads=4,
                       mode='cls')
    cuv, cvl, clg = cnet(enc, P, Fp, return_logits=True)
    print('cls uv', tuple(cuv.shape), 'vis', tuple(cvl.shape), 'logits', tuple(clg.shape),
          '| uv are cell centres:',
          bool(torch.allclose((cuv * torch.tensor([w, h]) - 0.5).round(),
                              cuv * torch.tensor([w, h]) - 0.5, atol=1e-4)))
    closs, _, st = uv_cls_loss(clg, uv_gt, vis_gt, h, w,
                               torch.stack([torch.arange(N), torch.arange(N).flip(0)]))
    closs.backward()
    print(f'cls loss {float(closs):.4f} (uniform: 2 x log(hw+1) = '
          f'{2 * np.log(h * w + 1):.4f})', st)
    # a head that outputs the GT cells must score top1 = 1
    idx, _, _ = uv_to_cell(uv_gt, h, w)
    perfect = torch.full((V, N, h * w + 1), -20.0)
    perfect.scatter_(-1, torch.where(vis_gt, idx, h * w)[..., None], 20.0)
    _, _, st2 = uv_cls_loss(perfect, uv_gt, vis_gt, h, w)
    print('perfect logits ->', st2)
    print('params @ (1024, 768, 256, 2 layers):',
          f'{sum(p.numel() for p in PointUVHead().parameters()) / 1e6:.2f}M')
