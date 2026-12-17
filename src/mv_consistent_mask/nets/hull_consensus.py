# coding=utf-8
"""Differentiable leave-one-out hull consensus (layer-2 shape prior).

Given per-view per-object softmax probabilities and calibrated cameras, carve a
voxel grid (soft AND across views in log-prob space = geometric mean, the 'gm'
mode validated at inference in infer_multiobj --hull_feedback), then reproject
the LEAVE-ONE-OUT consensus into each view: "where the OTHER views say this
object must be". Everything is differentiable w.r.t. the probabilities
(gather + functional scatter_reduce), so gradients flow back into the fusion
that produced them.

Used by:
  - train_epi.py --consensus_head   (training input to ConsensusHead)
  - infer_multiobj.py               (when the ckpt carries a consensus head)
"""
import torch
import torch.nn.functional as F


def _auto_center(R, t):
    """Least-squares closest point to all optical axes. R [V,3,3], t [V,3]."""
    with torch.no_grad():
        Rd, td = R.double(), t.double()
        C = -(Rd.transpose(1, 2) @ td[..., None])[..., 0]          # cam centers
        d = Rd[:, 2, :]                                            # optical axes
        P = torch.eye(3, dtype=torch.float64, device=R.device)[None] \
            - d[:, :, None] @ d[:, None, :]
        return torch.linalg.solve(P.sum(0), (P @ C[..., None]).sum(0)[..., 0]).float()


def hull_consensus(prob, K, R, t, S, res=96, size=1.0, clip=3.0,
                   center=None, canvas_stride=4):
    """LOO hull consensus maps from per-view object probabilities.

    Args:
        prob: [V, M, S, S] softmax prob of each object (background excluded).
              Gradients flow through this.
        K, R, t: [V,3,3], [V,3,3], [V,3] world->cam at image scale S.
        S: image size. res: voxels per grid side. size: grid side (calib units).
        clip: per-view log-prob floor (bounded veto). center: grid center
              (default: optical-axes intersection).
    Returns:
        bias  [V, M, S, S]  LOO consensus above the per-view background level,
                            clamped >= 0 ("rescue-only"), differentiable.
        cover [V, 1, S, S]  fraction of views whose frustum sees each pixel's
                            voxels (constant per scene, no grad).
    """
    V, M = prob.shape[:2]
    dev = prob.device
    prob = prob.float()                                            # fp32 under amp

    # ---- static per-scene geometry (no grad) ----
    with torch.no_grad():
        ctr = _auto_center(R, t) if center is None else center
        ax = (torch.arange(res, device=dev) + 0.5) / res - 0.5
        g = torch.stack(torch.meshgrid(ax, ax, ax, indexing='ij'), -1).reshape(-1, 3)
        pts = ctr[None] + g * size                                 # [N,3]
        Xc = torch.einsum('vij,nj->vni', R.float(), pts) + t.float()[:, None]
        z = Xc[..., 2].clamp(min=1e-9)
        u = (Xc @ K.float().transpose(1, 2))[..., 0] / z
        w = (Xc @ K.float().transpose(1, 2))[..., 1] / z
        ok = (Xc[..., 2] > 1e-6) & (u >= 0) & (u < S - 1) & (w >= 0) & (w < S - 1)
        idx = (w.long().clamp(0, S - 1) * S + u.long().clamp(0, S - 1))   # [V,N]
        S4 = S // canvas_stride
        idx4 = ((w.long().clamp(0, S - 1) // canvas_stride) * S4
                + (u.long().clamp(0, S - 1) // canvas_stride))            # [V,N]
        nv = ok.float().sum(0)                                            # [N]
        cover_vox = nv >= max(2.0, V - 2.0)
        okf = ok.float()

    pm = prob.reshape(V, M, S * S)
    rows = []                                    # (v, m) canvases, then stack
    for m in range(M):
        # per-view log-prob at each voxel's projection (bounded veto, 0 if unseen)
        lo = torch.stack([
            torch.where(ok[v],
                        torch.log(pm[v, m][idx[v]].clamp(min=1e-6)).clamp(min=-clip),
                        pm.new_zeros(()))
            for v in range(V)])                                    # [V,N]
        tot = lo.sum(0)
        for v in range(V):
            den = (nv - okf[v]).clamp(min=1.0)
            fused = (tot - lo[v]) / den                            # LOO gm (log)
            sel = ok[v] & cover_vox
            zero = pm.new_zeros(S4 * S4)
            if not bool(sel.any()):
                rows.append((v, m, zero)); continue
            fused = fused - fused[sel].median().detach()           # bg-level shift
            keep = sel & (fused > 0)
            rows.append((v, m, zero.scatter_reduce(0, idx4[v][keep], fused[keep],
                                                   reduce='amax', include_self=True)
                         if bool(keep.any()) else zero))
    canv = torch.stack([r[2] for r in sorted(rows, key=lambda r: (r[0], r[1]))])
    bias = F.interpolate(canv.reshape(V, M, S4, S4), size=(S, S),
                         mode='bilinear', align_corners=False)

    with torch.no_grad():
        cov = prob.new_zeros(V, S4 * S4)
        frac = (nv / max(V, 1)).float()
        for v in range(V):
            cov[v] = cov[v].scatter_reduce(0, idx4[v][ok[v]], frac[ok[v]],
                                           reduce='amax', include_self=True)
        cov = F.interpolate(cov.reshape(V, 1, S4, S4), size=(S, S),
                            mode='bilinear', align_corners=False)
    return bias, cov


@torch.no_grad()
def hull_occupancy(prob, K, R, t, S, res=64, clip=3.0, center=None, size=1.0):
    """Global (all-view) occupancy for 3D visualization (not LOO, no grad).

    Returns (pts [N,3] np, occ [M,N] np) where occ is the geometric-mean
    log-prob above the per-object background median, clamped >= 0.
    """
    V, M = prob.shape[:2]
    dev = prob.device
    prob = prob.float()
    ctr = _auto_center(R, t) if center is None else center
    ax = (torch.arange(res, device=dev) + 0.5) / res - 0.5
    g = torch.stack(torch.meshgrid(ax, ax, ax, indexing='ij'), -1).reshape(-1, 3)
    pts = ctr[None] + g * size
    Xc = torch.einsum('vij,nj->vni', R.float(), pts) + t.float()[:, None]
    z = Xc[..., 2].clamp(min=1e-9)
    u = (Xc @ K.float().transpose(1, 2))[..., 0] / z
    w = (Xc @ K.float().transpose(1, 2))[..., 1] / z
    ok = (Xc[..., 2] > 1e-6) & (u >= 0) & (u < S - 1) & (w >= 0) & (w < S - 1)
    idx = (w.long().clamp(0, S - 1) * S + u.long().clamp(0, S - 1))
    nv = ok.float().sum(0)
    cov = nv >= max(2.0, V - 2.0)
    pm = prob.reshape(V, M, S * S)
    occ = []
    for m in range(M):
        lo = torch.stack([
            torch.where(ok[v],
                        torch.log(pm[v, m][idx[v]].clamp(min=1e-6)).clamp(min=-clip),
                        pm.new_zeros(()))
            for v in range(V)])
        fused = lo.sum(0) / nv.clamp(min=1.0)
        fused = torch.where(cov, fused, torch.full_like(fused, -clip))
        fused = (fused - fused[cov].median()).clamp(min=0) if bool(cov.any()) \
            else torch.zeros_like(fused)
        occ.append(fused)
    return pts.cpu().numpy(), torch.stack(occ).cpu().numpy()


if __name__ == '__main__':                                         # CPU self-test
    torch.manual_seed(0)
    V, M, S = 4, 2, 64
    K = torch.tensor([[60., 0, S / 2], [0, 60., S / 2], [0, 0, 1]]).expand(V, 3, 3)
    # cameras on a ring looking at the origin
    Rs, ts = [], []
    for i in range(V):
        a = 2 * 3.14159 * i / V
        eye = torch.tensor([1.5 * torch.cos(torch.tensor(a)),
                            1.5 * torch.sin(torch.tensor(a)), 1.0])
        f = -eye / eye.norm()
        r = torch.linalg.cross(f, torch.tensor([0., 0., 1.])); r = r / r.norm()
        d = torch.linalg.cross(f, r)
        Rm = torch.stack([r, d, f]); Rs.append(Rm); ts.append(-Rm @ eye)
    R, t = torch.stack(Rs), torch.stack(ts)
    prob = torch.full((V, M, S, S), 0.02, requires_grad=True)
    with torch.no_grad():
        prob[:, 0, 24:40, 24:40] = 0.9                             # consistent blob
        prob[0, 0] = 0.02                                          # view 0 missed it
    bias, cov = hull_consensus(prob, K, R, t, S, res=48)
    print('bias', tuple(bias.shape), 'max', float(bias.max()),
          '| view0 center', float(bias[0, 0, 28:36, 28:36].mean()),
          '| cover', tuple(cov.shape), float(cov.max()))
    bias.sum().backward()
    print('grad flows:', prob.grad is not None and float(prob.grad.abs().sum()) > 0)
