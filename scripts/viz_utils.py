# coding=utf-8
"""Shared feature-visualization helpers (used by viz_features.py and
infer_multiobj.py --feat_viz)."""
import numpy as np
import cv2
import torch.nn.functional as F


def centered_corr(q_raw, t_raw):
    """Per query patch, max cosine to any template FG patch, after removing the
    shared mean component. Raw ConvNeXt cosines saturate (~0.95 everywhere: a
    dominant common component swamps the signal); centering makes the map
    discriminative. q_raw [N,C], t_raw [P,C] -> [N]."""
    mu = 0.5 * (q_raw.mean(0) + t_raw.mean(0))
    q = F.normalize(q_raw - mu, dim=-1)
    t = F.normalize(t_raw - mu, dim=-1)
    return (q @ t.t()).max(-1).values


# Shared with the deploy runtime (hull feedback needs the same centre).
from mv_consistent_mask.geometry import auto_center  # noqa: E402,F401


def _rng(m, lo_p=1.0, hi_p=99.5):
    lo, hi = np.percentile(m, lo_p), np.percentile(m, hi_p)
    return (lo, lo + 1e-6) if hi - lo < 1e-6 else (lo, hi)


def _dev(m):
    """|deviation from the background level| (median). The learned head only
    needs the object direction to be CONSISTENT, not positive — objects can show
    up as negative cosine islands. This makes them bright either way."""
    return np.abs(m - np.median(m))


def heat_overlay(rgb_bgr, m, lo, hi, alpha=0.55):
    """m [h,w] float in data units -> JET overlay on rgb_bgr [H,W,3], FIXED scale."""
    H, W = rgb_bgr.shape[:2]
    m = np.clip((m - lo) / (hi - lo + 1e-9), 0, 1)
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    hm = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(rgb_bgr, 1 - alpha, hm, alpha, 0)


def label(img, txt):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out


def pca_rgb(feats_2d, basis, lo, hi, h, w, S):
    """feats_2d [N,C] (torch) -> project on basis [C,3] -> percentile-normalized
    RGB [S,S,3] uint8 (BGR for cv2)."""
    p = (feats_2d @ basis).reshape(h, w, 3).cpu().numpy()
    p = np.clip((p - lo) / (hi - lo + 1e-9), 0, 1)
    return cv2.resize((p[..., ::-1] * 255).astype(np.uint8), (S, S),
                      interpolation=cv2.INTER_NEAREST)


def diag_panel(img_bgr, name, view, sim_pre, sim_post, prob):
    """One [rgb | sim_pre | sim_post | prob] row. sim panels show |deviation
    from the background median| with per-map percentile scaling (read MAGNITUDE
    from the printed numbers, LOCALITY from the heatmap); prob is fixed 0..1."""
    return np.concatenate([
        label(img_bgr, f'{name} | {view}'),
        label(heat_overlay(img_bgr, _dev(sim_pre), 0.0, np.percentile(_dev(sim_pre), 99.5)),
              f'sim pre-fusion |dev| p99={np.quantile(_dev(sim_pre), 0.99):.3f}'),
        label(heat_overlay(img_bgr, _dev(sim_post), 0.0, np.percentile(_dev(sim_post), 99.5)),
              f'sim post-fusion |dev| p99={np.quantile(_dev(sim_post), 0.99):.3f}'),
        label(heat_overlay(img_bgr, prob, 0.0, 1.0),
              f'softmax prob max={prob.max():.2f}'),
    ], 1)


def consensus_panel(img_bgr, name, view, cons, cover, prob_ref):
    """Second row for consensus checkpoints:
    [rgb | LOO consensus | coverage | refined prob]."""
    return np.concatenate([
        label(img_bgr, f'{name} | {view} | consensus'),
        label(heat_overlay(img_bgr, cons, 0.0, max(np.percentile(cons, 99.5), 1e-6)),
              f'LOO consensus max={cons.max():.2f}'),
        label(heat_overlay(img_bgr, cover, 0.0, 1.0),
              f'coverage (frac of views) max={cover.max():.2f}'),
        label(heat_overlay(img_bgr, prob_ref, 0.0, 1.0),
              f'REFINED prob max={prob_ref.max():.2f}'),
    ], 1)
