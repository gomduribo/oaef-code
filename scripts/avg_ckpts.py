# coding=utf-8
"""Average the trained weights of several epi checkpoints of one run (SWA-style).

The epoch-to-epoch spread on DexYCB (OA-EF ep2 0.727, ep3 0.704, ep4 0.726,
ep8 0.709) is larger than the gaps the tables are about, and picking the epoch
that scored best on test is not a rule. Averaging the weights of a fixed range
of epochs takes the choice away. Everything trainable in a checkpoint is
averaged -- fusion, vis_head, tpool, bg_bias; the layers are LayerNorm only, so
no statistics need recomputing. args come from the first checkpoint (all must
agree on the architecture-defining ones), the optimizer state is dropped.

  python avg_ckpts.py --out ckpts/b_oaef256/epi_avg_ep002-013.pth \
      ckpts/b_oaef256/epi_ep0{02..13}.pth
"""
import argparse

import torch

PARTS = ('fusion', 'vis_head', 'tpool', 'bg_bias', 'shape_dec', 'point_uv')
ARCH = ('n_samples', 'epi_sup', 'epi_gate', 'epi_template', 'epi_template_heads',
        'epi_template_max', 'epi_hull', 'hull_mode', 'depth_shared', 'depth_min_views', 'depth_spacing', 'ray_hybrid', 'multiobj', 'image_size', 'n_templates')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpts', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cks = [torch.load(p, map_location='cpu', weights_only=False) for p in args.ckpts]
    a0 = cks[0].get('args') or {}
    for p, ck in zip(args.ckpts[1:], cks[1:]):
        a = ck.get('args') or {}
        bad = [k for k in ARCH if a.get(k) != a0.get(k)]
        if bad:
            raise SystemExit(f'{p} differs from {args.ckpts[0]} in {bad}')

    out = {'args': a0, 'epoch': cks[-1].get('epoch'),
           'averaged_from': [ck.get('epoch') for ck in cks]}
    for part in PARTS:
        if part not in cks[0]:
            continue
        if torch.is_tensor(cks[0][part]):
            out[part] = torch.stack([ck[part].float() for ck in cks]).mean(0).to(cks[0][part].dtype)
            continue
        sd = {}
        for k, v in cks[0][part].items():
            if torch.is_tensor(v) and v.is_floating_point():
                sd[k] = torch.stack([ck[part][k].float() for ck in cks]).mean(0).to(v.dtype)
            else:
                sd[k] = v
        out[part] = sd
    torch.save(out, args.out)
    print(f'averaged {len(cks)} checkpoints (epochs {out["averaged_from"]}) '
          f'over {[p for p in PARTS if p in out]} -> {args.out}')


if __name__ == '__main__':
    main()
