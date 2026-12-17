# coding=utf-8
"""Score ours and CNOS on the same scenes, the same frames, the same GT.

Both pipelines read the scene dirs from gen_data/dexycb_to_scene.py, so the only
difference left between the columns is the method. Ours writes
<out>/masks/<view>/<frame>.png as a label map (pixel = objects.yaml id), which is
exactly the GT layout, so that side needs no interpretation. CNOS writes ranked
candidates, which is the asymmetry the numbers have to respect:

  ours   -- one mask per object
  CNOS   -- masks/<cam>/<frame>.png, a label map keyed by object_id

The two formats turned out to be the same, so both go through one scorer and
neither side gets a reading of its own.

CNOS is run with --assign per_object --num_per_object 1 so that it commits to
one mask per object, the same thing ours emits and the same thing the GT holds.
Its default rule, argmax, paints every proposal above the confidence threshold
into the label map -- dozens per object -- which is a union rather than a
prediction, and scoring that against this GT would have understated CNOS badly.

Both sides emit one mask per object, so precision equals recall and the sweep is
reported as recall at IoU -- an AP column would imply a ranking ours does not
produce.

  python score_scenes.py --scene_root ../output/dexycb_scenes \
      --pred ours_dec=../output/dexycb_eval/dec_on \
      --pred ours_nodec=../output/dexycb_eval/dec_off \
      --cnos ../output/dexycb_eval/cnos
"""
import os
import re
import glob
import json
import argparse
import collections

import numpy as np
import cv2
import yaml

from scene_io import load_objects

THRESHOLDS = np.arange(0.50, 0.96, 0.05)


def iou(a, b):
    u = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / u) if u else 0.0


def load_label(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    return m[..., 0] if m.ndim == 3 else m


def gt_index(scene):
    """{(view, frame): path} for every GT label map in the scene."""
    out = {}
    for p in glob.glob(os.path.join(scene, 'gt', '*', '*.png')):
        out[(os.path.basename(os.path.dirname(p)), os.path.basename(p)[:-4])] = p
    return out


# ---------------------------------------------------------------- ours

def score_label_maps(scene, pred_dir, gts, ids):
    """Ours: a label map per view/frame, same ids as GT."""
    per_obj = collections.defaultdict(list)
    missing = 0
    for (v, f), gp in gts.items():
        pp = os.path.join(pred_dir, 'masks', v, f'{f}.png')
        gt = load_label(gp)
        pr = load_label(pp)
        for oid in ids:
            g = gt == oid
            if g.sum() < 50:                     # not visible enough to score
                continue
            if pr is None:
                missing += 1
                per_obj[oid].append(0.0)         # a frame it never produced
                continue
            per_obj[oid].append(iou(g, pr == oid))
    return per_obj, missing


def score_indep_masks(scene, pred_dir, gts, ids, cnt):
    """Ours without the softmax over objects (infer_multiobj --indep_masks): one
    binary mask per object, masks_indep/<view>/<frame>_<id>.png, which may overlap.

    Also counts, into cnt, what separates a competition loss from a confused
    object logit:
      pred_px / spill_px  -- the object's own mask, and the part of it lying on
                             another object's GT (its logit fires on the look-alike)
      lost_px / lost_on   -- GT pixels of the object that the softmax label map in
                             the same dir gave to another object, and how many of
                             those the object's own logit still claimed (> bg):
                             lost in the competition rather than never seen
    """
    per_obj = collections.defaultdict(list)
    missing = 0
    for (v, f), gp in gts.items():
        gt = load_label(gp)
        lab = load_label(os.path.join(pred_dir, 'masks', v, f'{f}.png'))
        for oid in ids:
            g = gt == oid
            if g.sum() < 50:
                continue
            pr = load_label(os.path.join(pred_dir, 'masks_indep', v, f'{f}_{oid}.png'))
            if pr is None:
                missing += 1
                per_obj[oid].append(0.0)
                continue
            pr = pr > 0
            per_obj[oid].append(iou(g, pr))
            cnt['pred_px'] += int(pr.sum())
            cnt['spill_px'] += int((pr & (gt > 0) & ~g).sum())
            if lab is not None:
                lost = g & (lab > 0) & (lab != oid)
                cnt['lost_px'] += int(lost.sum())
                cnt['lost_on'] += int((lost & pr).sum())
    return per_obj, missing


# ---------------------------------------------------------------- CNOS

def cnos_run_dir(d):
    """CNOS writes into <scene>/run_<stamp>/; take the newest that has masks."""
    if os.path.isdir(os.path.join(d, 'masks')):
        return d
    runs = sorted(g for g in glob.glob(os.path.join(d, '*', 'masks')))
    return os.path.dirname(runs[-1]) if runs else None


def cnos_time_ms(run):
    """ms per view-frame from detections.json's per-detection `time`.

    Every candidate of a (cam, frame) carries that frame's elapsed time, so the
    records are collapsed per view-frame and the largest kept -- summing them
    would multiply one frame's cost by its candidate count.
    """
    f = os.path.join(run, 'detections.json')
    if not os.path.exists(f):
        return None
    per = {}
    for d in json.load(open(f)):
        t = d.get('time')
        if t is None:
            continue
        k = (d.get('cam'), d.get('frame'))
        per[k] = max(per.get(k, 0.0), float(t))
    return 1000.0 * sum(per.values()) / len(per) if per else None


# ---------------------------------------------------------------- report

def timing_ms(root):
    """(inference ms/view, wall ms/view) from what the run recorded.

    Wall includes one model load and one template encode per scene; CNOS's
    per-detection `time` includes neither, so the inference figure is the one
    the two methods can be compared on.
    """
    sec = frames = 0.0
    inf, nv = 0.0, 0
    for f in glob.glob(os.path.join(root, 'timing_*.json')):
        for r in json.load(open(f)).values():
            sec += float(r['sec']); frames += float(r['view_frames'])
            if r.get('model_sec_per_view'):
                inf += float(r['model_sec_per_view']) * float(r['view_frames'])
                nv += float(r['view_frames'])
    return (1000.0 * inf / nv if nv else None,
            1000.0 * sec / frames if frames else None)


def summarise(per_obj):
    v = np.array([x for xs in per_obj.values() for x in xs])
    if not len(v):
        return None
    return {'n': len(v), 'miou': float(v.mean()),
            'recall': {float(t): float((v >= t).mean()) for t in THRESHOLDS}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene_root', required=True)
    p.add_argument('--pred', action='append', default=[],
                   help='name=dir for a label-map method (ours); repeatable')
    p.add_argument('--pred_indep', action='append', default=[],
                   help='name=dir for ours scored per object without the softmax over '
                        'objects (masks_indep/ from infer_multiobj --indep_masks); repeatable')
    p.add_argument('--cnos', default=None, help='root holding <scene>/detections.json')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--out', default=None, help='write the numbers as json')
    p.add_argument('--views', default=None, help='comma-separated camera ids to score (default: all)')
    args = p.parse_args()

    scenes = sorted(d for d in glob.glob(os.path.join(args.scene_root, '*'))
                    if os.path.exists(os.path.join(d, 'objects.yaml')))
    if args.limit:
        scenes = scenes[:args.limit]
    if not scenes:
        raise SystemExit(f'no scenes under {args.scene_root}')

    methods = collections.defaultdict(lambda: collections.defaultdict(list))
    notes, cnos_runs, skipped = [], [], collections.Counter()
    indep_cnt = collections.defaultdict(collections.Counter)

    for si, scene in enumerate(scenes):
        name = os.path.basename(scene)
        ids = sorted(load_objects(scene))
        gts = gt_index(scene)
        if args.views:
            gts = {k: p for k, p in gts.items() if k[0] in args.views.split(',')}
        if not gts:
            skipped['no gt'] += 1
            continue

        for spec in args.pred:
            tag, root = spec.split('=', 1)
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                skipped[f'{tag}: scene not run'] += 1
                continue
            per_obj, missing = score_label_maps(scene, d, gts, ids)
            if missing:
                skipped[f'{tag}: frames missing'] += missing
            for k, v in per_obj.items():
                methods[tag][k].extend(v)

        for spec in args.pred_indep:
            tag, root = spec.split('=', 1)
            d = os.path.join(root, name)
            if not os.path.isdir(os.path.join(d, 'masks_indep')):
                skipped[f'{tag}: scene not run'] += 1
                continue
            per_obj, missing = score_indep_masks(scene, d, gts, ids, indep_cnt[tag])
            if missing:
                skipped[f'{tag}: frames missing'] += missing
            for k, v in per_obj.items():
                methods[tag][k].extend(v)

        if args.cnos:
            d = os.path.join(args.cnos, name)
            run = cnos_run_dir(d) if os.path.isdir(d) else None
            if run is None:
                skipped['cnos: scene not run'] += 1
            else:
                # CNOS writes masks/<cam>/<frame>.png as a label map keyed by
                # object_id, the same format ours writes, so the two go through
                # one scorer and no per-method interpretation can creep in.
                per_obj, missing = score_label_maps(scene, run, gts, ids)
                if missing:
                    skipped['cnos: frames missing'] += missing
                for k, v in per_obj.items():
                    methods['cnos'][k].extend(v)
                cnos_runs.append(run)

        if (si + 1) % 20 == 0:
            print(f'  {si + 1}/{len(scenes)} scenes')

    timing = {}
    for spec in args.pred + args.pred_indep:
        tag, root = spec.split('=', 1)
        timing[tag] = timing_ms(root)
    if args.cnos:
        ts = [t for t in (cnos_time_ms(r) for r in cnos_runs) if t]
        # CNOS records elapsed time per detection, which is inference only.
        timing['cnos'] = (sum(ts) / len(ts) if ts else None, None)

    print(f'\n{len(scenes)} scenes\n')
    hdr = f'{"method":<14} {"n":>7} {"mIoU":>7} ' + ' '.join(
        f'{t:>6.2f}' for t in THRESHOLDS) + f' {"infer ms":>9} {"wall ms":>8}'
    print(hdr)
    print('-' * len(hdr))
    results = {}
    for tag in [s.split('=', 1)[0] for s in args.pred + args.pred_indep] + \
            (['cnos'] if args.cnos else []):
        s = summarise(methods.get(tag, {}))
        results[tag] = s
        if s is None:
            print(f'{tag:<14} {"— nothing scored":>7}')
            continue
        inf_ms, wall_ms = timing.get(tag) or (None, None)
        s['infer_ms_per_view'], s['wall_ms_per_view'] = inf_ms, wall_ms
        print(f'{tag:<14} {s["n"]:>7} {s["miou"]:>7.3f} ' + ' '.join(
            f'{s["recall"][float(t)]:>6.3f}' for t in THRESHOLDS)
            + (f' {inf_ms:>9.1f}' if inf_ms else f' {"—":>9}')
            + (f' {wall_ms:>8.1f}' if wall_ms else f' {"—":>8}'))

    for tag, c in indep_cnt.items():
        sp = c['spill_px'] / c['pred_px'] if c['pred_px'] else float('nan')
        lo = c['lost_on'] / c['lost_px'] if c['lost_px'] else float('nan')
        print(f'{tag}: {sp:.1%} of the per-object masks lies on another object\'s GT; '
              f'of the GT pixels the softmax gave to another object, the object\'s own '
              f'logit still beat bg on {lo:.1%} ({c["lost_on"]}/{c["lost_px"]} px)')
        if results.get(tag) is not None:
            results[tag].update(spill=sp, lost_but_own_on=lo, **dict(c))

    print('\nrecall at IoU. Each method emits one mask per object, so precision '
          'equals recall here and a separate AP would say the same thing.')
    print('CNOS is run with --assign per_object --num_per_object 1, so it commits '
          'to one mask per object like ours does. Its own default rule (argmax) '
          'paints every proposal above threshold into the label map, which is a '
          'union rather than a prediction and would score far worse against a '
          'one-mask-per-object GT.')
    print('infer ms = model time per view. wall ms = the whole run divided by '
          'view-frames, so it also carries one model load and one template '
          'encode per scene; CNOS reports elapsed time per detection and has no '
          'wall figure here, so compare on infer.')
    for n in notes:
        print(f'note: {n}')
    for k, v in skipped.items():
        print(f'skipped: {k} ({v})')

    if args.out:
        json.dump(results, open(args.out, 'w'), indent=2)
        print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
