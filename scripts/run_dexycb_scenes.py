# coding=utf-8
"""Run infer_multiobj.py over the converted DexYCB scenes.

--cad_src_dirs is positional: one dir per object, in the scene's objects.yaml
label order. Every scene has a different object set in a different order, so a
fixed list on the command line is wrong for all but one scene -- and wrong
quietly, because passing the wrong object's templates still produces masks. The
order is derived from each scene's own objects.yaml here instead.

Templates and prior live together in <cad_src_root>/<obj>/shape_prior/, so both
flags get the same dirs and the conditioning and the decoder are guaranteed to
be describing the same renders.

Prerequisites are checked for every scene before anything runs, because the
alternative is finding out an object was never rendered an hour into a GPU job.

  python run_dexycb_scenes.py --scene_root ../output/dexycb_scenes \
      --cad_src_root ../output/cad_src_dexycb \
      --base_ckpt ../_ckpt_dl/best_test_miou.pth \
      --fusion_ckpt ckpts/shape_a_corrupt/epi_ep009.pth \
      --out_root ../output/dexycb_eval/dec_on --shard 0 --n_shards 4
"""
import os
import re
import sys
import glob
import json
import time
import argparse
import subprocess
import collections

import yaml

from scene_io import load_objects

HERE = os.path.dirname(os.path.abspath(__file__))


def obj_dirs(scene, cad_src_root):
    """Template/prior dirs in objects.yaml label order (1..M)."""
    objs = load_objects(scene)
    return [os.path.join(cad_src_root, objs[k]['name'], 'shape_prior')
            for k in sorted(objs)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene_root', required=True)
    p.add_argument('--cad_src_root', required=True,
                   help='<root>/<obj>/shape_prior holds the templates and prior.npz')
    p.add_argument('--base_ckpt', required=True,
                   help="the SegSwap encoder (carries 'encoder'), e.g. "
                        "../_ckpt_dl/best_test_miou.pth")
    p.add_argument('--fusion_ckpt', required=True,
                   help='the trained epi checkpoint; the ShapeDecoder lives here')
    p.add_argument('--out_root', required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shards', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--n_templates', type=int, default=16)
    p.add_argument('--image_size', type=int, default=512,
                   help='512 is what the epi checkpoints were trained at and what '
                        'every working command in how_to_infer.md uses')
    p.add_argument('--no_vis', action='store_true',
                   help='skip masks_vis/; viz_compare.py redraws it from masks/')
    p.add_argument('--no_prior', action='store_true',
                   help='decoder-off arm: same checkpoint, prior withheld')
    p.add_argument('--dry_run', action='store_true',
                   help='check prerequisites and print one command, run nothing')
    p.add_argument('--extra', nargs=argparse.REMAINDER, default=[],
                   help='everything after this is passed through to infer_multiobj.py')
    args = p.parse_args()

    # Subprocesses inherit this cwd, but the paths are made absolute anyway so
    # the runner works from CCMP/ as well as from epi/.
    for a in ('base_ckpt', 'fusion_ckpt'):
        v = os.path.abspath(getattr(args, a))
        if not os.path.exists(v):
            raise SystemExit(f'--{a} not found: {v}')
        setattr(args, a, v)

    scenes = sorted(d for d in glob.glob(os.path.join(args.scene_root, '*'))
                    if os.path.exists(os.path.join(d, 'objects.yaml')))
    if args.limit:
        scenes = scenes[:args.limit]
    if not scenes:
        raise SystemExit(f'no scenes under {args.scene_root}')

    # Check every object of every scene up front, not lazily per scene.
    missing = collections.Counter()
    for s in scenes:
        for d in obj_dirs(s, args.cad_src_root):
            if not os.path.isdir(d):
                missing[d] += 1
    if missing:
        print(f'{len(missing)} object dirs missing under {args.cad_src_root}:')
        for d, n in sorted(missing.items()):
            print(f'  {os.path.relpath(d, args.cad_src_root)}  (needed by {n} scenes)')
        raise SystemExit('render these first -- conditioning and prior both read them')

    mine = scenes[args.shard::args.n_shards]
    print(f'{len(mine)}/{len(scenes)} scenes (shard {args.shard}/{args.n_shards})'
          + (', prior OFF' if args.no_prior else ''))

    os.makedirs(args.out_root, exist_ok=True)
    timing_p = os.path.join(args.out_root, f'timing_{args.shard}.json')
    done = failed = 0
    for i, scene in enumerate(mine):
        name = os.path.basename(scene)
        out = os.path.join(args.out_root, name)
        if glob.glob(os.path.join(out, 'masks', '*', '*.png')) and not args.dry_run:
            done += 1
            continue
        dirs = obj_dirs(scene, args.cad_src_root)
        cmd = [sys.executable, os.path.join(HERE, 'infer_multiobj.py'),
               '--scene', scene,
               '--ckpt_path', args.base_ckpt, '--fusion_ckpt', args.fusion_ckpt,
               '--cad_src_dirs', *dirs,
               '--n_templates', str(args.n_templates),
               '--image_size', str(args.image_size),
               '--out_dir', out]
        if args.no_vis:
            cmd += ['--no_vis']
        if args.no_prior:
            # Omitting --prior_dirs would not turn the decoder off, it would
            # fall back to a default path and fail; the flag has to be explicit.
            cmd += ['--no_prior']
        else:
            cmd += ['--prior_dirs', *dirs]   # same dirs: one set of renders
        cmd += [a for a in args.extra if a != '--']

        if args.dry_run:
            print('\n' + ' '.join(cmd))
            print(f'\n{len(mine)} scenes would run; all object dirs present.')
            return
        print(f'[{i + 1}/{len(mine)}] {name} (M={len(dirs)})')
        t0 = time.monotonic()
        # stdout is captured so the run's own per-frame model timing can be kept,
        # then echoed, so the job log still shows what it always showed.
        r = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.monotonic() - t0
        rc = r.returncode
        print(r.stdout, end='')
        if r.stderr:
            print(r.stderr, end='', file=sys.stderr)
        if rc:
            failed += 1
            print(f'  FAILED: {name}')
            continue
        # Timing only exists while the job runs, so it is recorded here rather
        # than inferred later. Per view-frame, since scenes differ in length.
        n = len(glob.glob(os.path.join(out, 'masks', '*', '*.png')))
        if n:
            rec = {}
            if os.path.exists(timing_p):
                rec = json.load(open(timing_p))
            e = {'sec': dt, 'view_frames': n, 'objects': len(dirs)}
            # Wall time carries one model load and one template encode per scene,
            # which CNOS's per-detection `time` does not. Keeping the run's own
            # per-frame model time means the two can be compared on the same
            # quantity instead of on whatever each side happened to record.
            m = re.search(r'avg model ([\d.]+)s/frame', r.stdout)
            v = re.search(r'V=(\d+) views', r.stdout)
            if m and v and int(v.group(1)):
                e['model_sec_per_view'] = float(m.group(1)) / int(v.group(1))
            rec[name] = e
            json.dump(rec, open(timing_p, 'w'), indent=1)

    print(f'\n{len(mine) - done - failed} run, {done} already had masks, {failed} failed')
    if failed:
        print('failed scenes score as 0 in score_scenes.py; rerun them before reporting.')
        # A shard that produced nothing has to report that. Returning 0 here let
        # the array show COMPLETED with every scene failed, which reads as a
        # finished arm until someone opens the .err.
        sys.exit(1)


if __name__ == '__main__':
    main()
