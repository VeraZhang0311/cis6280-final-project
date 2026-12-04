"""Frozen closed-loop plans for the joint-finetune comparison (run on the cluster, in the v3 workspace).

One plan per model, all on the same 100 val scenes (the val goals file) x sample seeds 0/2/3 and the same groups:
D1-RANDOM (the actor alone), D-32 (WM minimum over blocks 1..16) and D-32-END (WM final latent).

    python notes/v3/joint/make_plans.py --ref-actor checkpoints/v3fh-s0/best.pt \
        --runs checkpoints/joint-intent0-s0 checkpoints/joint-intent1-s0 --folder final --out notes/v3/joint

The reference pairs v3-FH best.pt with the frozen smwm-c3; each joint run pairs <run>/<folder>/actor.pt with
<run>/<folder>/wm.pt (the actor's recorded encoder). final/ plans are named after the run (eval-plan-intent0-s0);
other folders get a suffix (eval-plan-intent0-s0-best). An existing plan is never rewritten with other content.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

WM = Path('/mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt')
GOALS = Path('/mnt/projects/ll/tianzizh/cis6280-final-project/dataset/goals/scripted-val100-every80/goals.npz')
GROUPS = ['D1-RANDOM', 'D-32', 'D-32-END']
SAMPLES = [0, 2, 3]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def plan(name, actor, wm, note):
    with np.load(GOALS) as g:
        scenes = sorted(int(s) for s in g['seeds'])
    return dict(
        schema='v3-joint-eval-plan-v1',
        purpose='Closed loop of a jointly finetuned encoder/WM/actor pair (or the frozen reference) with the actor '
                'alone and two WM selections',
        split='val', scene_seeds=scenes, scene_source='all 100 scenes of the val goals file',
        sample_seeds=SAMPLES, groups=GROUPS, horizon=1795, workers=16, videos=2,
        output=f'outputs/planning/v3/joint-{name}',
        models=dict(world_model=dict(path=str(wm.resolve()), sha256=sha256(wm)),
                    goal_actor=dict(path=str(actor.resolve()), sha256=sha256(actor), note=note),
                    goals=dict(path=str(GOALS), sha256=sha256(GOALS))),
        primary='intent1 - intent0 and each arm - reference in mean final boxes, paired by scene and seed, '
                'for each group (scene bootstrap)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ref-actor', type=Path, required=True)
    p.add_argument('--runs', type=Path, nargs='*', default=[], help='joint runs (none: only the reference plan)')
    p.add_argument('--folder', default='final', help='final/ is the compared checkpoint; best/ only as a supplement')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    plans = {'ref': plan('ref', args.ref_actor, WM, 'frozen reference: v3-FH best.pt with smwm-c3')}
    for run in args.runs:
        folder = run/args.folder
        info = json.loads((run/'run.json').read_text())
        step = info['args']['steps'] if args.folder == 'final' else info['selected']['step']
        if args.folder not in ('final', 'best'):
            step = int(args.folder.removeprefix('step-'))
        name = run.name.removeprefix('joint-')+('' if args.folder == 'final' else f'-{args.folder}')
        plans[name] = plan(name, folder/'actor.pt', folder/'wm.pt',
                           f'{run.name}/{args.folder}: step {step}, intent weight {info["args"]["intent_weight"]}')
    for name, value in plans.items():
        path = args.out/f'eval-plan-{name}.json'
        text = json.dumps(value, indent=1)+'\n'
        if path.exists() and path.read_text() != text:
            raise SystemExit(f'{path} exists with different content (frozen plans are never rewritten)')
        path.write_text(text)
        print(path, value['models']['goal_actor']['sha256'][:12], value['models']['world_model']['sha256'][:12])


if __name__ == '__main__':
    main()
