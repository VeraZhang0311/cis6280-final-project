"""Frozen closed-loop plans for open-loop chunk execution (run on the cluster, in the chunk workspace).

Each plan is derived from a joint arm's frozen final/ plan (notes/v3/joint/eval-plan-<arm>.json). It keeps the
same actor/WM pair, goals, 100 val scenes, sample seeds 0/2/3, horizon, workers and videos; only the groups and the
output change.

Each arm gets three plans so the groups can run on three GPUs:
- random: D1-RANDOM-X2/4/8/16
- wm32: D-32-X2/4/8/16
- xmin: D1-RANDOM-XMIN, D-32-XMIN (execute through the pick's nearest imagined block)

k = 1 is the arm's own D1-RANDOM / D-32 run from the joint comparison.

    python notes/v3/chunk/make_plans.py --joint notes/v3/joint/eval-plan-intent0-s0.json \
        notes/v3/joint/eval-plan-intent1-s0.json --out notes/v3/chunk
"""
import argparse
import hashlib
import json
from pathlib import Path

KS = (2, 4, 8, 16)
FAMILIES = {'random': 'D1-RANDOM', 'wm32': 'D-32'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--joint', type=Path, nargs='+', required=True, help="joint arms' frozen final/ plans")
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    for parent in args.joint:
        base = json.loads(parent.read_text())
        arm = parent.stem.removeprefix('eval-plan-')
        for family, mode in FAMILIES.items():
            plan = dict(base, schema='v3-chunk-eval-plan-v1',
                        purpose=f'Open-loop chunk execution of the {arm} final/ pair: {mode} sample and pick, then '
                                f'k blocks of the picked 16-block chunk before the next sample',
                        groups=[f'{mode}-X{k}' for k in KS], output=f'outputs/planning/v3/chunk-{arm}-{family}',
                        parent=dict(path=str(parent), sha256=sha256(parent)),
                        k1=dict(output=base['output'], group=mode),
                        primary=f'{mode}-X<k> - {mode} (k = 1) in mean final boxes, paired by scene and seed '
                                f'(scene bootstrap), for k = 2, 4, 8, 16')
            write(args.out/f'eval-plan-{arm}-{family}.json', plan)
        # Added 2026-12-04, before any chunk result: execute through the pick's nearest imagined block.
        plan = dict(base, schema='v3-chunk-eval-plan-v1',
                    purpose=f'Open-loop chunk execution of the {arm} final/ pair: D1-RANDOM or D-32 sample and pick, '
                            f'then blocks 1..k of the pick, k = its nearest imagined block under the D-32 rule '
                            f'(D1-RANDOM-XMIN: the WM scores its single sample only for k)',
                    groups=['D1-RANDOM-XMIN', 'D-32-XMIN'], output=f'outputs/planning/v3/chunk-{arm}-xmin',
                    parent=dict(path=str(parent), sha256=sha256(parent)),
                    k1=dict(output=base['output'], group=['D1-RANDOM', 'D-32']),
                    primary='<base>-XMIN - <base> (k = 1) in mean final boxes, paired by scene and seed (scene '
                            'bootstrap), for D1-RANDOM and D-32')
        write(args.out/f'eval-plan-{arm}-xmin.json', plan)


def write(path, plan):
    text = json.dumps(plan, indent=1)+'\n'
    if path.exists() and path.read_text() != text:
        raise SystemExit(f'{path} exists with different content (frozen plans are never rewritten)')
    path.write_text(text)
    print(path, plan['output'], plan['models']['goal_actor']['sha256'][:12], ' '.join(plan['groups']))


if __name__ == '__main__':
    main()
