"""Closed-loop report for the v3 distilled actor: D1-ZERO vs D1-RANDOM, with earlier runs on the same scenes for context.

    python notes/v3/distill/report_distill.py outputs/planning/v3/distill \
        --a4 <drop-risk2 run>/A4-32 --a1 <v2 eval-r2 run>/A1 > outputs/planning/v3/distill/REPORT.md

Same scene bootstrap as evaluate_goal_actor.paired_comparisons: per-scene mean of the per-episode differences,
2,000 draws, numpy default_rng(0). Cross-run rows pair the same scene and sample seed across separate jobs.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(folder):
    out = {}
    for path in sorted((Path(folder)/'episodes').glob('*/episode.json')):
        e = json.loads(path.read_text())
        out[(e['scene_seed'], e['sample_seed'])] = (e, path.parent)
    return out


def steps(folder):
    return [json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines() if line.strip()]


def boot(a, b, keys, metric, draws=2000):
    scenes = sorted({k[0] for k in keys})
    per_scene = np.array([np.mean([float(a[k][0][metric])-float(b[k][0][metric]) for k in keys if k[0] == s])
                          for s in scenes])
    samples = np.random.default_rng(0).integers(len(scenes), size=(draws, len(scenes)))
    low, high = np.quantile(per_scene[samples].mean(-1), [.025, .975])
    return per_scene.mean(), low, high


def group_row(name, runs, keys):
    e = [runs[k][0] for k in keys]
    peak, final = np.array([x['peak_boxes'] for x in e]), np.array([x['final_boxes'] for x in e])
    reach = peak == 4
    reached = ' / '.join(f'{np.mean(peak >= k):.2f}' for k in (1, 2, 3, 4))
    ms = 1000*np.mean([t for x in e for t in x['decision_times_s']])
    return (f'| {name} | {len(e)} | {peak.mean():.3f} | {final.mean():.3f} | {sum(x["success"] for x in e)}/{len(e)} | '
            f'{(peak-final).mean():.3f} | {int((final[reach] == 4).sum())}/{int(reach.sum())} | {reached} | {ms:.0f} |')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--a4', type=Path, required=True, help='A4-32 group folder of the drop-risk2 run')
    p.add_argument('--a1', type=Path, required=True, help='A1 group folder of the v2 eval-r2 run (100k actor)')
    args = p.parse_args()
    runs = {'D1-RANDOM': load(args.run/'D1-RANDOM'), 'D1-ZERO': load(args.run/'D1-ZERO'),
            'A4-32 (drop-risk2 run)': load(args.a4), 'A1, 100k v2 actor (eval-r2 run)': load(args.a1)}
    all_keys = sorted(runs['D1-RANDOM'])
    if any(set(runs[g]) != set(all_keys) for g in ('D1-ZERO', 'A4-32 (drop-risk2 run)')):
        raise ValueError('D1 groups and A4-32 must cover the same scenes and seeds')
    keys023 = [k for k in all_keys if k[1] in (0, 2, 3)]
    if set(runs['A1, 100k v2 actor (eval-r2 run)']) != set(keys023):
        raise ValueError('A1 reference must cover the seed 0/2/3 subset')
    header = ('| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | '
              'Peak >= 1/2/3/4 | Decision ms |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    print(f'Source: `{args.run}`; A4-32 context: `{args.a4}`; A1 context: `{args.a1}`.\n')
    print('## Groups, all six sample seeds\n')
    print(header)
    for g in ('D1-RANDOM', 'D1-ZERO', 'A4-32 (drop-risk2 run)'):
        print(group_row(g, runs[g], all_keys))
    print('\n## Groups, sample seeds 0/2/3 (where the A1 reference exists)\n')
    print(header)
    for g in runs:
        print(group_row(g, runs[g], keys023))
    print('\n## Paired differences (scene bootstrap, 95% interval, unadjusted)\n')
    print('| Comparison | Episodes | Peak | Final | Success (pp) | Final: better / tie / worse |\n'
          '| --- | ---: | ---: | ---: | ---: | ---: |')
    rows = [('D1-ZERO', 'D1-RANDOM', all_keys, 'same run'),
            ('D1-RANDOM', 'A4-32 (drop-risk2 run)', all_keys, 'cross-run'),
            ('D1-ZERO', 'A4-32 (drop-risk2 run)', all_keys, 'cross-run'),
            ('D1-RANDOM', 'A1, 100k v2 actor (eval-r2 run)', keys023, 'cross-run, seeds 0/2/3'),
            ('D1-ZERO', 'A1, 100k v2 actor (eval-r2 run)', keys023, 'cross-run, seeds 0/2/3'),
            ('A4-32 (drop-risk2 run)', 'A1, 100k v2 actor (eval-r2 run)', keys023, 'cross-run, seeds 0/2/3')]
    for left, right, keys, note in rows:
        a, b = runs[left], runs[right]
        cells = []
        for metric, scale in (('peak_boxes', 1), ('final_boxes', 1), ('success', 100)):
            m, lo, hi = boot(a, b, keys, metric)
            cells.append(f'{scale*m:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]' if scale == 1
                         else f'{scale*m:+.1f} [{scale*lo:+.1f}, {scale*hi:+.1f}]')
        d = np.array([a[k][0]['final_boxes']-b[k][0]['final_boxes'] for k in keys])
        print(f'| {left} - {right} ({note}) | {len(keys)} | {" | ".join(cells)} | '
              f'{int((d > 0).sum())} / {int((d == 0).sum())} / {int((d < 0).sum())} |')
    print('\n## D1-ZERO is deterministic given the observation\n')
    print('Every sample seed of a scene starts from the same official init state, and D1-ZERO draws no random '
          'numbers, so seeds of one scene can differ only through execution or rendering nondeterminism.\n')
    print('| Scene | Distinct (peak, final, steps) over 6 seeds | First decision where any seed\'s observation differs from seed 0 | Finals |\n'
          '| ---: | ---: | ---: | --- |')
    for scene in sorted({k[0] for k in all_keys}):
        eps = {s: runs['D1-ZERO'][(scene, s)] for s in sorted({k[1] for k in all_keys})}
        outcomes = {(e['peak_boxes'], e['final_boxes'], e['steps']) for e, _ in eps.values()}
        ref = [s['goal_distance'] for s in steps(eps[0][1])]
        first = None
        for seed, (_, folder) in eps.items():
            other = [s['goal_distance'] for s in steps(folder)]
            j = next((i for i, (x, y) in enumerate(zip(ref, other)) if x != y),
                     None if len(ref) == len(other) else min(len(ref), len(other)))
            if j is not None:
                first = j if first is None else min(first, j)
        finals = ' '.join(str(e['final_boxes']) for e, _ in eps.values())
        print(f'| {scene} | {len(outcomes)} | {first if first is not None else "never"} | {finals} |')


if __name__ == '__main__':
    main()
