"""Closed-loop comparison of the v3-FH actor with the step-1 v3 actor on the same scenes and sample seeds.

Each folder is an evaluate_goal_actor output (<folder>/<group>/episodes/*/episode.json). Episodes are paired by
(scene, sample seed); differences use a scene bootstrap (2000 draws, 95% interval).

    python notes/v3/frame-history/compare.py --new outputs/planning/v3/fh-dev --old outputs/planning/v3/d32-dev \
        --old-end outputs/planning/v3/v3-end-dev [--out comparison.json]

--old-end is the v3 actor's D-32-END run, so the score effect (D-32-END - D-32) can be read for both actors and
the actor effect for each of the three selections.
"""
import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 2000
METRICS = ('final_boxes', 'peak_boxes', 'success', 'peak_to_final_loss')


def episodes(folder, group):
    rows = {}
    for path in sorted(Path(folder, group, 'episodes').glob('*/episode.json')):
        e = json.loads(path.read_text(encoding='utf-8'))
        times = e['decision_times_s']
        rows[(e['scene_seed'], e['sample_seed'])] = dict(
            final_boxes=float(e['final_boxes']), peak_boxes=float(e['peak_boxes']), success=float(e['success']),
            peak_to_final_loss=float(e['peak_boxes']-e['final_boxes']),
            decision_s=float(np.mean(times)) if times else None)
    return rows


def describe(rows):
    v = list(rows.values())
    peak = np.array([r['peak_boxes'] for r in v])
    final = np.array([r['final_boxes'] for r in v])
    out = {k: float(np.mean([r[k] for r in v])) for k in METRICS}
    out.update(episodes=len(v), reach3=int((peak >= 3).sum()), keep3=int(((peak >= 3) & (final >= 3)).sum()),
               reach4=int((peak >= 4).sum()), keep4=int(((peak >= 4) & (final >= 4)).sum()),
               decision_s=float(np.mean([r['decision_s'] for r in v if r['decision_s'] is not None])))
    return out


def paired(left, right, seed=0):
    keys = sorted(set(left) & set(right))
    if len(keys) != len(left) or len(keys) != len(right):
        raise ValueError('The two groups do not cover the same (scene, sample seed) pairs')
    scenes = np.array([k[0] for k in keys])
    unique = np.unique(scenes)
    index = np.random.default_rng(seed).integers(len(unique), size=(DRAWS, len(unique)))
    out = dict(pairs=len(keys), scenes=len(unique))
    for metric in METRICS:
        d = np.array([left[k][metric]-right[k][metric] for k in keys])
        sums = np.array([d[scenes == s].sum() for s in unique])
        counts = np.array([(scenes == s).sum() for s in unique], float)
        boot = sums[index].sum(1)/counts[index].sum(1)
        out[metric] = dict(difference=float(d.mean()), ci95=[float(x) for x in np.quantile(boot, [.025, .975])])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--new', type=Path, required=True, help='v3-FH output (D1-RANDOM, D-32, D-32-END)')
    p.add_argument('--old', type=Path, required=True, help='step-1 v3 output with D1-RANDOM and D-32')
    p.add_argument('--old-end', type=Path, help='step-1 v3 output with D-32-END')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    new = {g: episodes(args.new, g) for g in ('D1-RANDOM', 'D-32', 'D-32-END')}
    old = {g: episodes(args.old, g) for g in ('D1-RANDOM', 'D-32')}
    if args.old_end:
        old['D-32-END'] = episodes(args.old_end, 'D-32-END')
    report = dict(groups={f'v3fh {g}': describe(r) for g, r in new.items()})
    report['groups'].update({f'v3 {g}': describe(r) for g, r in old.items()})
    report['paired'] = {
        'v3fh D1-RANDOM - v3 D1-RANDOM': paired(new['D1-RANDOM'], old['D1-RANDOM']),
        'v3fh D-32 - v3 D-32': paired(new['D-32'], old['D-32']),
        'v3fh D-32-END - v3 D-32': paired(new['D-32-END'], old['D-32']),
        'v3fh D-32 - v3fh D1-RANDOM': paired(new['D-32'], new['D1-RANDOM']),
        'v3fh D-32-END - v3fh D1-RANDOM': paired(new['D-32-END'], new['D1-RANDOM']),
        'v3fh D-32-END - v3fh D-32': paired(new['D-32-END'], new['D-32']),
    }
    if 'D-32-END' in old:
        report['paired'].update({
            'v3fh D-32-END - v3 D-32-END': paired(new['D-32-END'], old['D-32-END']),
            'v3 D-32-END - v3 D-32': paired(old['D-32-END'], old['D-32']),
            'v3 D-32-END - v3 D1-RANDOM': paired(old['D-32-END'], old['D1-RANDOM']),
        })
    for name, g in report['groups'].items():
        print(f"{name:16s} n={g['episodes']} final {g['final_boxes']:.3f} peak {g['peak_boxes']:.3f} "
              f"success {g['success']:.3f} loss {g['peak_to_final_loss']:.3f} | reach3 {g['reach3']} keep3 "
              f"{g['keep3']} reach4 {g['reach4']} keep4 {g['keep4']} | {g['decision_s']:.3f} s/decision")
    for name, d in report['paired'].items():
        cells = ' '.join(f"{m} {d[m]['difference']:+.3f} [{d[m]['ci95'][0]:+.3f}, {d[m]['ci95'][1]:+.3f}]"
                         for m in METRICS)
        print(f'{name:32s} {cells}')
    if args.out:
        args.out.write_text(json.dumps(report, indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
