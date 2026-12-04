"""Closed-loop comparison of the joint-finetune arms with the frozen reference on the same scenes and seeds.

Each folder is an evaluate_goal_actor output (<folder>/<group>/episodes/*/episode.json). Episodes are paired by
(scene, sample seed); differences use a scene bootstrap (2000 draws, 95% interval).

    python notes/v3/joint/compare.py --ref outputs/planning/v3/joint-ref \
        --intent0 outputs/planning/v3/joint-intent0-s0 --intent1 outputs/planning/v3/joint-intent1-s0 \
        [--supplement intent0-best=outputs/planning/v3/joint-intent0-s0-best] [--out c.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 2000
METRICS = ('final_boxes', 'peak_boxes', 'success', 'peak_to_final_loss')
GROUPS = ('D1-RANDOM', 'D-32', 'D-32-END')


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
    p.add_argument('--ref', type=Path, required=True, help='frozen smwm-c3 + v3-FH best.pt')
    p.add_argument('--intent0', type=Path, required=True, help='joint finetune, control arm')
    p.add_argument('--intent1', type=Path, required=True, help='joint finetune, intent arm')
    p.add_argument('--supplement', nargs='*', default=[], metavar='NAME=FOLDER',
                   help='extra checkpoints (e.g. intent0-best=outputs/...), each compared with the reference')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    models = dict(ref=args.ref, intent0=args.intent0, intent1=args.intent1)
    extra = dict(item.split('=', 1) for item in args.supplement)
    models.update(extra)
    rows = {(m, g): episodes(folder, g) for m, folder in models.items() for g in GROUPS}
    report = dict(groups={f'{m} {g}': describe(r) for (m, g), r in rows.items()}, paired={})
    for g in GROUPS:
        report['paired'][f'{g}: intent1 - intent0'] = paired(rows['intent1', g], rows['intent0', g])
        report['paired'][f'{g}: intent0 - ref'] = paired(rows['intent0', g], rows['ref', g])
        report['paired'][f'{g}: intent1 - ref'] = paired(rows['intent1', g], rows['ref', g])
        for m in extra:
            report['paired'][f'{g}: {m} - ref'] = paired(rows[m, g], rows['ref', g])
    for m in models:
        report['paired'][f'{m}: D-32 - D1-RANDOM'] = paired(rows[m, 'D-32'], rows[m, 'D1-RANDOM'])
        report['paired'][f'{m}: D-32-END - D1-RANDOM'] = paired(rows[m, 'D-32-END'], rows[m, 'D1-RANDOM'])
    for name, g in report['groups'].items():
        print(f"{name:20s} n={g['episodes']} final {g['final_boxes']:.3f} peak {g['peak_boxes']:.3f} "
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
