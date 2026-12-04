"""Open-loop chunk execution against k = 1 for one joint arm, on the same scenes and sample seeds.

The k = 1 groups (D1-RANDOM, D-32) come from the arm's joint comparison run. Episodes are paired by (scene, sample
seed), with a scene bootstrap (notes/v3/joint/compare.py).

The comparisons are:
- for each family and k: <base>-X<k> - <base>;
- for each k: D-32-X<k> - D1-RANDOM-X<k> (with k = 1: D-32 - D1-RANDOM);
- with --xmin: <base>-XMIN - <base> and D-32-XMIN - D1-RANDOM-XMIN.

    python notes/v3/chunk/compare_chunks.py --k1 outputs/planning/v3/joint-intent0-s0 \
        --random outputs/planning/v3/chunk-intent0-s0-random --wm32 outputs/planning/v3/chunk-intent0-s0-wm32 \
        [--xmin outputs/planning/v3/chunk-intent0-s0-xmin] [--out c.json]

"blocks / samples" is the mean number of executed blocks per sample (k, or the mean nearest block for XMIN).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('joint_compare', Path(__file__).resolve().parents[1]/'joint'/'compare.py')
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)
KS = (2, 4, 8, 16)
FAMILIES = {'random': 'D1-RANDOM', 'wm32': 'D-32'}


def compute(folder, group):
    """Samples and actor/WM seconds per episode; k = 1 runs predate the plans field (one sample per block)."""
    rows = {}
    for path in sorted(Path(folder, group, 'episodes').glob('*/episode.json')):
        e = json.loads(path.read_text(encoding='utf-8'))
        rows[(e['scene_seed'], e['sample_seed'])] = dict(plans=e.get('plans', e['decisions']),
                                                         blocks=e['decisions'], seconds=sum(e['decision_times_s']))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--k1', type=Path, required=True, help="the arm's joint run (D1-RANDOM and D-32 at k = 1)")
    p.add_argument('--random', type=Path, required=True, help='D1-RANDOM-X2/4/8/16 run')
    p.add_argument('--wm32', type=Path, required=True, help='D-32-X2/4/8/16 run')
    p.add_argument('--xmin', type=Path, help='D1-RANDOM-XMIN and D-32-XMIN run')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    runs = [(base, args.k1) for base in FAMILIES.values()]
    runs += [(f'{base}-X{k}', folder) for base, folder in (('D1-RANDOM', args.random), ('D-32', args.wm32))
             for k in KS]
    runs += [(f'{base}-XMIN', args.xmin) for base in FAMILIES.values()] if args.xmin else []
    groups, rows = {}, {}
    for mode, folder in runs:
        rows[mode], c = joint.episodes(folder, mode), compute(folder, mode)
        plans, blocks = sum(r['plans'] for r in c.values()), sum(r['blocks'] for r in c.values())
        groups[mode] = dict(joint.describe(rows[mode]), plans=plans/len(c), blocks=blocks/len(c),
                            blocks_per_plan=blocks/plans, seconds=float(np.mean([r['seconds'] for r in c.values()])))
    paired = {}
    for base in FAMILIES.values():
        for k in KS:
            paired[f'{base}-X{k} - {base}'] = joint.paired(rows[f'{base}-X{k}'], rows[base])
        if args.xmin:
            paired[f'{base}-XMIN - {base}'] = joint.paired(rows[f'{base}-XMIN'], rows[base])
    paired['D-32 - D1-RANDOM'] = joint.paired(rows['D-32'], rows['D1-RANDOM'])
    for k in [*KS, 'MIN'] if args.xmin else KS:
        paired[f'D-32-X{k} - D1-RANDOM-X{k}'] = joint.paired(rows[f'D-32-X{k}'], rows[f'D1-RANDOM-X{k}'])
    for name, g in groups.items():
        print(f"{name:14s} n={g['episodes']} final {g['final_boxes']:.3f} peak {g['peak_boxes']:.3f} "
              f"success {g['success']:.3f} loss {g['peak_to_final_loss']:.3f} | reach4 {g['reach4']} keep4 "
              f"{g['keep4']} | samples {g['plans']:.1f}, blocks {g['blocks']:.1f} ({g['blocks_per_plan']:.2f} per "
              f"sample), {g['seconds']:.1f} s per episode")
    for name, d in paired.items():
        cells = ' '.join(f"{m} {d[m]['difference']:+.3f} [{d[m]['ci95'][0]:+.3f}, {d[m]['ci95'][1]:+.3f}]"
                         for m in joint.METRICS)
        print(f'{name:28s} {cells}')
    if args.out:
        args.out.write_text(json.dumps(dict(groups=groups, paired=paired), indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
