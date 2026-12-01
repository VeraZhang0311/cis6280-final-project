"""Write RESULTS.md for the second drop-risk closed-loop run (notes/v2/drop-risk2/plan.json).

    python notes/v2/drop-risk2/report_drop_risk2.py outputs/planning/v2/drop-risk2 \
        --previous <drop-risk workspace>/outputs/planning/v2/drop-risk \
        --cross A4-32-RISK4-V2:A4-32-RISK4 A4-32-FRISK4:A4-32-RISK4 A4-32-FRISK16:A4-32-RISK16

Group aggregates and the within-run paired intervals come from the evaluator's summary.json. The
episode folders give the rest: how often the final-goal gate is open and what the risk term does
there, comparisons with groups of the previous run (same scenes, seeds and evaluation setup), the
check that A4-32 reproduces the previous run's A4-32, and the check that a gated group picks exactly
as A4-32 while its gate is closed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = 'A4-32'
METRICS = ('peak_boxes', 'final_boxes', 'success')
OLD_SEEDS = (0, 2, 3)


def load_group(folder, group):
    episodes = {}
    for path in sorted((folder/group/'episodes').glob('*/episode.json')):
        e = json.loads(path.read_text(encoding='utf-8'))
        steps = [json.loads(line) for line in (path.parent/'steps.jsonl').read_text(encoding='utf-8').splitlines()
                 if line.strip()]
        episodes[(e['scene_seed'], e['sample_seed'])] = dict(episode=e, steps=steps)
    return episodes


def bootstrap(a, b, keys, metric, draws=2000):
    """As evaluate_goal_actor.paired_comparisons: mean difference per scene, then resample scenes."""
    scenes = sorted({k[0] for k in keys})
    per_scene = np.array([np.mean([float(a[k]['episode'][metric])-float(b[k]['episode'][metric])
                                   for k in keys if k[0] == s]) for s in scenes])
    samples = np.random.default_rng(0).integers(len(scenes), size=(draws, len(scenes)))
    low, high = np.quantile(per_scene[samples].mean(-1), [.025, .975])
    return float(per_scene.mean()), float(low), float(high)


def fmt(value, low=None, high=None, scale=1., digits=3):
    if low is None:
        return f'{value*scale:+.{digits}f}'
    return f'{value*scale:+.{digits}f} [{low*scale:+.{digits}f}, {high*scale:+.{digits}f}]'


def group_row(name, episodes):
    es = [v['episode'] for v in episodes.values()]
    n = len(es)
    reached = [e for e in es if e['peak_boxes'] >= 4]
    times = [t for e in es for t in e['decision_times_s']]
    return (f"| {name} | {n} | {np.mean([e['peak_boxes'] for e in es]):.3f} | "
            f"{np.mean([e['final_boxes'] for e in es]):.3f} | {sum(e['success'] for e in es)}/{n} | "
            f"{np.mean([e['peak_boxes']-e['final_boxes'] for e in es]):.3f} | "
            f"{sum(e['final_boxes'] >= 4 for e in reached)}/{len(reached)} | "
            + ' / '.join(f"{np.mean([e['peak_boxes'] >= k for e in es]):.2f}" for k in (1, 2, 3, 4))
            + f' | {np.mean(times):.3f} |')


def comparison_row(label, a, b, keys, with_counts=True):
    cells = []
    for x in METRICS:
        value, low, high = bootstrap(a, b, keys, x)
        cells.append(fmt(value, low, high, scale=100 if x == 'success' else 1, digits=1 if x == 'success' else 3))
    row = f"| {label} | {' | '.join(cells)} |"
    if with_counts:
        d = [a[k]['episode']['final_boxes']-b[k]['episode']['final_boxes'] for k in keys]
        row += f" {sum(x > 0 for x in d)} / {sum(x == 0 for x in d)} / {sum(x < 0 for x in d)} |"
    return row


def risk_row(name, episodes):
    steps = [s for v in episodes.values() for s in v['steps'] if 'candidate_drop_risk' in s]
    active = [s for s in steps if s.get('risk_active', True)]
    changed = [s for s in active if s['selected_candidate'] != s['min_candidate']]
    mins = np.array([s['candidate_drop_risk'][s['min_candidate']] for s in active]) if active else np.zeros(0)
    chosen = np.array([s['candidate_drop_risk'][s['selected_candidate']] for s in active]) if active else np.zeros(0)
    def mean(x):
        return f'{np.mean(x):.4f}' if len(x) else '-'
    return (f'| {name} | {len(steps)} | {len(active)/len(steps):.3f} | '
            f"{(len(changed)/len(active) if active else 0):.3f} | {len(changed)/len(steps):.3f} | "
            f'{mean(mins)} | {mean(chosen)} |')


def gate_check(group, base):
    """Gate closed -> A4-32's pick; and each episode equals A4-32's up to its first open-gate decision."""
    closed = [s for v in group.values() for s in v['steps'] if s.get('risk_active') is False]
    bad = sum(s['selected_candidate'] != s['min_candidate'] for s in closed)
    prefix_ok = never_open = 0
    for key, v in group.items():
        picks = [s['selected_candidate'] for s in v['steps']]
        first = next((i for i, s in enumerate(v['steps']) if s.get('risk_active')), len(picks))
        never_open += first == len(picks)
        reference = [s['selected_candidate'] for s in base[key]['steps']]
        prefix_ok += picks[:first] == reference[:first]
    return len(closed), bad, prefix_ok, never_open, len(group)


def reproduction(current, reference):
    keys = sorted(k for k in current if k in reference)
    same_outcome = same_picks = 0
    differ = []
    for k in keys:
        a, b = current[k], reference[k]
        outcome = all(a['episode'][m] == b['episode'][m] for m in METRICS+('steps', 'decisions'))
        pa, pb = ([s['selected_candidate'] for s in x['steps']] for x in (a, b))
        same_outcome += outcome
        same_picks += pa == pb
        if not (outcome and pa == pb):
            first = next((i for i, (x, y) in enumerate(zip(pa, pb)) if x != y), min(len(pa), len(pb)))
            differ.append(f"{k}: final {a['episode']['final_boxes']} vs {b['episode']['final_boxes']}, "
                          f'first differing pick at decision {first}')
    return keys, same_outcome, same_picks, differ


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--previous', type=Path, required=True, help='Earlier run with A4-32 and the v1 risk groups')
    parser.add_argument('--cross', nargs='*', default=[], help='CURRENT:PREVIOUS group pairs to compare across runs')
    args = parser.parse_args()
    summary = json.loads((args.folder/'summary.json').read_text(encoding='utf-8'))
    run = json.loads((args.folder/'run.json').read_text(encoding='utf-8'))
    groups = [BASE]+[g for g in summary['groups'] if g != BASE]
    data = {g: load_group(args.folder, g) for g in groups}
    keys = sorted(data[BASE])
    if any(sorted(data[g]) != keys for g in groups):
        raise ValueError('every group must cover the same scene/seed pairs')
    for g in groups:
        if summary['groups'][g]['episodes'] != len(data[g]):
            raise ValueError(f'{g}: summary.json and episode folders disagree')
    previous = {g: load_group(args.previous, g) for g in {BASE, *(c.split(':')[1] for c in args.cross)}}
    old = [k for k in keys if k[1] in OLD_SEEDS]
    probes = {k: run['models'][k]['sha256'][:16] for k in ('risk_probe', 'risk_probe_v2') if k in run['models']}

    lines = ['# A4-32 drop risk, second round: final-goal gate and probe v2', '',
             f"Source: `{args.folder}` ({len(keys)} scene/seed pairs per group, "
             f"{len({k[0] for k in keys})} development scenes, sample seeds {sorted({k[1] for k in keys})}). "
             f"Probes (sha256 prefix): {probes}. Previous run for cross-run rows: `{args.previous}`. "
             'Development-scene evidence; see [plan.json](plan.json).', '',
             '## Groups', '',
             '| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | '
             'Peak >= 1/2/3/4 | Decision s |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [group_row(g, data[g]) for g in groups]
    lines += ['', 'Previous run, same scenes and seeds:', '',
              '| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | '
              'Peak >= 1/2/3/4 | Decision s |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [group_row(f'{g} (previous)', previous[g]) for g in sorted(previous, key=lambda g: (g != BASE, g))]

    lines += ['', '## Paired differences, all seeds (scene bootstrap, 95% interval, unadjusted)', '',
              '| Comparison | Peak | Final | Success (pp) | Final: better / tie / worse episodes |',
              '| --- | ---: | ---: | ---: | ---: |']
    for name in summary['paired_comparisons']:
        left, right = name.split('_minus_')
        lines.append(comparison_row(f'{left} - {right}', data[left], data[right], keys))
    for pair in args.cross:
        left, right = pair.split(':')
        lines.append(comparison_row(f'{left} - {right} (previous run)', data[left], previous[right], keys))

    lines += ['', '## Sample seeds 0/2/3 only', '',
              '| Comparison | Peak | Final | Success (pp) |', '| --- | ---: | ---: | ---: |']
    for name in summary['paired_comparisons']:
        left, right = name.split('_minus_')
        lines.append(comparison_row(f'{left} - {right}', data[left], data[right], old, with_counts=False))

    lines += ['', '## Risk term in the loop (pooled over decisions)', '',
              'Gate open: share of decisions where the risk term counts (always 1 for ungated groups). Pick changed '
              'compares with the candidate A4-32 would pick at the same state (`min_candidate`).', '',
              '| Group | Decisions | Gate open | Pick changed while open | Pick changed, all decisions | '
              'Risk of min pick (open) | Risk of chosen pick (open) |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [risk_row(g, data[g]) for g in groups if g != BASE]

    lines += ['', '## Checks', '']
    keys_ref, same_outcome, same_picks, differ = reproduction(data[BASE], previous[BASE])
    lines.append(f'- A4-32 against the previous run: {len(keys_ref)} episodes compared, {same_outcome} with equal '
                 f'peak/final/success/steps/decisions, {same_picks} with identical selected candidates.')
    lines += [f'  - differs: {line}' for line in differ]
    for g in groups:
        if any(s.get('risk_active') is False for v in data[g].values() for s in v['steps']):
            closed, bad, prefix_ok, never_open, n = gate_check(data[g], data[BASE])
            lines.append(f'- {g}: {closed} gate-closed decisions, {bad} picks differing from `min_candidate`; '
                         f'{prefix_ok}/{n} episodes equal A4-32 up to the first open-gate decision; '
                         f'{never_open} episodes never opened the gate.')
    text = '\n'.join(lines)+'\n'
    (args.folder/'RESULTS.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
