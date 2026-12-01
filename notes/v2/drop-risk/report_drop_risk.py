"""Write RESULTS.md for the drop-risk closed-loop run (notes/v2/drop-risk/plan.json).

    python notes/v2/drop-risk/report_drop_risk.py outputs/planning/v2/drop-risk \
        --reference <oracle workspace>/outputs/planning/v2/oracle-r3

Group aggregates and the all-seed paired intervals come from the evaluator's summary.json. Everything
else is read from the episode folders: pick changes and risk values from steps.jsonl, the sample-seed
0/2/3 subset, and the check that A4-32 reproduces the reference run's A4-32 episodes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = 'A4-32'
RISK = ('A4-32-RISK1', 'A4-32-RISK4', 'A4-32-RISK16')
GROUPS = (BASE,)+RISK
PAIRS = tuple((g, BASE) for g in RISK)+(('A4-32-RISK4', 'A4-32-RISK1'), ('A4-32-RISK16', 'A4-32-RISK4'))
OLD_SEEDS = (0, 2, 3)
METRICS = ('peak_boxes', 'final_boxes', 'success')


def load_group(folder, group):
    episodes = {}
    for path in sorted((folder/group/'episodes').glob('*/episode.json')):
        e = json.loads(path.read_text(encoding='utf-8'))
        steps = [json.loads(line) for line in (path.parent/'steps.jsonl').read_text(encoding='utf-8').splitlines()
                 if line.strip()]
        episodes[(e['scene_seed'], e['sample_seed'])] = dict(episode=e, steps=steps)
    return episodes


def bootstrap(a, b, keys, metric, draws=2000):
    """Same rule as evaluate_goal_actor.paired_comparisons: mean per scene, then resample scenes."""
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


def risk_rows(name, episodes):
    steps = [s for v in episodes.values() for s in v['steps'] if 'candidate_drop_risk' in s]
    changed = [s for s in steps if s['selected_candidate'] != s['min_candidate']]
    sel = np.array([s['candidate_drop_risk'][s['selected_candidate']] for s in steps])
    mins = np.array([s['candidate_drop_risk'][s['min_candidate']] for s in steps])
    top = np.array([max(s['candidate_drop_risk']) for s in steps])
    per_episode = [np.mean([s['selected_candidate'] != s['min_candidate'] for s in v['steps']])
                   for v in episodes.values() if v['steps']]
    return (f'| {name} | {len(steps)} | {len(changed)/len(steps):.3f} | {np.mean(mins):.4f} | {np.mean(sel):.4f} | '
            f'{np.mean(mins > .5):.3f} | {np.mean(top > .5):.3f} | {min(per_episode):.3f} / {max(per_episode):.3f} |')


def reproduction(current, reference):
    keys = sorted(k for k in current if k[1] in OLD_SEEDS)
    missing = [k for k in keys if k not in reference]
    same_outcome = same_picks = 0
    differ = []
    for k in keys:
        if k in missing:
            continue
        a, b = current[k], reference[k]
        outcome = all(a['episode'][m] == b['episode'][m] for m in METRICS+('steps', 'decisions'))
        pa, pb = ([s['selected_candidate'] for s in x['steps']] for x in (a, b))
        picks = pa == pb
        same_outcome += outcome
        same_picks += picks
        if not (outcome and picks):
            first = next((i for i, (x, y) in enumerate(zip(pa, pb)) if x != y), min(len(pa), len(pb)))
            differ.append(f"{k}: peak {a['episode']['peak_boxes']} vs {b['episode']['peak_boxes']}, "
                          f"final {a['episode']['final_boxes']} vs {b['episode']['final_boxes']}, "
                          f"decisions {len(pa)} vs {len(pb)}, first differing pick at decision {first}")
    return keys, missing, same_outcome, same_picks, differ


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--reference', type=Path, help='Earlier run folder holding A4-32 episodes for seeds 0/2/3')
    args = parser.parse_args()
    summary = json.loads((args.folder/'summary.json').read_text(encoding='utf-8'))
    run = json.loads((args.folder/'run.json').read_text(encoding='utf-8'))
    data = {g: load_group(args.folder, g) for g in GROUPS}
    keys = sorted(data[BASE])
    if any(sorted(data[g]) != keys for g in GROUPS):
        raise ValueError('every group must cover the same scene/seed pairs')
    for g in GROUPS:
        if summary['groups'][g]['episodes'] != len(data[g]):
            raise ValueError(f'{g}: summary.json and episode folders disagree')
    old = [k for k in keys if k[1] in OLD_SEEDS]
    scenes = sorted({k[0] for k in keys})

    lines = ['# A4-32 + learned drop risk: closed-loop results', '',
             f"Source: `{args.folder}` ({len(keys)} scene/seed pairs per group, {len(scenes)} development scenes, "
             f"sample seeds {sorted({k[1] for k in keys})}). Probe sha256 `{run['models']['risk_probe']['sha256'][:16]}...`. "
             'Development-scene evidence with three weights tried; see [plan.json](plan.json).', '',
             '## Groups', '',
             '| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | '
             'Peak >= 1/2/3/4 | Decision s |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [group_row(g, data[g]) for g in GROUPS]

    lines += ['', '## Paired differences, all seeds (scene bootstrap, 95% interval)', '',
              'Primary: `A4-32-RISK4 - A4-32` in final boxes.', '',
              '| Comparison | Peak | Final | Success (pp) | Final: better / tie / worse episodes |',
              '| --- | ---: | ---: | ---: | ---: |']
    pairs = summary['paired_comparisons']
    for left, right in PAIRS:
        m = pairs[f'{left}_minus_{right}']['metrics']
        cells = [fmt(m[x]['difference'], *(m[x]['ci95'] or (None, None)), scale=100 if x == 'success' else 1,
                     digits=1 if x == 'success' else 3) for x in METRICS]
        d = [data[left][k]['episode']['final_boxes']-data[right][k]['episode']['final_boxes'] for k in keys]
        lines.append(f"| {left} - {right} | {' | '.join(cells)} | "
                     f"{sum(x > 0 for x in d)} / {sum(x == 0 for x in d)} / {sum(x < 0 for x in d)} |")

    lines += ['', '## Sample seeds 0/2/3 only (as in earlier development runs)', '',
              '| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | '
              'Peak >= 1/2/3/4 | Decision s |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [group_row(g, {k: data[g][k] for k in old}) for g in GROUPS]
    lines += ['', '| Comparison | Peak | Final | Success (pp) |', '| --- | ---: | ---: | ---: |']
    for left, right in PAIRS:
        cells = []
        for x in METRICS:
            value, low, high = bootstrap(data[left], data[right], old, x)
            cells.append(fmt(value, low, high, scale=100 if x == 'success' else 1, digits=1 if x == 'success' else 3))
        lines.append(f"| {left} - {right} | {' | '.join(cells)} |")

    lines += ['', '## Risk term in the loop (pooled over decisions)', '',
              'Each risk-mode decision logs the candidate A4-32 would pick (`min_candidate`). Risk values are '
              'the probe\'s max drop probability over imagined blocks 4/8/12/16.', '',
              '| Group | Decisions | Pick changed | Risk of min pick | Risk of chosen pick | '
              'Min pick risk > .5 | Any candidate risk > .5 | Pick changed per episode (min / max) |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [risk_rows(g, data[g]) for g in RISK]

    if args.reference:
        reference = load_group(args.reference, BASE)
        old_keys, missing, same_outcome, same_picks, differ = reproduction(data[BASE], reference)
        lines += ['', '## Check: A4-32 reproduces the reference run', '',
                  f'Reference: `{args.reference}`. Seeds 0/2/3: {len(old_keys)} episodes, {len(missing)} missing in the '
                  f'reference, {same_outcome} with equal peak/final/success/steps/decisions, '
                  f'{same_picks} with an identical sequence of selected candidates.']
        lines += [f'- differs: {line}' for line in differ]
    text = '\n'.join(lines)+'\n'
    (args.folder/'RESULTS.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
