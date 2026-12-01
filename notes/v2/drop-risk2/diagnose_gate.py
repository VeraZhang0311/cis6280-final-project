"""Did the risk term lower real box losses where it acted? Read-only pass over the round-two run folder.

    python notes/v2/drop-risk2/diagnose_gate.py outputs/planning/v2/drop-risk2 [--previous PREVIOUS_FOLDER]

Needs steps.jsonl, which stays on GRASP. A decision loses a box when its count_after is below the count
before it (the previous decision's count_after, or the episode's start count). "Final goal" means the
goal used for selection (active_index) is the last of the episode's goals, which is when gated modes
open the risk term.
"""
import argparse
import json
from pathlib import Path

import numpy as np

GROUPS = ('A4-32', 'A4-32-FRISK4', 'A4-32-FRISK16', 'A4-32-RISK16-V2', 'A4-32-FRISK4-V2')
PREVIOUS = ('A4-32-RISK4', 'A4-32-RISK16')


def decisions(folder, group):
    for path in sorted((folder/group/'episodes').glob('*/episode.json')):
        e = json.loads(path.read_text())
        before = e.get('start_count', 0) or 0
        for line in (path.parent/'steps.jsonl').read_text().splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            yield e, s, before
            before = s['count_after']


def table(folder, group):
    cells = {(f, k): dict(n=0, lost=0, changed=0, min_risk=[], chosen_risk=[]) for f in (False, True) for k in range(5)}
    events = {}
    final_entry = {}
    for e, s, before in decisions(folder, group):
        key = (e['scene_seed'], e['sample_seed'])
        final = s['active_index'] == e['goals']-1
        c = cells[(final, min(before, 4))]
        c['n'] += 1
        lost = s['count_after'] < before
        c['lost'] += lost
        events.setdefault(key, [0, 0])
        events[key][final] += lost
        if final and key not in final_entry:
            final_entry[key] = before
        if 'min_candidate' in s:
            c['changed'] += s['selected_candidate'] != s['min_candidate']
            c['min_risk'].append(s['candidate_drop_risk'][s['min_candidate']])
            c['chosen_risk'].append(s['candidate_drop_risk'][s['selected_candidate']])
    return cells, events, final_entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    runs = [(g, args.folder) for g in GROUPS]
    if args.previous:
        runs += [(g, args.previous) for g in PREVIOUS]
    print('Box lost within the decision, per 100 decisions, by phase and box count before the decision.')
    print('Cells: decisions | losses per 100 | pick changed | mean P_drop of min pick -> chosen pick')
    stats = {}
    for g, folder in runs:
        label = g if folder == args.folder else f'{g} (previous)'
        cells, events, entry = table(folder, g)
        stats[label] = (cells, events, entry)
        for final in (False, True):
            parts = []
            for k in range(5):
                c = cells[(final, k)]
                if not c['n']:
                    continue
                risk = (f"{np.mean(c['min_risk']):.3f}->{np.mean(c['chosen_risk']):.3f}" if c['min_risk'] else '-')
                ch = f"{c['changed']/c['n']:.2f}" if c['min_risk'] else '-'
                parts.append(f"{k}: {c['n']} | {100*c['lost']/c['n']:.2f} | {ch} | {risk}")
            phase = 'final goal' if final else 'earlier   '
            print(f'  {label:28s} {phase}  ' + '   '.join(parts))
    print('\nBox-loss decisions per episode (earlier goals / final goal), episodes reaching the final goal, '
          'mean boxes when the final goal becomes active')
    for label, (cells, events, entry) in stats.items():
        ev = np.array(list(events.values()))
        print(f'  {label:28s} {ev[:, 0].mean():.2f} / {ev[:, 1].mean():.2f}   reached final {len(entry)}/{len(events)}'
              f'   boxes at entry {np.mean(list(entry.values())):.2f}')
    base = stats['A4-32'][1]
    print('\nPaired with A4-32 (this run): final-goal box-loss decisions per episode, mean difference and '
          'episodes fewer / same / more')
    for label, (_, events, _) in stats.items():
        if label == 'A4-32' or label.endswith('(previous)'):
            continue
        d = np.array([events[k][1]-base[k][1] for k in base])
        print(f'  {label:28s} {d.mean():+.3f}   {int((d < 0).sum())} / {int((d == 0).sum())} / {int((d > 0).sum())}')
    print('\nFour-box retention, paired with the A4-32 of the same run (same scene and seed). "Both": episodes '
          'where both reached four boxes, and how many of them each kept four to the end.')
    for g, folder in runs:
        if g == 'A4-32':
            continue
        b, e = outcomes(folder, 'A4-32'), outcomes(folder, g)
        both = [k for k in b if b[k][0] == 4 and e[k][0] == 4]
        only_a = [k for k in b if b[k][0] == 4 and e[k][0] < 4]
        only_g = [k for k in b if b[k][0] < 4 and e[k][0] == 4]
        kept = lambda o, ks: sum(o[k][1] == 4 for k in ks)
        label = g if folder == args.folder else f'{g} (previous)'
        print(f'  {label:28s} both {len(both):3d}: A4-32 kept {kept(b, both):3d}, group kept {kept(e, both):3d} | '
              f'only A4-32 reached four: {len(only_a):2d} (kept {kept(b, only_a)}) | '
              f'only group reached four: {len(only_g):2d} (kept {kept(e, only_g)})')


def outcomes(folder, group):
    out = {}
    for path in sorted((folder/group/'episodes').glob('*/episode.json')):
        e = json.loads(path.read_text())
        out[(e['scene_seed'], e['sample_seed'])] = (e['peak_boxes'], e['final_boxes'])
    return out


if __name__ == '__main__':
    main()
