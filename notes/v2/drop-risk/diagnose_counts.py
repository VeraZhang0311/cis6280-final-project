"""Where does the risk term act, and what does it cost? Read-only pass over the drop-risk run folder.

    python notes/v2/drop-risk/diagnose_counts.py outputs/planning/v2/drop-risk

Needs steps.jsonl and counts.jsonl, which stay on GRASP. Each decision executes one block of 5 control
steps, so the box count at decision d is the count after control step 5d (the start count for d = 0).
"""
import json
import sys
from pathlib import Path

import numpy as np

O = Path(sys.argv[1])
GROUPS = ('A4-32', 'A4-32-RISK1', 'A4-32-RISK4', 'A4-32-RISK16')
STRIDE = 5


def episodes(group):
    for path in sorted((O/group/'episodes').glob('*/episode.json')):
        e = json.loads(path.read_text())
        steps = [json.loads(l) for l in (path.parent/'steps.jsonl').read_text().splitlines() if l.strip()]
        counts = [json.loads(l)['count'] for l in (path.parent/'counts.jsonl').read_text().splitlines() if l.strip()]
        yield e, steps, counts


rows = {}
for g in GROUPS:
    by_count = {k: dict(n=0, changed=0, min_risk=[], lost=0) for k in range(5)}
    reach = {k: [] for k in (1, 2, 3, 4)}
    drops = []
    for e, steps, counts in episodes(g):
        start = e.get('start_count', 0) or 0
        series = [start]+counts
        for s in steps:
            d = s['decision']
            before = series[STRIDE*d] if STRIDE*d < len(series) else series[-1]
            after = series[min(STRIDE*(d+1), len(series)-1)]
            c = by_count[min(before, 4)]
            c['n'] += 1
            c['lost'] += after < before
            if 'min_candidate' in s:
                c['changed'] += s['selected_candidate'] != s['min_candidate']
                c['min_risk'].append(s['candidate_drop_risk'][s['min_candidate']])
        drops.append(sum(b < a for a, b in zip(series, series[1:])))
        for k in reach:
            step = (e['first_reach_step'] or {}).get(str(k))
            if step is not None:
                reach[k].append(step)
    rows[g] = (by_count, reach, drops)

print('Decisions by box count at decision time: share of decisions | pick changed | mean risk of min pick | '
      'box lost within the decision (per 100)')
for g in GROUPS:
    by_count, _, _ = rows[g]
    total = sum(c['n'] for c in by_count.values())
    cells = []
    for k, c in by_count.items():
        if not c['n']:
            continue
        ch = f"{c['changed']/c['n']:.2f}" if c['min_risk'] else '  - '
        mr = f"{np.mean(c['min_risk']):.3f}" if c['min_risk'] else '  -  '
        cells.append(f"{k}: {c['n']/total:.2f} | {ch} | {mr} | {100*c['lost']/c['n']:.2f}")
    print(f'  {g:13s} ' + '   '.join(cells))

print('\nBox-loss events per episode (count decreases between control steps), and time to first reach k boxes')
for g in GROUPS:
    _, reach, drops = rows[g]
    cells = ', '.join(f"{k}: {len(v)} eps, median step {int(np.median(v)) if v else '-'}" for k, v in reach.items())
    print(f'  {g:13s} loss events mean {np.mean(drops):.2f} (episodes with any {np.mean(np.array(drops) > 0):.2f}) | {cells}')
