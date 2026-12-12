"""Summarize 300-scene evaluate.py runs (sample seeds 0 2 3) and paired scene-bootstrap differences.

    python scripts/compare_val300.py G-32=notes/adaln/val300/adaln-g32 A4-32=notes/adaln/val300/a4-32 [name=dir ...]

Each dir holds the three evaluate.py reports of one agent. The first run is compared with every other run:
per scene, the mean over the three sample seeds of (first - other), then 10,000 bootstrap resamples of the
300 scenes (seed 0) for a 95% interval.
"""
import glob, json, sys
import numpy as np

RUNS = dict(a.split('=', 1) for a in sys.argv[1:])


def load(d):
    eps = {}
    for f in sorted(glob.glob(f'{d}/*-n300-h1795*.json')):
        rep = json.load(open(f))
        sample = int(f.split('.sample')[1].split('.')[0]) if '.sample' in f else 0
        for e in rep['episodes']:
            eps[(e['scene_seed'], sample)] = e
    assert len(eps) == 900, (d, len(eps))
    return eps


data = {k: load(v) for k, v in RUNS.items()}
keys = sorted(next(iter(data.values())))
scenes = sorted({s for s, _ in keys})
print(f'{"run":10s} {"mean boxes":>10s} {"final":>6s} {"success":>7s} {"agent_s":>7s}  reach>=1..4')
for k, eps in data.items():
    mb = np.mean([eps[x]['max_placed'] for x in keys]); fc = np.mean([eps[x]['final_count'] for x in keys])
    sr = np.mean([bool(eps[x]['success']) for x in keys]); ag = np.mean([eps[x]['agent_s'] for x in keys])
    reach = [np.mean([eps[x]['max_placed'] >= h for x in keys]) for h in (1, 2, 3, 4)]
    print(f'{k:10s} {mb:10.3f} {fc:6.3f} {sr:7.3f} {ag:7.1f}  ' + ' '.join(f'{r:.3f}' for r in reach))
rng = np.random.default_rng(0)
idx = rng.integers(0, len(scenes), size=(10000, len(scenes)))


def diff(a, b, field):
    f = (lambda e: float(bool(e['success']))) if field == 'success' else (lambda e: float(e[field]))
    per_scene = np.array([np.mean([f(data[a][(s, m)]) - f(data[b][(s, m)]) for m in (0, 2, 3)]) for s in scenes])
    boot = per_scene[idx].mean(1)
    return per_scene.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


names = list(data)
for a, b in [(names[0], names[1])] + [(names[0], n) for n in names[2:]]:
    out = [f'{a} - {b}:']
    for field in ('max_placed', 'final_count', 'success'):
        m, lo, hi = diff(a, b, field)
        out.append(f'{field} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    print('  '.join(out))
