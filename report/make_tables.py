"""Report tables from the evaluate.py JSON reports of report/runs.json.

Mean boxes is the official metric: the mean over episodes of `max_placed`, the peak stack in the goal zone
(`summary.mean_max_placed` of each report). Success, final boxes (`final_count`) and placed>=k come from the same
episodes. agent_s is the time spent in the agent's step() per episode, as evaluate.py records it.

Differences pair episodes by (scene, sample seed). Intervals: 95% scene bootstrap, 2,000 draws; a scene's sample seeds
are averaged first and kept together. Missing runs are skipped, so the script also works on partial results.

  python report/make_tables.py --dir report/results/val300 --out report/results/tables
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PLANNER_BOXES = 1.41  # course table, the Performance reference
COURSE_BASELINES = {'baseline-policy': 1.27, 'baseline-planner': 1.41}

TABLES = {
    'official': dict(
        title='Official results: 300 val scenes x sample seeds 0, 2, 3',
        runs=['baseline-policy', 'baseline-planner', 'main'],
        diffs=[('main', 'baseline-planner'), ('main', 'baseline-policy')]),
    'experiment-a': dict(
        title='Experiment A: with and without world-model ranking (final actor and WM)',
        runs=['joint-d1', 'joint-d32', 'joint-d1-x4', 'main'],
        diffs=[('joint-d32', 'joint-d1'), ('main', 'joint-d1-x4'), ('joint-d1-x4', 'joint-d1'), ('main', 'joint-d32'),
               ('main', 'joint-d1')]),
    'experiment-b': dict(
        title='Experiment B: one stage at a time',
        runs=['baseline-policy', 'v2-d1', 'v3-d1', 'v3fh-d1', 'joint-d1', 'v3fh-x4', 'main'],
        diffs=[('v2-d1', 'baseline-policy'), ('v3-d1', 'v2-d1'), ('v3fh-d1', 'v3-d1'), ('joint-d1', 'v3fh-d1'),
               ('v3fh-x4', 'v3fh-d1'), ('main', 'v3fh-x4')]),
}
METRICS = (('mean_boxes', 'max_placed'), ('final', 'final_count'), ('success', 'success'))


def load_run(directory):
    """Episodes keyed by (scene, sample seed), and one entry per report file."""
    episodes, reports = {}, []
    for f in sorted(Path(directory).glob('*.json')):
        r = json.loads(f.read_text())
        if 'episodes' not in r:
            continue
        reports.append(dict(file=f.name, code=r.get('code'), kind=r.get('kind'), policy=r.get('policy'),
                            world_model=r.get('world_model'), config=r.get('config'), sample_seed=r['sample_seed'],
                            episodes=len(r['episodes']), wall_s=r.get('wall_s'),
                            mean_max_placed=r['summary'].get('mean_max_placed')))
        for e in r['episodes']:
            episodes[(e['scene_seed'], r['sample_seed'])] = e
    return episodes, reports


def run_stats(episodes, keys=None):
    keys = sorted(episodes) if keys is None else keys
    ep = [episodes[k] for k in keys]
    out = dict(episodes=len(ep), scenes=len({k[0] for k in keys}),
               mean_boxes=float(np.mean([e['max_placed'] for e in ep])),
               final=float(np.mean([e['final_count'] for e in ep])),
               success=float(np.mean([e['success'] for e in ep])),
               reached={f'placed>={c}': float(np.mean([e['max_placed'] >= c for e in ep])) for c in range(1, 5)},
               agent_s=float(np.mean([e['agent_s'] for e in ep])),
               episode_s=float(np.mean([e['seconds'] for e in ep])))
    out['per_seed_mean_boxes'] = {str(s): float(np.mean([episodes[k]['max_placed'] for k in keys if k[1] == s]))
                                  for s in sorted({k[1] for k in keys})}
    return out


def bootstrap(keys, values, n=2000, seed=0):
    per = {}
    for (scene, _), v in zip(keys, values):
        per.setdefault(scene, []).append(v)
    means = np.array([np.mean(v) for v in per.values()])
    draws = means[np.random.default_rng(seed).integers(len(means), size=(n, len(means)))].mean(1)
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def paired(a, b):
    keys = sorted(set(a) & set(b))
    out = dict(pairs=len(keys))
    for name, key in METRICS:
        d = [float(a[k][key])-float(b[k][key]) for k in keys]
        out[name], out[name+'_ci'] = float(np.mean(d)), bootstrap(keys, d)
    return out


def performance_points(mean_boxes, f=1.0):
    """Rubric: 10 + 10 x (Mean boxes - 1.41) / F, clipped to 0-20 and rounded (F = 1.0 for the training track)."""
    return int(round(min(max(10+10*(mean_boxes-BASELINE_PLANNER_BOXES)/f, 0), 20)))


def run_env(directory):
    f = Path(directory)/'commands.jsonl'
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []
    return sorted({(r.get('node'), r.get('gpu'), r.get('commit')) for r in rows}, key=str)


def build(directory, spec):
    runs, reports, env = {}, {}, {}
    for run in spec['runs']:
        if (Path(directory)/run).is_dir():
            episodes, files = load_run(Path(directory)/run)
            if episodes:
                runs[run], reports[run], env[run] = episodes, files, run_env(Path(directory)/run)
    out = dict(runs={r: dict(about=spec['runs'][r]['about'], kind=spec['runs'][r]['kind'], **run_stats(e),
                             reports=reports[r], environment=env[r]) for r, e in runs.items()}, tables={})
    for name, t in TABLES.items():
        table = dict(title=t['title'], runs=[r for r in t['runs'] if r in runs], diffs=[])
        for a, b in t['diffs']:
            if a in runs and b in runs:
                table['diffs'].append(dict(a=a, b=b, **paired(runs[a], runs[b])))
        out['tables'][name] = table
    if 'main' in runs and 'baseline-planner' in runs:
        main, base = out['runs']['main'], out['runs']['baseline-planner']
        out['compute'] = dict(main_agent_s=main['agent_s'], baseline_planner_agent_s=base['agent_s'],
                              ratio=main['agent_s']/base['agent_s'],
                              same_node=bool(env['main']) and env['main'] == env['baseline-planner'],
                              main_environment=env['main'], baseline_environment=env['baseline-planner'])
    if 'main' in runs:
        out['performance_points'] = performance_points(out['runs']['main']['mean_boxes'])
    return out


def ci(x):
    return f'[{x[0]:+.3f}, {x[1]:+.3f}]'


def markdown(result):
    lines = []
    for t in result['tables'].values():
        if not t['runs']:
            continue
        lines += [f"## {t['title']}", '',
                  '| Run | Kind | Episodes | Mean boxes | Final | Success | >=1 | >=2 | >=3 | 4 | agent_s / episode |',
                  '|---|---|---|---|---|---|---|---|---|---|---|']
        for r in t['runs']:
            s = result['runs'][r]
            reached = ' | '.join(f"{s['reached'][f'placed>={c}']:.3f}" for c in range(1, 5))
            course = f" (course {COURSE_BASELINES[r]:.2f})" if r in COURSE_BASELINES else ''
            lines.append(f"| {r} | {s['kind']} | {s['episodes']} | {s['mean_boxes']:.3f}{course} | {s['final']:.3f} | "
                         f"{s['success']:.3f} | {reached} | {s['agent_s']:.1f} |")
        if t['diffs']:
            lines += ['', '| Difference | Pairs | Mean boxes | Final | Success |', '|---|---|---|---|---|']
            for d in t['diffs']:
                lines.append(f"| {d['a']} - {d['b']} | {d['pairs']} | {d['mean_boxes']:+.3f} {ci(d['mean_boxes_ci'])} | "
                             f"{d['final']:+.3f} {ci(d['final_ci'])} | {d['success']:+.3f} {ci(d['success_ci'])} |")
        lines.append('')
    if 'compute' in result:
        c = result['compute']
        lines += ['## Compute', '',
                  f"main agent_s per episode {c['main_agent_s']:.1f}, baseline planner {c['baseline_planner_agent_s']:.1f}: "
                  f"ratio {c['ratio']:.2f} (limit 3). Same node and GPU: {c['same_node']}.", '']
    if 'performance_points' in result:
        lines += [f"Performance points (training track, F = 1.0): {result['performance_points']}", '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, required=True, help='directory with one subdirectory of reports per run')
    p.add_argument('--spec', type=Path, default=ROOT/'report'/'runs.json')
    p.add_argument('--out', type=Path, required=True, help='output stem: writes <out>.json and <out>.md')
    args = p.parse_args()
    result = build(args.dir, json.loads(args.spec.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=1))
    args.out.with_suffix('.md').write_text(markdown(result))
    print(markdown(result))


if __name__ == '__main__':
    main()
