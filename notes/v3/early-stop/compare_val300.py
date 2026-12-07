"""Benchmark comparison of the early-stop rules: planning/evaluate.py reports on the 300 val scenes, sample seeds 0 2 3.

Groups are given as name=glob (one report per sample seed). Episodes are paired by (scene, sample seed). Differences
are group - base; intervals resample scenes (2,000 draws), with a scene's sample seeds kept together. Stop records
come from the episodes' `early_stop` field (planning/early_stop.StopAgent).

  python notes/v3/early-stop/compare_val300.py --dir <report dir> --base base='<glob>' \
      --group uniform='<glob>' --group count='<glob>' --out <report.json>
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np


def load(pattern):
    out, reports = {}, []
    for f in sorted(glob.glob(pattern)):
        r = json.loads(Path(f).read_text())
        reports.append(dict(file=Path(f).name, code=r.get('code'), config=r.get('config'), sample_seed=r['sample_seed'],
                            early_stop_sha256=r.get('early_stop_sha256'), wall_s=r.get('wall_s')))
        for e in r['episodes']:
            out[(e['scene_seed'], r['sample_seed'])] = e
    return out, reports


def bootstrap(keys, values, n=2000, seed=0):
    per = {}
    for (scene, _), v in zip(keys, values):
        per.setdefault(scene, []).append(v)
    means = np.array([np.mean(v) for v in per.values()])
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(len(means), size=(n, len(means)))].mean(1)
    return [round(float(np.quantile(draws, .025)), 4), round(float(np.quantile(draws, .975)), 4)]


def stats(run, keys):
    return dict(success=float(np.mean([run[k]['success'] for k in keys])),
                peak=float(np.mean([run[k]['max_placed'] for k in keys])),
                final=float(np.mean([run[k]['final_count'] for k in keys])),
                reached={f'placed>={c}': float(np.mean([run[k]['max_placed'] >= c for k in keys])) for c in range(1, 5)})


def diff(a, b, keys):
    out = {}
    for metric, key in (('final', 'final_count'), ('peak', 'max_placed'), ('success', 'success')):
        d = [float(a[k][key])-float(b[k][key]) for k in keys]
        out[metric] = round(float(np.mean(d)), 4)
        out[f'{metric}_ci'] = bootstrap(keys, d)
    return out


def stop_table(run, base, keys):
    rows = [(k, run[k]['early_stop']) for k in keys if run[k].get('early_stop')]
    table = {}
    for k, s in rows:
        c = 'n/a' if s.get('read_count') is None else str(min(s['read_count'], 4))
        t = table.setdefault(c, dict(stops=0, helped=0, hurt=0, net=0))
        d = run[k]['final_count']-base[k]['final_count']
        t['stops'] += 1
        t['helped'] += d > 0
        t['hurt'] += d < 0
        t['net'] += d
    steps = sorted(s['step'] for _, s in rows)
    return dict(stopped=len(rows), by_read_count=table,
                median_step=steps[len(steps)//2] if steps else None,
                stopped_base_success=sum(base[k]['success'] for k, _ in rows),
                unstopped_same_final=sum(run[k]['final_count'] == base[k]['final_count']
                                         for k in keys if not run[k].get('early_stop')),
                unstopped=sum(not run[k].get('early_stop') for k in keys))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--base', required=True, help='name=glob')
    p.add_argument('--group', action='append', required=True, help='name=glob')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    name, pattern = args.base.split('=', 1)
    base, base_reports = load(str(args.dir/pattern))
    groups = {}
    for item in args.group:
        g, pat = item.split('=', 1)
        groups[g] = load(str(args.dir/pat))
    keys = sorted(set(base).intersection(*(set(run) for run, _ in groups.values())))
    report = dict(pairs=len(keys), scenes=len({k[0] for k in keys}), reports={name: base_reports},
                  groups={name: stats(base, keys)}, diffs={}, stops={})
    for g, (run, reports) in groups.items():
        report['reports'][g] = reports
        report['groups'][g] = stats(run, keys)
        report['diffs'][f'{g} - {name}'] = diff(run, base, keys)
        report['stops'][g] = stop_table(run, base, keys)
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            report['diffs'][f'{b} - {a}'] = diff(groups[b][0], groups[a][0], keys)
    for s in (0, 2, 3):
        sk = [k for k in keys if k[1] == s]
        report.setdefault('per_seed', {})[str(s)] = {g: stats(run, sk) for g, run in
                                                     [(name, base)]+[(g, groups[g][0]) for g in names]}
    print(json.dumps(report, indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
