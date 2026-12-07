"""Paired comparison of an early-stop run with its base run (same scenes and sample seeds).

Reads the summary of every episode in each run's episodes/ (collect.py format) and the stop records of the stop run.
Differences are stop - base, paired by (scene, sample seed); intervals resample scenes (2,000 draws), with a scene's
sample seeds kept together. For stopped episodes it also checks that the run matched the base up to the stop (the
tower counts at every decision before it), so the effect of the stop can be read episode by episode.

  python notes/v3/early-stop/compare.py --base <dir> [<dir> ...] --stop <dir> --out <report.json>
"""
import argparse
import json
from pathlib import Path

import numpy as np


def episodes(dirs):
    out = {}
    for d in dirs:
        for f in sorted((Path(d)/'episodes').glob('*.npz')):
            if '.tmp' in f.name:
                continue
            with np.load(f) as z:
                s = json.loads(str(z['summary']))
                s['dec_count'] = z['dec_count'].astype(int)
            out[(s['scene_seed'], s['sample_seed'])] = s
    return out


def bootstrap(keys, values, n=2000, seed=0):
    per = {}
    for (scene, _), v in zip(keys, values):
        per.setdefault(scene, []).append(v)
    means = np.array([np.mean(v) for v in per.values()])
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(len(means), size=(n, len(means)))].mean(1)
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', type=Path, nargs='+', required=True)
    p.add_argument('--stop', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base, stop = episodes(args.base), episodes([args.stop])
    keys = sorted(set(base) & set(stop))
    records = {}
    for f in (args.stop/'stops').glob('*.json') if (args.stop/'stops').exists() else []:
        r = json.loads(f.read_text())
        records[(r['episode_seed'] % 1_000_000, r['episode_seed']//1_000_000)] = r
    report = dict(base=[str(d) for d in args.base], stop=str(args.stop), pairs=len(keys),
                  missing_from_stop=len(set(base)-set(stop)), groups={})
    for name, run in (('base', base), ('stop', stop)):
        report['groups'][name] = dict(final=float(np.mean([run[k]['final_count'] for k in keys])),
                                      peak=float(np.mean([run[k]['max_placed'] for k in keys])),
                                      success=float(np.mean([run[k]['success'] for k in keys])))
    for metric, key in (('final', 'final_count'), ('peak', 'max_placed'), ('success', 'success')):
        d = [float(stop[k][key])-float(base[k][key]) for k in keys]
        report[f'd_{metric}'] = float(np.mean(d))
        report[f'd_{metric}_ci'] = bootstrap(keys, d)
    stopped = [k for k in keys if k in records]
    rows = []
    for k in stopped:
        t = records[k]['decision']
        b, s = base[k], stop[k]
        same = len(b['dec_count']) > t and np.array_equal(b['dec_count'][:t+1], s['dec_count'][:t+1])
        rows.append(dict(scene=k[0], sample=k[1], decision=t, step=records[k]['step'], score=records[k]['score'],
                         count_at_stop=int(s['dec_count'][t]), base_final=b['final_count'],
                         stop_final=s['final_count'], base_peak=b['max_placed'], stop_peak=s['max_placed'],
                         base_success=b['success'], same_until_stop=bool(same)))
    report['stopped'] = len(rows)
    report['stopped_same_until_stop'] = sum(r['same_until_stop'] for r in rows)
    report['stopped_by_count'] = {str(c): sum(r['count_at_stop'] == c for r in rows) for c in range(5)}
    report['stopped_helped'] = sum(r['stop_final'] > r['base_final'] for r in rows)
    report['stopped_hurt'] = sum(r['stop_final'] < r['base_final'] for r in rows)
    report['stopped_base_success'] = sum(r['base_success'] for r in rows)
    report['stopped_kept_count'] = sum(r['stop_final'] == r['count_at_stop'] for r in rows)
    unstopped = [k for k in keys if k not in records]
    report['unstopped_identical_final'] = sum(base[k]['final_count'] == stop[k]['final_count'] for k in unstopped)
    report['unstopped'] = len(unstopped)
    print(json.dumps(report, indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(report, rows=rows), indent=1))


if __name__ == '__main__':
    main()
