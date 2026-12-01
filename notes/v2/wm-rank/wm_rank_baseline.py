"""Baseline: how well the frozen WM ranks the 32 branched candidates on fit and heldout branch-log decisions.

Run on GRASP (reads cis6280-v2-score-screen-20261130-01): python notes/v2/wm-rank/wm_rank_baseline.py
"""
import glob
import json
import sys

import numpy as np


def fill_forward(distances, available):
    out = np.array(distances, np.float64)
    for b in range(1, out.shape[1]):
        missing = ~available[:, b]
        out[missing, b] = out[missing, b-1]
    return out

W = '/mnt/projects/ll/tianzizh/cis6280-v2-score-screen-20261130-01'
plan = json.load(open(W+'/notes/v2/score-screen/plan.json'))
split_of = {s: k for k in ('fit', 'heldout') for s in plan['scene_splits'][k]}
rows = {k: dict(agree=[], regret=[], spearman=[], count=[], top4=[], gap=[], err_ratio=[]) for k in ('fit', 'heldout')}
mse = {k: [] for k in rows}
files = sorted(glob.glob(W+'/outputs/planning/v2/branch-log/*/episodes/*/branches.npz'))
for n, f in enumerate(files):
    split = split_of[int(f.split('scene-')[1].split('.')[0])]
    with np.load(f) as z:
        ok, count, avail = z['executable'].all(1), z['count_before'], z['available']
        true_d, wm_d = z['true_distance'], z['wm_distance']
        if n % 4 == 0:  # latent MSE on a quarter of the episodes keeps the read cheap
            real, imag = z['real'], z['imagined']
            m = avail & ok[:, None, None]
            mse[split].append(float(((imag[m].astype(np.float32)-real[m].astype(np.float32))**2).mean()))
    tc = np.stack([fill_forward(true_d[i], avail[i]) for i in range(len(true_d))]).min(-1)
    wc = wm_d.astype(np.float64).min(-1)
    r = rows[split]
    for i in np.flatnonzero(ok):
        t, w = tc[i], wc[i]
        pick, best = int(w.argmin()), int(t.argmin())
        sd = t.std(ddof=1)+1e-8
        r['agree'].append(pick == best)
        r['top4'].append(best in np.argsort(w)[:4])
        r['regret'].append((t[pick]-t.min())/sd)
        r['spearman'].append(np.corrcoef(np.argsort(np.argsort(t)), np.argsort(np.argsort(w)))[0, 1])
        r['count'].append(int(count[i]))
        r['gap'].append((np.sort(t)[1]-t.min())/sd)
        # error in the candidate cost after removing the part shared by all candidates, relative to the true spread
        e = (w-t)-(w-t).mean()
        r['err_ratio'].append(e.std(ddof=1)/sd)
    print(n, file=sys.stderr, flush=True)
for split, r in rows.items():
    r = {k: np.array(v) for k, v in r.items()}
    print(f"{split}: {len(r['agree'])} decisions | WM pick = latent-oracle pick {r['agree'].mean():.3f} | oracle in WM top-4 "
          f"{r['top4'].mean():.3f} | normalized regret {r['regret'].mean():.3f} | Spearman {np.nanmean(r['spearman']):.3f} | "
          f"candidate-specific cost error / true spread, median {np.median(r['err_ratio']):.2f} | best-vs-second true gap median "
          f"{np.median(r['gap']):.3f} | latent MSE {np.mean(mse[split]):.5f}")
    for c in range(5):
        m = r['count'] == c
        if m.sum():
            print(f"   boxes {c}: n {m.sum():5d}  agree {r['agree'][m].mean():.3f}  regret {r['regret'][m].mean():.3f}  "
                  f"Spearman {np.nanmean(r['spearman'][m]):.3f}  error/spread {np.median(r['err_ratio'][m]):.2f}")
