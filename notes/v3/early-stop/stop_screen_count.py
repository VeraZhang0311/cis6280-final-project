"""Offline screen for count-dependent stop thresholds, with the box count read from the frame.

The rule of stop_screen.py uses one threshold for every box count. Here the threshold depends on the count a probe
reads from the current frame (the benchmark count: boxes the hand touches are left out), in three groups: at most
1, 2, and at least 3 boxes. The stop score is still the `gain` head; m stays 2. The rule never reads simulator state.

Selection (fixed before any run of this script), on the training episodes only:
- the same two scene folds as stop_screen.py; per fold, the `gain` head (2,000 steps, the frozen recipe) and the count
  probe are trained on the other fold;
- every combination of thresholds in TAUS for the three groups ('never' = no stop in that group);
- chosen: the largest mean conservative final gain (ties: fewer stops). The uniform rule (0.2, 0.2, 0.2) is in the
  grid and reported for comparison.

The frozen count rule keeps the frozen `gain` head of the uniform rule (scorer.pt) and adds a count probe trained on
all training episodes with the same latent normalization. It is written to <out>/scorer.pt. The held-out episodes
(already used by the earlier screen and closed loop) are reported for information only.

  python notes/v3/early-stop/stop_screen_count.py --encoder <wm.pt> --train <dir> <dir> --heldout <dir> \
      --scorer <uniform scorer.pt> --out <dir>
"""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'wm-collapse'))
from evaluate_wm import mlp  # noqa: E402
from stop_screen import bootstrap, features, fit, fold_of, load, score, sha256, summarize  # noqa: E402

TAUS = (.1, .2, .3, .4, .5, .6, .8, 1., None)
GROUPS = ('1', '2', '3')  # at most 1, exactly 2, at least 3 boxes
M = 2


def group_of(count):
    return np.clip(count, 1, 3).astype(int)


def fit_count(eps, mu, sd, steps, device, seed):
    x = torch.cat([(ep['z']-mu)/sd for ep in eps])
    y = torch.from_numpy(np.concatenate([ep['dec_count'] for ep in eps]).clip(0, 4)).to(device)
    model = mlp(x.size(1), 5).to(device)
    g = torch.Generator(device='cpu').manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for _ in range(steps):
        idx = torch.randint(len(x), (1024,), generator=g).to(device)
        loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


def read_counts(model, eps, mu, sd):
    with torch.no_grad():
        return [model((ep['z']-mu)/sd).argmax(-1).cpu().numpy() for ep in eps]


def first_stop(s, tau_t, m):
    above = s > tau_t
    run = np.convolve(above.astype(int), np.ones(m, int))[:len(s)]
    hits = np.flatnonzero(run >= m)
    return int(hits[0]) if len(hits) else None


def apply_count_rule(eps, scores, counts, taus):
    rows = []
    lookup = np.array([np.inf, *(np.inf if t is None else t for t in taus)])  # index by group 1..3
    for ep, s, c in zip(eps, scores, counts):
        t = first_stop(s, lookup[group_of(c)], M)
        if t is None:
            rows.append(dict(stop=None, opt=ep['final'], cons=ep['final'], peak=ep['peak'], success=ep['success'],
                             count_at_stop=None))
        else:
            rows.append(dict(stop=t, opt=int(ep['opt'][t]), cons=int(ep['cons'][t]), peak=int(ep['peak_at'][t]),
                             success=bool(ep['opt'][t] >= 4), count_at_stop=int(ep['dec_count'][t]),
                             read_count=int(c[t])))
    return rows


def accuracy(eps, counts):
    y = np.concatenate([ep['dec_count'] for ep in eps]).clip(0, 4)
    p = np.concatenate(counts)
    per = {str(k): float((p[y == k] == k).mean()) for k in range(5) if (y == k).any()}
    return dict(accuracy=float((p == y).mean()), per_count=per,
                group_accuracy=float((group_of(p) == group_of(y)).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--encoder', type=Path, required=True)
    p.add_argument('--train', type=Path, nargs='+', required=True)
    p.add_argument('--heldout', type=Path, nargs='+', required=True)
    p.add_argument('--scorer', type=Path, required=True, help='The frozen uniform-rule scorer.pt (its gain head)')
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from assignment.training.training.jepa import load_model
    device = torch.device('cuda')
    torch.manual_seed(0)
    model, _ = load_model(args.encoder, device)
    model.requires_grad_(False)
    train_eps = load(args.train, model, device, args.limit)
    held_eps = load(args.heldout, model, device, args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(encoder=str(args.encoder), uniform_scorer=str(args.scorer), uniform_scorer_sha256=sha256(args.scorer),
                  train_episodes=len(train_eps), heldout_episodes=len(held_eps), taus=TAUS, m=M)

    folds = [[e for e in train_eps if fold_of(e['scene']) == f] for f in (0, 1)]
    scores, counts = {}, {}
    for f in (0, 1):
        head = fit(folds[1-f], 'gain', args.steps, device, seed=f)
        scores[f] = score(head, folds[f])
        probe = fit_count(folds[1-f], head['mu'], head['sd'], args.steps, device, seed=10+f)
        counts[f] = read_counts(probe, folds[f], head['mu'], head['sd'])
    report['cv_count_probe'] = accuracy(folds[0]+folds[1], counts[0]+counts[1])
    print('cv count probe', json.dumps(report['cv_count_probe']), flush=True)
    cv = []
    for taus in itertools.product(TAUS, repeat=3):
        rows = (apply_count_rule(folds[0], scores[0], counts[0], taus)
                + apply_count_rule(folds[1], scores[1], counts[1], taus))
        cv.append(dict(taus=list(taus), **summarize(folds[0]+folds[1], rows)))
    cv.sort(key=lambda r: (r['d_final_cons'], -r['stops']), reverse=True)
    chosen = cv[0]
    uniform = next(r for r in cv if r['taus'] == [.2, .2, .2])
    report['cv_top10'] = cv[:10]
    report['cv_uniform_0.2'] = uniform
    report['chosen'] = chosen
    for name, r in (('uniform 0.2', uniform), ('chosen', chosen)):
        print(f'cv {name:11s} taus {r["taus"]}: final cons {r["d_final_cons"]:+.3f} opt {r["d_final_opt"]:+.3f} '
              f'peak {r["d_peak"]:+.3f} success {r["d_success"]:+.3f} stops {r["stops"]} '
              f'by count {r["stops_by_count"]} helped {r["stopped_helped_cons"]} hurt {r["stopped_hurt_cons"]}',
              flush=True)
    for r in cv[:10]:
        print(f'cv top {r["taus"]}: final cons {r["d_final_cons"]:+.4f} peak {r["d_peak"]:+.3f} stops {r["stops"]}',
              flush=True)

    # Freeze: the uniform rule's gain head plus a count probe on all training episodes.
    ck = torch.load(args.scorer, map_location='cpu', weights_only=False)
    mu, sd = ck['mu'].to(device), ck['sd'].to(device)
    probe = fit_count(train_eps, mu, sd, args.steps, device, seed=17)
    out = dict(ck, count_probe=probe.state_dict(), tau_by_count={g: t for g, t in zip(GROUPS, chosen['taus'])},
               count_groups='1: at most 1 box, 2: 2 boxes, 3: at least 3 boxes (benchmark count read from the frame)',
               uniform_scorer_sha256=report['uniform_scorer_sha256'])
    torch.save(out, args.out/'scorer.pt')
    report['frozen'] = dict(path=str(args.out/'scorer.pt'), sha256=sha256(args.out/'scorer.pt'),
                            tau_by_count=out['tau_by_count'], m=int(ck['m']))
    print('frozen', json.dumps(report['frozen']), flush=True)

    # Held-out, information only: the frozen head with both rules.
    head = dict(model=mlp(ck['din'], 1).to(device).eval(), mu=mu, sd=sd, kind='gain')
    head['model'].load_state_dict(ck['state_dict'])
    hs = score(head, held_eps)
    hc = read_counts(probe, held_eps, mu, sd)
    report['heldout_count_probe'] = accuracy(held_eps, hc)
    print('heldout count probe', json.dumps(report['heldout_count_probe']), flush=True)
    finals = [ep['final'] for ep in held_eps]
    for name, taus in (('uniform', (.2, .2, .2)), ('count', tuple(chosen['taus']))):
        rows = apply_count_rule(held_eps, hs, hc, taus)
        s = summarize(held_eps, rows)
        s['d_final_cons_ci'] = bootstrap(held_eps, [r['cons']-f for r, f in zip(rows, finals)])
        report[f'heldout_{name}'] = dict(taus=list(taus), **s)
        print(f'heldout {name:7s} (info only) taus {list(taus)}: final cons {s["d_final_cons"]:+.3f} '
              f'{s["d_final_cons_ci"]} peak {s["d_peak"]:+.3f} stops {s["stops"]} by count {s["stops_by_count"]}',
              flush=True)
    (args.out/'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
