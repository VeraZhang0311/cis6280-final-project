"""Offline screen for an early-stop rule: freeze the agent once the current frame looks worse to continue from.

Rule: at every decision (every STRIDE control steps) a scorer reads the current real frame. Once the score is above
tau for m decisions in a row, the agent sends zero actions for the rest of the episode. Actions are increments on
the joint targets, so zero actions hold the arm and hand where they are, including a box in the hand.

Data: on-policy episodes from notes/v3/wm-collapse/collect.py (frames, counts after every control step, the final
count). Without a simulator, the count after stopping at decision t is estimated two ways:

  optimistic    the benchmark count of the state at t (the tower stays as it is);
  conservative  the minimum of that count and the counts of the next 10 control steps of the real episode (a
                collapse already under way is not stopped; a collapse the next release would have caused is
                counted too, so this underestimates a correct stop).

Scorers (MLPs on the agent's encoder latent z_t, z_t - z_{t-1} and the time fraction):

  gain     regression of count_t - final (how many boxes continuing loses against stopping now);
  loss     P(final < count_t);
  drop16   P(a persistent drop of no_hand within 16 decisions), the plain collapse probe.

Selection (fixed before the held-out results): two folds by scene over the training data; for each scorer, tau and
m, the rule is applied to the fold the scorer was not trained on. The rule with the largest mean conservative final
gain is chosen (ties: fewer stops). The chosen scorer is then retrained on all training data, frozen with its tau and
m, and reported once on the held-out episodes, with every other rule listed for information.

  python notes/v3/early-stop/stop_screen.py --encoder <wm.pt> --train <dir> <dir> --heldout <dir> --out <dir>
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'wm-collapse'))
from evaluate_wm import mlp, persistent_drops  # noqa: E402

HORIZON = 1795
LOOKAHEAD = 10
GRIDS = dict(gain=[round(x, 2) for x in np.arange(0., 2.01, .1)],
             loss=[round(x, 2) for x in np.arange(.3, .961, .05)],
             drop16=[round(x, 2) for x in np.arange(.3, .961, .05)])
MS = (1, 2)


def fold_of(scene):
    return int(hashlib.sha256(f'early-stop-cv/{scene}'.encode()).hexdigest()[:8], 16) % 2


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(dirs, model, device, limit=None):
    episodes = []
    t0 = time.time()
    files = [f for d in dirs for f in sorted((Path(d)/'episodes').glob('*.npz')) if '.tmp' not in f.name][:limit]
    for i, f in enumerate(files):
        with np.load(f) as d:
            s = json.loads(str(d['summary']))
            frames = torch.from_numpy(d['frames']).to(device)
            ep = dict(scene=s['scene_seed'], sample=s['sample_seed'], success=bool(s['success']),
                      peak=int(s['max_placed']), final=int(s['final_count']), step=d['decision_step'].astype(int),
                      dec_count=d['dec_count'].astype(int), no_hand=d['dec_no_hand'].astype(int),
                      count=d['count'].astype(int))
        with torch.inference_mode(), torch.autocast('cuda', torch.bfloat16):
            z = torch.cat([model.encode(frames[j:j+256, None])[:, 0].float() for j in range(0, len(frames), 256)])
        ep['z'] = z.clone()
        n, T = len(ep['step']), len(ep['count'])
        ep['opt'] = ep['dec_count']
        ep['cons'] = np.array([min(ep['dec_count'][t], ep['count'][ep['step'][t]:min(ep['step'][t]+LOOKAHEAD, T)].min()
                                   if ep['step'][t] < T else ep['dec_count'][t]) for t in range(n)])
        ep['peak_at'] = np.array([ep['count'][:ep['step'][t]].max() if ep['step'][t] > 0 else 0 for t in range(n)])
        drops = persistent_drops(ep['no_hand'])
        ep['y'] = dict(gain=(ep['dec_count']-ep['final']).astype(np.float32),
                       loss=(ep['final'] < ep['dec_count']).astype(np.float32),
                       drop16=np.array([drops[t+1:t+17].any() for t in range(n)], np.float32))
        episodes.append(ep)
        if (i+1) % 100 == 0 or i+1 == len(files):
            print(f'loaded {i+1}/{len(files)} episodes, {time.time()-t0:.0f} s', flush=True)
    return episodes


def features(eps, mu, sd):
    out = []
    for ep in eps:
        z = (ep['z']-mu)/sd
        dz = torch.cat([torch.zeros_like(z[:1]), z[1:]-z[:-1]])
        tf = torch.from_numpy(ep['step']/HORIZON).float().to(z.device)[:, None]
        out.append(torch.cat([z, dz, tf], 1))
    return out


def fit(eps, kind, steps, device, seed):
    zt = torch.cat([ep['z'] for ep in eps])
    mu, sd = zt.mean(0), zt.std(0)+1e-6
    x = torch.cat(features(eps, mu, sd))
    y = torch.from_numpy(np.concatenate([ep['y'][kind] for ep in eps])).to(device)[:, None]
    model = mlp(x.size(1), 1).to(device)
    loss_fn = nn.functional.mse_loss if kind == 'gain' else nn.functional.binary_cross_entropy_with_logits
    g = torch.Generator(device='cpu').manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for _ in range(steps):
        idx = torch.randint(len(x), (1024,), generator=g).to(device)
        loss = loss_fn(model(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return dict(model=model.eval(), mu=mu, sd=sd, kind=kind)


def score(scorer, eps):
    with torch.no_grad():
        out = [scorer['model'](x)[:, 0] for x in features(eps, scorer['mu'], scorer['sd'])]
    if scorer['kind'] != 'gain':
        out = [o.sigmoid() for o in out]
    return [o.float().cpu().numpy() for o in out]


def first_stop(s, tau, m):
    above = s > tau
    if m > 1:
        run = np.convolve(above.astype(int), np.ones(m, int))[:len(s)]
        above = run >= m
    hits = np.flatnonzero(above)
    return int(hits[0]) if len(hits) else None


def apply_rule(eps, scores, tau, m):
    rows = []
    for ep, s in zip(eps, scores):
        t = first_stop(s, tau, m)
        if t is None:
            rows.append(dict(stop=None, opt=ep['final'], cons=ep['final'], peak=ep['peak'], success=ep['success'],
                             count_at_stop=None))
        else:
            rows.append(dict(stop=t, opt=int(ep['opt'][t]), cons=int(ep['cons'][t]), peak=int(ep['peak_at'][t]),
                             success=bool(ep['opt'][t] >= 4), success_cons=bool(ep['cons'][t] >= 4),
                             count_at_stop=int(ep['dec_count'][t])))
    return rows


def summarize(eps, rows):
    base_final = np.array([ep['final'] for ep in eps], float)
    out = dict(episodes=len(eps), stops=sum(r['stop'] is not None for r in rows),
               d_final_opt=float(np.mean([r['opt'] for r in rows])-base_final.mean()),
               d_final_cons=float(np.mean([r['cons'] for r in rows])-base_final.mean()),
               d_peak=float(np.mean([r['peak'] for r in rows])-np.mean([ep['peak'] for ep in eps])),
               d_success=float(np.mean([r['success'] for r in rows])-np.mean([ep['success'] for ep in eps])))
    stopped = [(ep, r) for ep, r in zip(eps, rows) if r['stop'] is not None]
    out['stops_by_count'] = {str(k): sum(r['count_at_stop'] == k for _, r in stopped) for k in range(5)}
    out['stopped_base_success'] = sum(ep['success'] for ep, _ in stopped)
    out['stopped_helped_cons'] = sum(r['cons'] > ep['final'] for ep, r in stopped)
    out['stopped_hurt_cons'] = sum(r['cons'] < ep['final'] for ep, r in stopped)
    return out


def bootstrap(eps, values, n=2000, seed=0):
    scenes = sorted({ep['scene'] for ep in eps})
    per = {s: [] for s in scenes}
    for ep, v in zip(eps, values):
        per[ep['scene']].append(v)
    means = np.array([np.mean(per[s]) for s in scenes])
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(len(means), size=(n, len(means)))].mean(1)
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def oracle(eps):
    opt = np.mean([max(ep['final'], ep['opt'].max()) for ep in eps])-np.mean([ep['final'] for ep in eps])
    cons = np.mean([max(ep['final'], ep['cons'].max()) for ep in eps])-np.mean([ep['final'] for ep in eps])
    return dict(d_final_opt=float(opt), d_final_cons=float(cons))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--encoder', type=Path, required=True, help='The agent WM checkpoint whose encoder reads frames')
    p.add_argument('--train', type=Path, nargs='+', required=True)
    p.add_argument('--heldout', type=Path, nargs='+', required=True)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--limit', type=int, default=None, help='Smoke test: episodes per data set')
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
    report = dict(encoder=str(args.encoder), encoder_sha256=sha256(args.encoder), train=[str(d) for d in args.train],
                  heldout=[str(d) for d in args.heldout], train_episodes=len(train_eps),
                  heldout_episodes=len(held_eps), steps=args.steps, lookahead=LOOKAHEAD)
    for name, eps in (('train', train_eps), ('heldout', held_eps)):
        report[f'{name}_base'] = dict(final=float(np.mean([e['final'] for e in eps])),
                                      peak=float(np.mean([e['peak'] for e in eps])),
                                      success=float(np.mean([e['success'] for e in eps])))
        report[f'{name}_oracle'] = oracle(eps)
    print(json.dumps({k: v for k, v in report.items() if k.endswith(('base', 'oracle'))}), flush=True)

    # Two-fold selection on the training data.
    folds = [[e for e in train_eps if fold_of(e['scene']) == f] for f in (0, 1)]
    cv = []
    cv_scores = {}
    for kind in GRIDS:
        scores = {}
        for f in (0, 1):
            scorer = fit(folds[1-f], kind, args.steps, device, seed=f)
            scores[f] = score(scorer, folds[f])
        cv_scores[kind] = scores
        for tau in GRIDS[kind]:
            for m in MS:
                rows = apply_rule(folds[0], scores[0], tau, m)+apply_rule(folds[1], scores[1], tau, m)
                s = summarize(folds[0]+folds[1], rows)
                cv.append(dict(kind=kind, tau=tau, m=m, **s))
        best = max((r for r in cv if r['kind'] == kind), key=lambda r: (r['d_final_cons'], -r['stops']))
        print(f'cv {kind:7s} best tau {best["tau"]} m {best["m"]}: final cons {best["d_final_cons"]:+.3f} '
              f'opt {best["d_final_opt"]:+.3f} peak {best["d_peak"]:+.3f} success {best["d_success"]:+.3f} '
              f'stops {best["stops"]}/{best["episodes"]}', flush=True)
    chosen = max(cv, key=lambda r: (r['d_final_cons'], -r['stops']))
    report['cv'] = cv
    report['chosen'] = chosen
    print('chosen', json.dumps(chosen), flush=True)

    # Final scorers on all training data; the chosen rule is the pre-registered held-out result.
    report['heldout'] = []
    for kind in GRIDS:
        scorer = fit(train_eps, kind, args.steps, device, seed=7)
        scores = score(scorer, held_eps)
        for tau in GRIDS[kind]:
            for m in MS:
                rows = apply_rule(held_eps, scores, tau, m)
                s = summarize(held_eps, rows)
                entry = dict(kind=kind, tau=tau, m=m, **s)
                if kind == chosen['kind'] and tau == chosen['tau'] and m == chosen['m']:
                    finals = [ep['final'] for ep in held_eps]
                    entry['d_final_cons_ci'] = bootstrap(held_eps, [r['cons']-f for r, f in zip(rows, finals)])
                    entry['d_final_opt_ci'] = bootstrap(held_eps, [r['opt']-f for r, f in zip(rows, finals)])
                    entry['d_peak_ci'] = bootstrap(held_eps, [r['peak']-ep['peak'] for r, ep in zip(rows, held_eps)])
                    entry['d_success_ci'] = bootstrap(held_eps, [float(r['success'])-float(ep['success'])
                                                                 for r, ep in zip(rows, held_eps)])
                    entry['episodes_detail'] = [dict(scene=ep['scene'], sample=ep['sample'], base_final=ep['final'],
                                                     base_peak=ep['peak'], base_success=ep['success'], **r)
                                                for ep, r in zip(held_eps, rows)]
                    report['heldout_chosen'] = {k: v for k, v in entry.items() if k != 'episodes_detail'}
                    print('heldout chosen', json.dumps(report['heldout_chosen']), flush=True)
                report['heldout'].append(entry)
        if kind == chosen['kind']:
            torch.save(dict(state_dict=scorer['model'].state_dict(), mu=scorer['mu'].cpu(), sd=scorer['sd'].cpu(),
                            kind=kind, tau=chosen['tau'], m=chosen['m'], horizon=HORIZON, encoder=str(args.encoder),
                            encoder_sha256=report['encoder_sha256'], din=int(2*scorer['mu'].numel()+1)),
                       args.out/'scorer.pt')
        best = max((r for r in report['heldout'] if r['kind'] == kind), key=lambda r: r['d_final_cons'])
        print(f'heldout {kind:7s} (info only) best tau {best["tau"]} m {best["m"]}: final cons '
              f'{best["d_final_cons"]:+.3f} opt {best["d_final_opt"]:+.3f} stops {best["stops"]}', flush=True)
    (args.out/'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
