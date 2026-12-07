"""Training check for the `gain` head of stop_screen.py: loss curves, step budget and calibration.

Nothing here changes the frozen scorer. On the training episodes only (the two scene folds of stop_screen.py):

1. The frozen recipe (2,000 steps, cosine) with the training loss (mean of the last 100 batches) and the
   out-of-fold loss logged every 100 steps.
2. The same recipe with other step budgets (each a full cosine schedule): out-of-fold loss and the out-of-fold
   stop rule (tau 0.2, m 2).
3. Calibration of the out-of-fold predictions of the 2,000-step heads: mean real gain per predicted-gain bin.

Then, for information, the frozen scorer.pt on the held-out episodes: loss, R^2 and calibration.

  python notes/v3/early-stop/check_head.py --encoder <wm.pt> --train <dir> <dir> --heldout <dir> \
      --scorer <scorer.pt> --out <report.json>
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'wm-collapse'))
from evaluate_wm import mlp  # noqa: E402
from stop_screen import apply_rule, features, fold_of, load, summarize  # noqa: E402

BUDGETS = (250, 500, 1000, 2000, 4000, 8000)
BINS = (-9, -1, -.5, -.2, 0, .2, .5, 1, 9)


def tensors(eps, mu, sd, device):
    x = torch.cat(features(eps, mu, sd))
    y = torch.from_numpy(np.concatenate([ep['y']['gain'] for ep in eps])).to(device)[:, None]
    return x, y


def fit(train, val, steps, device, seed, log_every=None):
    zt = torch.cat([ep['z'] for ep in train])
    mu, sd = zt.mean(0), zt.std(0)+1e-6
    x, y = tensors(train, mu, sd, device)
    xv, yv = tensors(val, mu, sd, device)
    model = mlp(x.size(1), 1).to(device)
    g = torch.Generator(device='cpu').manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    curve, recent = [], []
    for step in range(1, steps+1):
        model.train()
        idx = torch.randint(len(x), (1024,), generator=g).to(device)
        loss = torch.nn.functional.mse_loss(model(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        recent = (recent+[float(loss)])[-100:]
        if log_every and (step % log_every == 0 or step == 1):
            model.eval()
            with torch.no_grad():
                val_loss = float(torch.nn.functional.mse_loss(model(xv), yv))
            curve.append(dict(step=step, train=float(np.mean(recent)), val=val_loss))
    model.eval()
    with torch.no_grad():
        full_train = float(torch.nn.functional.mse_loss(model(x), y))
        pred = model(xv)[:, 0]
        val_loss = float(torch.nn.functional.mse_loss(pred[:, None], yv))
    scores, i = [], 0
    p = pred.float().cpu().numpy()
    for ep in val:
        scores.append(p[i:i+len(ep['step'])])
        i += len(ep['step'])
    return dict(train_loss=full_train, val_loss=val_loss, curve=curve, scores=scores,
                y=yv[:, 0].cpu().numpy(), pred=p)


def calibration(pred, y):
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (pred > lo) & (pred <= hi)
        if m.any():
            out.append(dict(bin=[lo, hi], n=int(m.sum()), mean_pred=float(pred[m].mean()), mean_gain=float(y[m].mean()),
                            share_positive=float((y[m] > 0).mean())))
    return out


def stats(pred, y):
    base = float(((y-y.mean())**2).mean())
    mse = float(((pred-y)**2).mean())
    return dict(mse=mse, const_mse=base, r2=1-mse/base)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--encoder', type=Path, required=True)
    p.add_argument('--train', type=Path, nargs='+', required=True)
    p.add_argument('--heldout', type=Path, nargs='+', required=True)
    p.add_argument('--scorer', type=Path, required=True)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from assignment.training.training.jepa import load_model
    device = torch.device('cuda')
    model, _ = load_model(args.encoder, device)
    model.requires_grad_(False)
    train_eps = load(args.train, model, device, args.limit)
    folds = [[e for e in train_eps if fold_of(e['scene']) == f] for f in (0, 1)]
    report = dict(train_episodes=len(train_eps), budgets={})

    # 1 and 3: the frozen recipe with curves; calibration of its out-of-fold predictions.
    runs = [fit(folds[1-f], folds[f], 2000, device, seed=f, log_every=100) for f in (0, 1)]
    report['curves'] = [r['curve'] for r in runs]
    pred = np.concatenate([r['pred'] for r in runs])
    y = np.concatenate([r['y'] for r in runs])
    report['oof_2000'] = stats(pred, y)
    report['oof_2000_calibration'] = calibration(pred, y)
    for f, r in enumerate(runs):
        c = r['curve']
        print(f'fold {f} curve: ' + ' '.join(f'{e["step"]}:{e["train"]:.3f}/{e["val"]:.3f}' for e in c[::2]+[c[-1]]),
              flush=True)
    print('oof 2000', json.dumps(report['oof_2000']), flush=True)
    for row in report['oof_2000_calibration']:
        print('calibration', json.dumps(row), flush=True)

    # 2: step budgets.
    for steps in BUDGETS:
        rs = runs if steps == 2000 else [fit(folds[1-f], folds[f], steps, device, seed=f) for f in (0, 1)]
        rows = apply_rule(folds[0], rs[0]['scores'], .2, 2)+apply_rule(folds[1], rs[1]['scores'], .2, 2)
        s = summarize(folds[0]+folds[1], rows)
        entry = dict(train_loss=float(np.mean([r['train_loss'] for r in rs])),
                     val_loss=float(np.mean([r['val_loss'] for r in rs])),
                     **{k: s[k] for k in ('d_final_cons', 'd_final_opt', 'd_peak', 'stops')})
        report['budgets'][steps] = entry
        print(f'budget {steps:5d}: train {entry["train_loss"]:.4f} val {entry["val_loss"]:.4f} | tau .2 m 2: '
              f'final cons {entry["d_final_cons"]:+.3f} peak {entry["d_peak"]:+.3f} stops {entry["stops"]}', flush=True)

    # The frozen scorer on the held-out episodes, for information.
    held = load(args.heldout, model, device, args.limit)
    ck = torch.load(args.scorer, map_location='cpu', weights_only=False)
    head = mlp(ck['din'], 1).to(device).eval()
    head.load_state_dict(ck['state_dict'])
    x, yh = tensors(held, ck['mu'].to(device), ck['sd'].to(device), device)
    with torch.no_grad():
        ph = head(x)[:, 0].float().cpu().numpy()
    yh = yh[:, 0].cpu().numpy()
    report['heldout_frozen'] = stats(ph, yh)
    report['heldout_frozen_calibration'] = calibration(ph, yh)
    print('heldout frozen', json.dumps(report['heldout_frozen']), flush=True)
    for row in report['heldout_frozen_calibration']:
        print('heldout calibration', json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
