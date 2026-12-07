"""Can a world model imagine the tower falling? Evaluate WMs on on-policy episodes from collect.py.

For each WM (name=path):
1. Encode every decision frame with the WM's encoder (bf16 autocast, like the planner).
2. Open-loop rollout like GoalActorAgent._plan: from every anchor t with a full context (frames t-C+1..t and the
   C-1 executed blocks between them), imagine 16 blocks under the blocks the agent actually executed, and compare
   with the real latents of frames t+1..t+16. Errors are relative to the WM's latent variance on these frames.
3. A count probe (MLP, real latents -> physical tower count `no_hand`, 0..4) is trained on real latents of the
   train scenes. On test scenes, it reads the expected count E along the real future and along the imagined one.
4. Drop labels. A persistent drop at decision u: no_hand[u] < no_hand[u-1] and the next decisions u..u+2 all stay
   below no_hand[u-1]. drop(t, K): a persistent drop at some u with t < u <= t+K.
   Drop score of a sequence E_0 (real, anchor), E_1..E_K: max over k of (max(E_0..E_{k-1}) - E_k).
   - imagined: E_1..E_K from imagined latents (what a planner's risk head would see);
   - real future: E_1..E_K from the real latents (upper bound for this probe);
   - anchor only: an MLP on the real anchor latent trained to predict drop(t, K) (risk of the state, not of the
     actions; it cannot rank candidates).
   AUC and recall at 10% false-positive rate, on all test anchors and on pre-release anchors (the benchmark count
   rises, i.e. a box is released onto the tower, within 4 decisions after t).

  python notes/v3/wm-collapse/evaluate_wm.py <data dir> --wm ref=<smwm-c3 model.pt> control=<wm.pt> ... \
      --actor <actor.pt> --out <report.json>
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

H = 16
KS = (4, 16)
BLOCKS = (1, 2, 4, 8, 16)


def split_of(scene, test_fraction):
    h = int(hashlib.sha256(f'wm-collapse-v1/{scene}'.encode()).hexdigest()[:8], 16)
    return 'test' if h % 1000 < round(test_fraction*1000) else 'train'


def persistent_drops(c):
    d = len(c)
    out = np.zeros(d, bool)
    for u in range(1, d):
        out[u] = c[u] < c[u-1] and c[u:min(u+3, d)].max() < c[u-1]
    return out


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score))
    sorted_scores = score[order]
    i = 0
    while i < len(score):
        j = i
        while j+1 < len(score) and sorted_scores[j+1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j+1]] = (i+j)/2+1
        i = j+1
    return float((ranks[label].sum()-n1*(n1+1)/2)/(n1*n0))


def recall_at_fpr(score, label, fpr=.1):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.sum() == 0 or (~label).sum() == 0:
        return None
    threshold = np.quantile(score[~label], 1-fpr)
    return float((score[label] > threshold).mean())


def drop_score(e0, seq):
    """e0: (N,), seq: (N, K) -> (N,) max_k (max(e0, seq[:, :k]) - seq[:, k])."""
    running = np.maximum.accumulate(np.concatenate([e0[:, None], seq], 1), axis=1)[:, :-1]
    return (running-seq).max(1)


def mlp(din, dout):
    return nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, dout))


def train(model, x, y, loss_fn, steps, device, seed=0):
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
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', type=Path)
    p.add_argument('--wm', nargs='+', required=True, help='name=path')
    p.add_argument('--actor', type=Path, required=True, help='Actor checkpoint with the action normalization')
    p.add_argument('--test-fraction', type=float, default=.3)
    p.add_argument('--probe-steps', type=int, default=3000)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from assignment.training.training.jepa import amp_dtype, load_model
    device = torch.device('cuda')
    torch.manual_seed(0)
    amp = amp_dtype()
    actor_info = torch.load(args.actor, map_location='cpu', weights_only=False)['info']
    wms = {}
    for item in args.wm:
        name, path = item.split('=', 1)
        model, info = load_model(path, device)
        model.requires_grad_(False)
        stats = []
        for key in ('action_mean', 'action_std'):
            value = np.asarray(info.get(key, actor_info[key]), np.float32)
            stats.append(np.tile(value, 125//len(value)))
        wms[name] = dict(model=model, path=path, mean=stats[0], std=stats[1], z=[], a=[])

    files = sorted((args.data/'episodes').glob('*.npz'))
    episodes = []
    t0 = time.time()
    for i, f in enumerate(files):
        with np.load(f) as d:
            summary = json.loads(str(d['summary']))
            frames = torch.from_numpy(d['frames']).to(device)
            blocks = d['blocks'].reshape(len(d['blocks']), -1)
            ep = dict(scene=summary['scene_seed'], sample=summary['sample_seed'], summary=summary,
                      no_hand=d['dec_no_hand'].astype(int), count=d['dec_count'].astype(int),
                      stack=d['dec_stack'].astype(int), touched=d['dec_touched'])
        ep['split'] = split_of(ep['scene'], args.test_fraction)
        for w in wms.values():
            with torch.inference_mode(), torch.autocast('cuda', amp):
                z = torch.cat([w['model'].encode(frames[j:j+256, None])[:, 0].float()
                               for j in range(0, len(frames), 256)])
            w['z'].append(z.clone())  # a normal tensor, so the probes can train on it
            w['a'].append(torch.from_numpy((blocks-w['mean'])/w['std']).to(device))
        episodes.append(ep)
        if (i+1) % 50 == 0:
            print(f'encoded {i+1}/{len(files)} episodes, {time.time()-t0:.0f} s', flush=True)

    for ep in episodes:
        ep['drop_at'] = persistent_drops(ep['no_hand'])
        d = len(ep['no_hand'])
        ep['label'] = {k: np.array([ep['drop_at'][t+1:t+k+1].any() for t in range(d)]) for k in KS}
        release = np.zeros(d, bool)
        release[1:] = ep['count'][1:] > ep['count'][:-1]
        ep['pre_release'] = np.array([release[t+1:t+5].any() for t in range(d)])
    n_test = sum(ep['split'] == 'test' for ep in episodes)
    if n_test == 0 or n_test == len(episodes):
        raise ValueError('Both the train and the test split need episodes')
    report = dict(data=str(args.data), episodes=len(episodes), test_episodes=n_test,
                  drop_events=int(sum(ep['drop_at'].sum() for ep in episodes)),
                  episodes_with_drop=int(sum(ep['drop_at'].any() for ep in episodes)), wms={})
    print(json.dumps({k: v for k, v in report.items() if k != 'wms'}), flush=True)

    for name, w in wms.items():
        model, ctx = w['model'], w['model'].cfg.context
        allz = torch.cat(w['z'])
        latent_var = float(allz.var(0).mean())
        train_idx = [i for i, ep in enumerate(episodes) if ep['split'] == 'train']
        zt = torch.cat([w['z'][i] for i in train_idx])
        mu, sd = zt.mean(0), zt.std(0)+1e-6
        norm = lambda z: (z-mu)/sd

        # Count probe on real latents of train scenes.
        yt = torch.from_numpy(np.concatenate([episodes[i]['no_hand'] for i in train_idx]).clip(0, 4)).to(device)
        probe = train(mlp(zt.size(1), 5).to(device), norm(zt), yt, nn.functional.cross_entropy,
                      args.probe_steps, device)
        values = torch.arange(5, device=device, dtype=torch.float32)

        def expected(z):
            with torch.no_grad():
                return (probe(norm(z.float())).softmax(-1)*values).sum(-1)

        # Anchor-only drop classifiers (real anchor latent -> drop(t, K)), anchors with a full 16-block future.
        anchor_models = {}
        for k in KS:
            xs, ys = [], []
            for i in train_idx:
                d = len(episodes[i]['no_hand'])
                xs.append(w['z'][i][ctx-1:d-H])
                ys.append(episodes[i]['label'][k][ctx-1:d-H])
            y = torch.from_numpy(np.concatenate(ys).astype(np.float32)).to(device)
            pos = float(y.mean())
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1-pos)/max(pos, 1e-6), device=device))
            anchor_models[k] = train(mlp(zt.size(1), 1).to(device), norm(torch.cat(xs)), y[:, None], loss_fn,
                                     args.probe_steps, device, seed=k)

        errors = {key: [] for key in ('all', 'drop16', 'no_drop16', 'pre_release')}
        rows = {key: [] for key in ('label4', 'label16', 'pre_release', 'imag4', 'imag16', 'real4', 'real16',
                                    'anchor4', 'anchor16', 'e0', 'imag_min16', 'real_min16')}
        probe_acc = []
        for i, ep in enumerate(episodes):
            z, a = w['z'][i], w['a'][i]
            d = len(z)
            idx = torch.arange(ctx-1, d-H, device=device)
            if len(idx) == 0:
                continue
            emb = z[idx[:, None]+torch.arange(-ctx+1, 1, device=device)]
            acts = a[idx[:, None]+torch.arange(-ctx+1, H, device=device)]
            with torch.inference_mode(), torch.autocast('cuda', amp):
                imagined = model.rollout(emb, model.action_encoder(acts), H).float()
            real = z[idx[:, None]+torch.arange(1, H+1, device=device)]
            err = ((imagined-real).square().mean(-1)/latent_var).cpu().numpy()
            anchors = idx.cpu().numpy()
            masks = dict(all=np.ones(len(anchors), bool), drop16=ep['label'][16][anchors],
                         no_drop16=~ep['label'][16][anchors], pre_release=ep['pre_release'][anchors])
            for key, m in masks.items():
                errors[key].append(err[m])
            if ep['split'] != 'test':
                continue
            with torch.no_grad():
                pred = probe(norm(z)).argmax(-1).cpu().numpy()
            probe_acc.append(np.stack([np.clip(ep['no_hand'], 0, 4), pred], 1))
            e0 = expected(z[idx]).cpu().numpy()
            ei = expected(imagined.reshape(-1, imagined.size(-1))).view(len(idx), H).cpu().numpy()
            er = expected(real.reshape(-1, real.size(-1))).view(len(idx), H).cpu().numpy()
            for k in KS:
                rows[f'label{k}'].append(ep['label'][k][anchors])
                rows[f'imag{k}'].append(drop_score(e0, ei[:, :k]))
                rows[f'real{k}'].append(drop_score(e0, er[:, :k]))
                with torch.no_grad():
                    rows[f'anchor{k}'].append(anchor_models[k](norm(z[idx]))[:, 0].float().cpu().numpy())
            rows['pre_release'].append(ep['pre_release'][anchors])
            rows['e0'].append(e0)
            rows['imag_min16'].append(ei.min(1))
            rows['real_min16'].append(er.min(1))
        rows = {k: np.concatenate(v) for k, v in rows.items()}
        errors = {k: np.concatenate(v) for k, v in errors.items()}
        acc = np.concatenate(probe_acc)
        per_class = {str(c): float((acc[acc[:, 0] == c, 1] == c).mean()) for c in range(5) if (acc[:, 0] == c).any()}
        result = dict(path=w['path'], latent_var=latent_var,
                      rollout_error={key: {str(b): float(v[:, b-1].mean()) for b in BLOCKS} | dict(n=len(v))
                                     for key, v in errors.items()},
                      probe=dict(accuracy=float((acc[:, 0] == acc[:, 1]).mean()), per_class=per_class,
                                 balanced=float(np.mean(list(per_class.values())))),
                      detection={})
        for subset in ('all', 'pre_release'):
            m = np.ones(len(rows['label16']), bool) if subset == 'all' else rows['pre_release']
            for k in KS:
                label = rows[f'label{k}'][m]
                result['detection'][f'{subset}/K{k}'] = dict(
                    anchors=int(m.sum()), positives=int(label.sum()),
                    **{f'{src}_auc': auc(rows[f'{src}{k}'][m], label) for src in ('imag', 'real', 'anchor')},
                    **{f'{src}_recall_at_fpr10': recall_at_fpr(rows[f'{src}{k}'][m], label)
                       for src in ('imag', 'real', 'anchor')})
        label = rows['label16']
        result['expected_count_fall_16'] = {
            group: dict(imagined=float((rows['e0']-rows['imag_min16'])[m].mean()),
                        real=float((rows['e0']-rows['real_min16'])[m].mean()))
            for group, m in (('drop', label), ('no_drop', ~label))}
        report['wms'][name] = result
        print(f'== {name}: latent var {latent_var:.4f}', flush=True)
        for key, v in result['rollout_error'].items():
            print(f'   rollout error {key:12s} n={v["n"]:6d} ' + ' '.join(f'{b}:{v[str(b)]:.4f}' for b in BLOCKS))
        print(f'   probe accuracy {result["probe"]["accuracy"]:.3f} balanced {result["probe"]["balanced"]:.3f} '
              f'per class {per_class}')
        for key, v in result['detection'].items():
            print(f'   {key:16s} anchors {v["anchors"]:6d} pos {v["positives"]:5d} | AUC imag '
                  f'{v["imag_auc"]} real {v["real_auc"]} anchor {v["anchor_auc"]} | recall@10%FPR imag '
                  f'{v["imag_recall_at_fpr10"]} real {v["real_recall_at_fpr10"]} anchor {v["anchor_recall_at_fpr10"]}')
        print(f'   expected count fall within 16 blocks {result["expected_count_fall_16"]}', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
