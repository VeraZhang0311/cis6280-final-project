"""Finetune a WM's predictor on on-policy trajectories that contain collapses (notes/v3/wm-collapse).

Same recipe as Stage 4 (assignment/training/training/finetune_onpolicy.py), but different data:

- Trainable: only `predictor.`, `pred_proj.` and `action_encoder.`. BatchNorm stays in eval mode. The encoder and
  projector stay frozen, so the latent space, the actors and the subgoal latents stay compatible.
- Loss: 16-block open-loop rollout MSE, backpropagated through all steps.
- Optimizer: AdamW, weight decay 1e-3, warmup + cosine schedule.
- Data: the executed trajectories of collect.py episodes. Every decision with a full context is an anchor, exactly
  like the planner's imagination: 3 context frames, the 2 executed blocks between them, then the next 16 executed
  blocks; the targets are the real latents of the next 16 frames.
- Oversampling: anchors whose next 16 decisions contain a persistent drop of `no_hand` (evaluate_wm.persistent_drops)
  make up --drop-fraction of each batch.

Validation: the scenes whose hash falls below --val-fraction are left out of training. Every --eval-every steps the
mean rollout MSE over the 16 blocks is measured on validation anchors, both on all anchors and on drop windows.
The objective is the training mixture: (1 - f) * all + f * drop. model.pt holds the best objective (step 0 included)
and latest.pt the last evaluation.

  python notes/v3/wm-collapse/finetune_wm.py --init <wm.pt> --actor <actor.pt> \
      --data <collect.py out dir> ... --out <dir>
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.training.finetune_onpolicy import freeze_for_training, rollout
from assignment.training.training.jepa import amp_dtype, load_model, save_model
from evaluate_wm import H, persistent_drops


def is_val(scene, fraction):
    h = int(hashlib.sha256(f'wm-collapse-ft-val/{scene}'.encode()).hexdigest()[:8], 16)
    return h % 1000 < round(fraction*1000)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(dirs, model, mean, std, val_fraction, device, max_episodes=None):
    """Encode every episode once. Returns latents Z (N, D), actions A (N, 125) and anchor indices per split."""
    files = sorted(f for d in dirs for f in (d/'episodes').glob('*.npz') if '.tmp' not in f.name)
    files = files[:max_episodes] if max_episodes else files
    ctx, amp = model.cfg.context, amp_dtype()
    zs, acts, offset = [], [], 0
    split = {s: dict(anchors=[], drop=[], episodes=0, drop_events=0) for s in ('train', 'val')}
    t0 = time.time()
    for i, f in enumerate(files):
        with np.load(f) as d:
            summary = json.loads(str(d['summary']))
            frames = torch.from_numpy(d['frames']).to(device)
            blocks = d['blocks'].reshape(len(d['blocks']), -1)
            no_hand = d['dec_no_hand'].astype(int)
        with torch.no_grad(), torch.autocast('cuda', amp):
            z = torch.cat([model.encode(frames[j:j+256, None])[:, 0].float() for j in range(0, len(frames), 256)])
        zs.append(z)
        acts.append(torch.from_numpy((blocks-mean)/std).float().to(device))
        n = len(z)
        drop_at = persistent_drops(no_hand)
        t = np.arange(ctx-1, n-H)
        s = split['val' if is_val(summary['scene_seed'], val_fraction) else 'train']
        s['episodes'] += 1
        s['drop_events'] += int(drop_at.sum())
        s['anchors'].append(offset+t)
        s['drop'].append(np.array([drop_at[u+1:u+H+1].any() for u in t], bool))
        offset += n
        if (i+1) % 100 == 0:
            print(f'encoded {i+1}/{len(files)} episodes, {time.time()-t0:.0f} s', flush=True)
    for s in split.values():
        anchors = np.concatenate(s['anchors']) if s['anchors'] else np.zeros(0, int)
        drop = np.concatenate(s['drop']) if s['drop'] else np.zeros(0, bool)
        s['anchors'] = torch.from_numpy(anchors).to(device)
        s['drop'] = torch.from_numpy(anchors[drop]).to(device)
    return torch.cat(zs), torch.cat(acts), split, len(files)


def batch(Z, A, g, ctx):
    """Context, action and target windows for global anchor indices g."""
    return (Z[g[:, None]+torch.arange(-ctx+1, 1, device=g.device)],
            A[g[:, None]+torch.arange(-ctx+1, H, device=g.device)],
            Z[g[:, None]+torch.arange(1, H+1, device=g.device)])


@torch.no_grad()
def errors(model, Z, A, anchors, chunk=1024):
    """Per-block rollout MSE (n, H) for the given anchors."""
    model.eval()
    out = []
    for i in range(0, len(anchors), chunk):
        ctx, acts, tgt = batch(Z, A, anchors[i:i+chunk], model.cfg.context)
        out.append((rollout(model, ctx, acts, H) - tgt).square().mean(-1))
    return torch.cat(out)


def evaluate(model, Z, A, val, latent_var, drop_fraction):
    row = {}
    for key in ('all', 'drop'):
        err = errors(model, Z, A, val[key])
        row[key] = dict(mean=float(err.mean()), **{f'rel{b}': round(float(err[:, b-1].mean())/latent_var, 5)
                                                   for b in (1, 4, 16)})
    row['objective'] = (1-drop_fraction)*row['all']['mean']+drop_fraction*row['drop']['mean']
    freeze_for_training(model)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='World model to start from')
    p.add_argument('--actor', type=Path, required=True, help='Actor checkpoint; its action stats are the fallback')
    p.add_argument('--data', type=Path, nargs='+', required=True, help='collect.py output directories')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--drop-fraction', type=float, default=.25)
    p.add_argument('--val-fraction', type=float, default=.1)
    p.add_argument('--val-anchors', type=int, default=16384, help='Fixed random subset of the validation anchors')
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--max-episodes', type=int, default=None, help='Smoke tests: use only the first N episodes')
    args = p.parse_args()
    device = 'cuda'
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    model, info = load_model(args.init, device)
    actor_info = torch.load(args.actor, map_location='cpu', weights_only=False)['info']
    stats = []
    for key in ('action_mean', 'action_std'):
        value = np.asarray(info.get(key, actor_info[key]), np.float32)
        stats.append(np.tile(value, 125//len(value)))
    Z, A, split, n_files = load(args.data, model, stats[0], stats[1], args.val_fraction, device, args.max_episodes)
    train, val = split['train'], split['val']
    if len(train['drop']) == 0 or len(val['drop']) == 0:
        raise ValueError(f"Both splits need drop windows: train {len(train['drop'])}, val {len(val['drop'])}")
    gen = torch.Generator(device).manual_seed(0)
    if len(val['anchors']) > args.val_anchors:
        pick = torch.randperm(len(val['anchors']), generator=gen, device=device)[:args.val_anchors]
        val['all'] = val['anchors'][pick.sort().values]
    else:
        val['all'] = val['anchors']
    latent_var = float(Z.var(0).mean())
    data = dict(episodes=n_files, latent_var=latent_var,
                **{f'{name}_{k}': (len(s[k]) if k in ('anchors', 'drop') else s[k])
                   for name, s in split.items() for k in ('episodes', 'drop_events', 'anchors', 'drop')},
                val_eval_anchors=len(val['all']))
    print(json.dumps(data), flush=True)

    freeze_for_training(model)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/args.warmup)*0.5*(
        1+math.cos(math.pi*min(1., s/args.steps))))
    meta = dict(info, wm_collapse_finetune=dict(init=str(args.init), init_sha256=sha256(args.init),
                                                data=[str(d) for d in args.data], args={
                                                    k: str(v) for k, v in vars(args).items()}, **data))
    log = open(args.out/'train-log.jsonl', 'a')
    row = dict(step=0, data=data, eval=evaluate(model, Z, A, val, latent_var, args.drop_fraction))
    print(json.dumps(row), flush=True)
    log.write(json.dumps(row)+'\n')
    best = row['eval']['objective']
    save_model(args.out/'model.pt', model, dict(meta, step=0))
    n_drop = round(args.batch*args.drop_fraction)
    ctx_len = model.cfg.context
    t0, sums = time.time(), {}
    for step in range(1, args.steps+1):
        g = torch.cat([train['anchors'][torch.randint(len(train['anchors']), (args.batch-n_drop,), device=device,
                                                      generator=gen)],
                       train['drop'][torch.randint(len(train['drop']), (n_drop,), device=device, generator=gen)]])
        ctx, acts, tgt = batch(Z, A, g, ctx_len)
        per = (rollout(model, ctx, acts, H, grad=True)-tgt).square().mean(-1)
        loss = per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        opt.step()
        sched.step()
        for key, v in (('loss', loss.item()), ('loss_drop', per[-n_drop:].mean().item()),
                       ('h16', per[:, -1].mean().item()), ('grad', grad)):
            sums[key] = sums.get(key, 0.)+v
        if step % 200 == 0:
            row = dict(step=step, lr=sched.get_last_lr()[0], sec_per_step=round((time.time()-t0)/200, 3),
                       **{k: v/200 for k, v in sums.items()})
            t0, sums = time.time(), {}
            if step % args.eval_every == 0 or step == args.steps:
                row['eval'] = evaluate(model, Z, A, val, latent_var, args.drop_fraction)
                save_model(args.out/'latest.pt', model, dict(meta, step=step))
                if row['eval']['objective'] < best:
                    best = row['eval']['objective']
                    save_model(args.out/'model.pt', model, dict(meta, step=step))
                    row['saved'] = True
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()


if __name__ == '__main__':
    main()
