"""Joint finetuning of the SMWM encoder, the world model and the v3-FH actor, with an optional goal-intent loss.

Start: the smwm-c3 world model (ViT encoder, projector, predictor, action encoder, inverse head) and the
v3-FH actor (best.pt). Data: the v3 actor data (low-noise teacher episodes that placed all four boxes),
read as pixels from the compact frame memmap written by data/extract_frames.py.

Each sample is a v3 anchor a with a future goal K uniform in 1..R (the v3 recipe). 5+H frames are encoded
with gradients: a-3, a-2, a-1 (the actor's frame history), a, a+1..a+H and the goal a+K. Slots before the
episode start repeat its first frame and are masked; future slots after the last pre-stop frame repeat it and
are masked. Losses, all on the live encoder:

    actor    v3-FH flow-matching loss on normalized latents (the frozen smwm-c3 train statistics)
    pred     H-step open-loop autoregressive rollout MSE from the full context a-2..a with the executed blocks
             (the stage-4 objective of smwm-c3, which was finetuned on 16-step rollouts from full contexts;
             the predictor's partial-context positions are not trained, as in stage 4 and in planning)
    inverse  SMWM inverse dynamics MSE on the pairs of a-2..a+1
    intent   goal intent: Gaussian NLL of the normalized block a_t under q(a_t | z_t, z_{t+K}),
             a diagonal Gaussian from an MLP shaped like the inverse head (2D -> 256 -> 256 -> 2x125)

    loss = actor + pred + inverse_weight * inverse + intent_weight * intent

With intent_weight = 0 (the control arm), the intent head still trains on detached latents (weight 1, head
gradients only), so both arms report the same intent metric and differ only in what shapes the encoder.
pred and inverse use samples with a-2 inside the episode. The actor keeps its normalization fixed.

    python -m assignment.training.training.joint_finetune --cache <derived cache> --latents <latents-smwm-c3> \
        --frames <v3-frames> --wm smwm-c3/model.pt --actor v3fh-s0/best.pt --out <dir> --intent-weight 1
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from assignment.training.training.distill_policy import (
    FrameHistoryGoalPolicy, INITS, SuccessHistoryData, load_v3_policy, save_v3_policy,
)
from assignment.training.training.goal_policy import HORIZON
from assignment.training.training.jepa import amp_dtype, load_model, save_model
from assignment.training.training.train_goal_policy import code_identity, precision, sha256

STRIDE = 5
PAST, CURRENT, GOAL = slice(0, 3), 3, -1     # slots: a-3, a-2, a-1, a, a+1..a+H, a+K
CONTEXT = slice(1, 4)                        # a-2, a-1, a: the predictor's full context
INVERSE = slice(1, 5)                        # a-2..a+1: the three SMWM inverse-dynamics pairs
FUTURE = 4                                   # first rollout target slot (a+1)
LOGVAR = (-7., 3.)                # clamp of the intent head's log-variance (normalized action units)
HORIZONS = (1, 2, 4, 8, 16)
NEGATIVES = 7
GROUPS = ('encoder', 'world_model', 'intent', 'actor')


class IntentHead(nn.Module):
    """q(a_t | z_t, z_goal): diagonal Gaussian over the normalized action block, shaped like the inverse head."""

    def __init__(self, dim, action_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2*dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 2*action_dim))

    def forward(self, z, goal):
        mean, logvar = self.net(torch.cat([z, goal], -1)).float().chunk(2, -1)
        return mean, logvar.clamp(*LOGVAR)


def gaussian_nll(mean, logvar, target, beta=0.):
    """Per-sample NLL in nats per action dimension (constant included). beta > 0 is the beta-NLL objective
    (Seitzer et al. 2022): each dimension is weighted by stop-grad(sigma^(2 beta)), so the gradients no longer
    grow as 1/sigma^2 when the head becomes confident; beta = 0 is the plain NLL."""
    nll = .5*(logvar+(target.float()-mean).square()*torch.exp(-logvar)+math.log(2*math.pi))
    if beta:
        nll = nll*torch.exp(beta*logvar.detach())
    return nll.mean(-1)


class Joint(nn.Module):
    def __init__(self, wm, actor, intent):
        super().__init__()
        self.wm, self.actor, self.intent = wm, actor, intent

    def train(self, mode=True):
        """BatchNorm layers (projector, pred_proj) always use the smwm-c3 running statistics, so the actor and the
        world model train on the same latents they see when deployed; their affine parameters still train."""
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self


def parameter_groups(model):
    """Disjoint optimizer groups; every trainable parameter belongs to exactly one."""
    groups = {name: [] for name in GROUPS}
    for name, p in model.named_parameters():
        if name.startswith(('wm.encoder.', 'wm.projector.')):
            groups['encoder'].append((name, p))
        elif name.startswith(('wm.predictor.', 'wm.pred_proj.', 'wm.action_encoder.', 'wm.inverse.')):
            groups['world_model'].append((name, p))
        elif name.startswith('intent.'):
            groups['intent'].append((name, p))
        elif name.startswith('actor.'):
            groups['actor'].append((name, p))
        else:
            raise ValueError(f'Parameter outside the joint groups: {name}')
    return groups


def optimizer_for(model, args, device):
    lr = dict(encoder=args.lr_encoder, world_model=args.lr_wm, intent=args.lr_intent, actor=args.lr_actor)
    params = []
    for group, named in parameter_groups(model).items():
        if group == 'actor':
            # The v3 actor recipe: betas (.9, .95), no decay on parameters with ndim < 2.
            decay = [p for _, p in named if p.ndim >= 2]
            other = [p for _, p in named if p.ndim < 2]
            params += [dict(params=decay, lr=lr[group], weight_decay=args.wd_actor, betas=(.9, .95), name=group),
                       dict(params=other, lr=lr[group], weight_decay=0., betas=(.9, .95), name=group)]
        else:
            # The SMWM recipe: default betas, decay on every parameter.
            params.append(dict(params=[p for _, p in named], lr=lr[group], weight_decay=args.wd_wm,
                               betas=(.9, .999), name=group))
    return torch.optim.AdamW(params, fused=device.type == 'cuda')


class JointData:
    """v3 anchors of one split with pixel frames; anchors and R are checked against SuccessHistoryData."""

    def __init__(self, cache, latents, frames, split):
        cache, latents, frames = Path(cache), Path(latents), Path(frames)
        if not (frames/'COMPLETE').is_file():
            raise ValueError(f'Frame extraction is not complete: {frames}')
        meta = json.loads((frames/'frames.json').read_text())
        reference = SuccessHistoryData(cache, latents, split, actions=FrameHistoryGoalPolicy.ACTIONS,
                                       frames=FrameHistoryGoalPolicy.FRAMES)
        self.z_mean, self.z_std = reference.z_mean, reference.z_std
        self.a_mean, self.a_std = reference.a_mean, reference.a_std
        self.actions = reference.actions
        self.n_actions, self.n_frames = reference.n_actions, reference.n_frames
        anchors, start, shift, remaining, episodes = [], [], [], [], []
        for row in meta['episodes']:
            if row['split'] != split:
                continue
            n = row['count']-1
            anchors.append(row['derived_start']+np.arange(n))
            start.append(np.full(n, row['derived_start']))
            shift.append(np.full(n, row['compact_start']-row['derived_start']))
            remaining.append(np.minimum(HORIZON, n-np.arange(n)))
            episodes.append(row['episode_id'])
        self.anchors, self.start = np.concatenate(anchors), np.concatenate(start)
        self.shift, self.remaining = np.concatenate(shift), np.concatenate(remaining)
        if (not np.array_equal(self.anchors, reference.anchors) or not np.array_equal(self.remaining, reference.remaining)
                or episodes != [e['episode_id'] for e in reference.episodes]):
            raise ValueError('Frame layout disagrees with the v3 actor anchors')
        self.episodes = len(episodes)
        self.frames = np.memmap(frames/'frames.u8', np.uint8, 'r', shape=(meta['frames'], *meta['frame_shape']))

    def positions(self, anchors):
        pos = np.searchsorted(self.anchors, anchors)
        if (pos >= len(self.anchors)).any() or not np.array_equal(self.anchors[pos], anchors):
            raise ValueError('Anchor is outside the eligible split')
        return pos

    def draw(self, rng, batch):
        """Uniform anchors, K uniform in 1..R."""
        pos = rng.integers(len(self.anchors), size=batch)
        return self.anchors[pos], 1+rng.integers(0, self.remaining[pos])

    def pixels(self, frame_index, start, shift):
        """uint8 frames for derived indices (any shape); indices before the episode start repeat its first frame."""
        compact = np.maximum(frame_index, start)+shift
        unique, inverse = np.unique(compact.ravel(), return_inverse=True)
        return self.frames[unique][inverse].reshape(*frame_index.shape, *self.frames.shape[1:])

    def blocks(self, index, valid):
        out = np.zeros((*index.shape, len(self.a_mean)), np.float32)
        out[valid] = (self.actions[index[valid]]-self.a_mean)/self.a_std
        return out

    def load(self, anchors, offsets, steps=1):
        """Frames a-3..a, a+1..a+steps (capped at a+R, masked beyond) and a+K; WM blocks a-2..a+steps-1."""
        anchors, offsets = np.asarray(anchors), np.asarray(offsets)
        pos = self.positions(anchors)
        start, shift, r = self.start[pos], self.shift[pos], self.remaining[pos]
        if (offsets < 1).any() or (offsets > r).any() or not 1 <= steps <= HORIZON:
            raise ValueError('Goal offset outside 1..R or rollout steps outside 1..16')
        ahead = np.arange(1, steps+1)[None]
        future = anchors[:, None]+np.minimum(ahead, r[:, None])
        index = np.concatenate([anchors[:, None]-3+np.arange(4), future, (anchors+offsets)[:, None]], 1)
        history = anchors[:, None]-self.n_actions+np.arange(self.n_actions)
        history_valid = history >= start[:, None]
        wm_index = anchors[:, None]-2+np.arange(steps+2)
        wm_blocks = (wm_index >= start[:, None]) & (wm_index < (anchors+r)[:, None])
        chunk = anchors[:, None]+np.arange(HORIZON)
        mask = np.arange(HORIZON)[None] < r[:, None]
        out = dict(frames=self.pixels(index, start[:, None], shift[:, None]),
                   frames_valid=(index[:, PAST] >= start[:, None]),
                   history=self.blocks(history, history_valid), history_valid=history_valid,
                   wm_actions=self.blocks(wm_index, wm_blocks), wm_valid=anchors-2 >= start,
                   future_valid=ahead <= r[:, None], chunk=self.blocks(chunk, mask), mask=mask)
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}

    def rollout_windows(self, rng, count):
        """Val windows with a-2 inside the episode and R = 16: frames a-2..a+16 and blocks a-2..a+15."""
        ok = np.nonzero((self.anchors-2 >= self.start) & (self.remaining == HORIZON))[0]
        pos = np.sort(rng.choice(ok, size=count, replace=False))
        anchors = self.anchors[pos]
        index = anchors[:, None]-2+np.arange(HORIZON+3)
        blocks = anchors[:, None]-2+np.arange(HORIZON+2)
        return dict(frames=torch.from_numpy(self.pixels(index, self.start[pos, None], self.shift[pos, None])),
                    actions=torch.from_numpy(self.blocks(blocks, np.ones(blocks.shape, bool))))


class StepBatches(torch.utils.data.Dataset):
    """Item s is the training batch of optimizer step s, drawn from rng([seed, s]): restarts reproduce it."""

    def __init__(self, args, batch, seed, steps):
        self.args, self.batch, self.seed, self.steps, self.data = args, batch, seed, steps, None

    def __len__(self):
        return 1 << 40

    def __getitem__(self, step):
        if self.data is None:
            self.data = JointData(*self.args)
        rng = np.random.default_rng([self.seed, step])
        anchors, offsets = self.data.draw(rng, self.batch)
        batch = self.data.load(anchors, offsets, self.steps)
        batch['offsets'] = torch.from_numpy(offsets)
        return batch


def encode(wm, frames):
    """uint8 (B, T, H, W, 3) -> raw latents (B, T, D) through the live encoder and projector."""
    return wm.encode(frames)


def losses(model, b, z_mean, z_std, intent_grad, generator, beta=0.):
    """Per-sample losses (actor: masked block mean of this microbatch; pred: per rollout step) on the device."""
    z = encode(model.wm, b['frames'])
    zn = (z.float()-z_mean)/z_std
    actor = model.actor.loss(zn[:, CURRENT][:, None], zn[:, GOAL][:, None], b['history'], b['history_valid'],
                             b['chunk'], b['mask'], generator, frames=zn[:, PAST], frames_valid=b['frames_valid'])
    steps = b['future_valid'].shape[1]
    pred = rollout(model.wm, z[:, CONTEXT], b['wm_actions'], steps)
    pred = (pred-z[:, FUTURE:FUTURE+steps].float()).square().mean(-1)
    w = z[:, INVERSE]
    inverse = model.wm.inverse(torch.cat([w[:, :-1], w[:, 1:]], -1)).float()
    inverse = (inverse-b['wm_actions'][:, :3].float()).square().mean((-1, -2))
    current, goal = z[:, CURRENT], z[:, GOAL]
    if not intent_grad:
        current, goal = current.detach(), goal.detach()
    mean, logvar = model.intent(current, goal)
    target = b['chunk'][:, 0]
    return dict(actor=actor, pred=pred, inverse=inverse, intent=gaussian_nll(mean, logvar, target),
                intent_objective=gaussian_nll(mean, logvar, target, beta) if beta else None,
                intent_mse=(mean.detach()-target.float()).square().mean(-1), z=z)


def rollout(wm, context, actions, steps):
    """Differentiable autoregressive rollout (StackJEPA.rollout with gradients). context (B, 3, D) real latents,
    actions (B, steps+2, A) normalized blocks of the context frames and the rollout -> (B, steps, D) float."""
    act_emb = wm.action_encoder(actions)
    hist, preds = context.float(), []
    for h in range(steps):
        preds.append(wm.predict(hist[:, -3:], act_emb[:, h:h+3])[:, -1:].float())
        hist = torch.cat([hist, preds[-1]], 1)
    return torch.cat(preds, 1)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def backward_batch(model, batch, args, stats, generator, device):
    """Gradients of the full-batch objective, accumulated over microbatches."""
    blocks = float(batch['mask'].sum())
    wm_count = max(float(batch['wm_valid'].sum()), 1.)
    pred_count = max(float((batch['future_valid'] & batch['wm_valid'][:, None]).sum()), 1.)
    n = len(batch['mask'])
    intent_weight = args.intent_weight if args.intent_weight > 0 else 1.
    sums = dict(actor=0., pred=0., inverse=0., intent=0., intent_mse=0.)
    for lo in range(0, n, args.microbatch):
        mb = to_device({k: v[lo:lo+args.microbatch] for k, v in batch.items()}, device)
        with precision(device):
            out = losses(model, mb, stats['z_mean'], stats['z_std'], args.intent_weight > 0, generator,
                         args.intent_beta)
        valid = mb['wm_valid'].float()
        steps = (mb['future_valid'] & mb['wm_valid'][:, None]).float()
        parts = dict(actor=out['actor']*float(mb['mask'].sum())/blocks,
                     pred=(out['pred']*steps).sum()/pred_count, inverse=(out['inverse']*valid).sum()/wm_count,
                     intent=out['intent'].sum()/n)
        objective = parts['intent'] if out['intent_objective'] is None else out['intent_objective'].sum()/n
        (parts['actor']+parts['pred']+args.inverse_weight*parts['inverse']+intent_weight*objective).backward()
        for k, v in parts.items():
            sums[k] += float(v.detach())
        sums['intent_mse'] += float(out['intent_mse'].sum())/n
    sums['loss'] = sums['actor']+sums['pred']+args.inverse_weight*sums['inverse']+args.intent_weight*sums['intent']
    return sums


def clip(model, groups):
    """Separate unit clipping for the actor and for the world model side (encoder, WM, intent head)."""
    actor = [p for _, p in groups['actor']]
    rest = [p for g in ('encoder', 'world_model', 'intent') for _, p in groups[g]]
    return dict(grad_actor=float(nn.utils.clip_grad_norm_(actor, 1., error_if_nonfinite=True)),
                grad_wm=float(nn.utils.clip_grad_norm_(rest, 1., error_if_nonfinite=True)))


@torch.no_grad()
def ema_update(ema, model, decay):
    for e, m in zip(ema.parameters(), model.parameters()):
        e.lerp_(m, 1-decay)
    for e, m in zip(ema.buffers(), model.buffers()):
        if e.dtype.is_floating_point:
            e.lerp_(m, 1-decay)
        else:
            e.copy_(m)


@torch.no_grad()
def evaluate(model, val_batch, windows, stats, device, microbatch, seed=1235):
    """Fixed val anchors and windows: actor, WM, inverse and intent losses, open-loop rollouts, chunk ranking."""
    mode = model.training
    model.eval()
    flow = torch.Generator(device).manual_seed(seed)
    n = len(val_batch['mask'])
    blocks = float(val_batch['mask'].sum())
    wm_count = max(float(val_batch['wm_valid'].sum()), 1.)
    step_mask = (val_batch['future_valid'] & val_batch['wm_valid'][:, None]).float()
    step_counts = step_mask.sum(0).clamp(min=1)
    out = dict(actor=0., pred=0., inverse=0., intent=0., intent_mse=0.)
    pred_steps = torch.zeros(step_mask.shape[1])
    for init in INITS:
        out[f'mse_{init}_first'] = out[f'mse_{init}_all'] = 0.
    current = []
    for lo in range(0, n, microbatch):
        mb = to_device({k: v[lo:lo+microbatch] for k, v in val_batch.items()}, device)
        with precision(device):
            r = losses(model, mb, stats['z_mean'], stats['z_std'], False, flow)
            zn = (r['z'].float()-stats['z_mean'])/stats['z_std']
            past = dict(frames=zn[:, PAST], frames_valid=mb['frames_valid'])
            samples = {init: model.actor.sample(zn[:, CURRENT][:, None], zn[:, GOAL][:, None], mb['history'],
                                                mb['history_valid'], init=init, generator=flow, **past)
                       for init in INITS}
        valid = mb['wm_valid'].float()
        out['actor'] += float(r['actor'])*float(mb['mask'].sum())/blocks
        steps = (mb['future_valid'] & mb['wm_valid'][:, None]).float()
        out['pred'] += float((r['pred']*steps).sum())/float(step_counts.sum())
        pred_steps += (r['pred']*steps).sum(0).cpu()
        out['inverse'] += float((r['inverse']*valid).sum())/wm_count
        out['intent'] += float(r['intent'].sum())/n
        out['intent_mse'] += float(r['intent_mse'].sum())/n
        for init, predicted in samples.items():
            error = (predicted.float()-mb['chunk']).square().mean(-1)
            out[f'mse_{init}_first'] += float(error[:, 0].sum())/n
            out[f'mse_{init}_all'] += float((error*mb['mask']).sum())/blocks
        current.append(r['z'][:, CURRENT].float())
    z = torch.cat(current)
    var = z.var(0).mean()
    s = torch.linalg.svdvals(z-z.mean(0))
    p = s/s.sum()
    out.update(latent_var=float(var), effective_rank=float(torch.exp(-(p*torch.log(p+1e-12)).sum())),
               pred_rel=out['pred']/float(var), pred_steps_rel=(pred_steps/step_counts/float(var)).tolist())
    out.update(rollout_metrics(model.wm, windows, device, microbatch))
    model.train(mode)
    return out


@torch.no_grad()
def rollout_metrics(wm, windows, device, microbatch):
    """16-step open-loop rollouts from real context, relative to the latent variance, and chunk ranking:
    the teacher chunk against NEGATIVES chunks of other windows, by distance to the real frame a+16."""
    zs = []
    for lo in range(0, len(windows['frames']), max(1, microbatch//4)):
        with precision(device):
            zs.append(wm.encode(windows['frames'][lo:lo+max(1, microbatch//4)].to(device)).float())
    z = torch.cat(zs)
    actions = windows['actions'].to(device)
    b, var = len(z), z[:, 2].var(0).mean()
    shifts = [0]+[1+j*(b//NEGATIVES) for j in range(NEGATIVES)]
    d_end, d_min, errors = [], [], None
    for shift in shifts:
        chunk = torch.roll(actions[:, 2:], -shift, 0)
        acts = torch.cat([actions[:, :2], chunk], 1)
        with precision(device):
            pred = wm.rollout(z[:, :3], wm.action_encoder(acts), HORIZON).float()
        dist = (pred-z[:, -1:]).square().mean(-1)
        d_end.append(dist[:, -1])
        d_min.append(dist.min(1).values)
        if shift == 0:
            errors = (pred-z[:, 3:]).square().mean(-1).mean(0)/var
    out = {f'rollout_{h}': float(errors[h-1]) for h in HORIZONS}
    for name, d in (('end', torch.stack(d_end, 1)), ('min', torch.stack(d_min, 1))):
        rank = (d < d[:, :1]).sum(1).float()
        out[f'rank_top1_{name}'] = float((rank == 0).float().mean())
        out[f'rank_mean_{name}'] = float(rank.mean())
    return out


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--latents', type=Path, required=True)
    p.add_argument('--frames', type=Path, required=True, help='data/extract_frames.py output')
    p.add_argument('--wm', type=Path, required=True, help='smwm-c3 model.pt (the latents\' encoder)')
    p.add_argument('--actor', type=Path, required=True, help='v3-FH checkpoint (best.pt)')
    p.add_argument('--expected-actor-sha256')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--intent-weight', type=float, default=1.,
                   help='0: control arm (the intent head trains on detached latents only)')
    p.add_argument('--inverse-weight', type=float, default=1.)
    p.add_argument('--intent-beta', type=float, default=0.,
                   help='beta-NLL weight exponent for the intent objective (0: plain Gaussian NLL)')
    p.add_argument('--rollout-steps', type=int, default=4,
                   help='H of the open-loop rollout loss from the full context (1 = next-latent prediction)')
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--microbatch', type=int, default=64)
    p.add_argument('--lr-encoder', type=float, default=3e-5)
    p.add_argument('--lr-wm', type=float, default=1e-4)
    p.add_argument('--lr-intent', type=float, default=1e-4)
    p.add_argument('--lr-actor', type=float, default=3e-4)
    p.add_argument('--wd-wm', type=float, default=1e-3)
    p.add_argument('--wd-actor', type=float, default=1e-2)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--state-every', type=int, default=1000)
    p.add_argument('--val-batch', type=int, default=1024)
    p.add_argument('--rollout-windows', type=int, default=256)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true')
    return p


def save_pair(folder, ema, wm_info, actor_info, extra):
    """Deployable pair: wm.pt (jepa.load_model) and actor.pt (load_v3_policy, encoder = this wm.pt)."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, write in (('wm.pt', lambda path: save_model(path, ema.wm, dict(wm_info, joint=extra))),
                        ('intent.pt', lambda path: torch.save(dict(state_dict=ema.intent.state_dict(), logvar=LOGVAR,
                                                                   info=extra), path))):
        temporary = folder/(name+'.tmp')
        write(temporary)
        os.replace(temporary, folder/name)
    wm = folder/'wm.pt'
    info = dict(actor_info, encoder=str(wm.resolve()), encoder_sha256=sha256(wm), joint=extra)
    temporary = folder/'actor.pt.tmp'
    save_v3_policy(temporary, ema.actor, info)
    os.replace(temporary, folder/'actor.pt')


def run(args):
    device = torch.device(args.device)
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise ValueError(f'Refusing to overwrite a nonempty output directory: {args.out}')
    if args.microbatch > args.batch or args.intent_weight < 0 or not 1 <= args.rollout_steps <= HORIZON:
        raise ValueError('Invalid batch, intent weight or rollout steps')
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    actor_hash = sha256(args.actor)
    if args.expected_actor_sha256 and actor_hash != args.expected_actor_sha256:
        raise ValueError('Actor checkpoint SHA256 differs from the expected one')
    actor, actor_info = load_v3_policy(args.actor, device)
    if type(actor) is not FrameHistoryGoalPolicy:
        raise ValueError('Joint finetuning starts from a v3-FH actor')
    wm, wm_info = load_model(args.wm, device)
    wm_hash = sha256(args.wm)
    data_args = (args.cache, args.latents, args.frames)
    val = JointData(*data_args, 'val')
    stats_file = json.loads((args.latents/'latents.json').read_text())
    if stats_file.get('model_sha256') not in (None, wm_hash):
        raise ValueError('The world model is not the latent cache encoder')
    for key, values in (('z_mean', val.z_mean), ('z_std', val.z_std), ('action_mean', val.a_mean),
                        ('action_std', val.a_std)):
        if not np.array_equal(np.asarray(actor_info[key], np.float32), values):
            raise ValueError(f'Actor and cache {key} disagree')
    intent = IntentHead(wm.cfg.dim, wm.cfg.action_dim, wm.cfg.inverse_hidden).to(device)
    model = Joint(wm, actor, intent).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    groups = parameter_groups(model)
    opt = optimizer_for(model, args, device)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    stats = dict(z_mean=torch.as_tensor(val.z_mean, device=device), z_std=torch.as_tensor(val.z_std, device=device))
    flow_gen = torch.Generator(device).manual_seed(args.seed)
    rng = np.random.default_rng(1234)
    val_batch = val.load(*val.draw(rng, args.val_batch), args.rollout_steps)
    windows = val.rollout_windows(rng, args.rollout_windows)
    extra = dict(intent_weight=args.intent_weight, inverse_weight=args.inverse_weight,
                 parents=dict(wm=dict(path=str(args.wm.resolve()), sha256=wm_hash),
                              actor=dict(path=str(args.actor.resolve()), sha256=actor_hash)))
    info = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, code=code_identity(),
                parents=extra['parents'], frames=dict(path=str(args.frames.resolve()),
                                                      sha256=sha256(args.frames/'frames.json')),
                losses='actor + pred + inverse_weight*inverse + intent_weight*intent (intent head on detached '
                       'latents with weight 1 when intent_weight = 0)',
                pred=dict(rule='open-loop autoregressive rollout MSE from the real context a-2..a, mean over valid '
                               'steps (step h valid when h <= R)', steps=args.rollout_steps,
                          reason='smwm-c3 model.pt is the stage-4 finetune on 16-step rollouts from full contexts; '
                                 'its partial-context positions are untrained (teacher-forced error 0.10 at '
                                 'positions 0-1 vs 0.0008 at position 2), and planning only uses full contexts'),
                intent=dict(head='Linear(2D,256)-ReLU-Linear(256,256)-ReLU-Linear(256,250): mean and log-variance',
                            objective=('plain Gaussian NLL' if not args.intent_beta else
                                       f'beta-NLL, beta={args.intent_beta} (reported intent is the plain NLL)'),
                            target='normalized block a_t', goal='z_{t+K}, K uniform in 1..R (the actor goal)',
                            logvar_clamp=LOGVAR, nll='nats per dimension, constant included'),
                optimization=dict(groups={g: dict(params=sum(p.numel() for _, p in groups[g])) for g in GROUPS},
                                  lr=dict(encoder=args.lr_encoder, world_model=args.lr_wm, intent=args.lr_intent,
                                          actor=args.lr_actor),
                                  weight_decay=dict(world_model_side=args.wd_wm, actor=args.wd_actor),
                                  betas=dict(world_model_side=[.9, .999], actor=[.9, .95]),
                                  schedule='min(1,(s+1)/warmup)*0.5*(1+cos(pi*min(1,s/steps)))', warmup=args.warmup,
                                  steps=args.steps, batch=args.batch, microbatch=args.microbatch,
                                  clip='unit norm, separately for the actor and the world-model side',
                                  ema=args.ema, ema_schedule='min(ema,(1+step)/(10+step)), parameters and buffers',
                                  batchnorm='eval mode: frozen smwm-c3 running statistics, affine parameters trained',
                                  dropout='WM predictor dropout 0.1 active in training, as in SMWM'),
                data=dict(train_split='train', anchors='v3 anchors (checked against SuccessHistoryData)',
                          val_anchors=args.val_batch, rollout_windows=args.rollout_windows, sampling='rng([seed, step])',
                          frames_per_sample=5+args.rollout_steps),
                runtime=dict(torch=torch.__version__, device=str(device), dtype=str(amp_dtype(training=True)),
                             gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None),
                checkpoint_selection=dict(rule='min_val_actor_loss_ema', folder='best', ties='earliest',
                                          candidates=f'EMA at step 0 and every {args.eval_every} steps',
                                          final='final'))
    args.out.mkdir(parents=True, exist_ok=True)
    first, best = 1, dict(step=None, actor=math.inf)
    state_path = args.out/'train-state.pt'
    if args.resume:
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['info']['args'] | dict(resume=True) != info['args'] | dict(resume=True):
            raise ValueError('Recovery arguments differ from the original run')
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        flow_gen.set_state(state['flow_rng'])
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        first, best = state['step']+1, state['best']
        info['resumed_from_step'] = state['step']
        del state
    (args.out/'run.json').write_text(json.dumps(info, indent=1)+'\n', encoding='utf-8')
    loader = torch.utils.data.DataLoader(
        StepBatches(data_args+('train',), args.batch, args.seed, args.rollout_steps), sampler=range(first, args.steps+1),
        batch_size=None, num_workers=args.workers, pin_memory=device.type == 'cuda',
        prefetch_factor=4 if args.workers else None, persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed))  # its base seed must not consume the global RNG
    log = (args.out/'train-log.jsonl').open('a' if args.resume else 'w', encoding='utf-8')

    def write(row):
        log.write(json.dumps(row, allow_nan=False)+'\n')
        log.flush()
        print(json.dumps(row), flush=True)

    def evaluate_and_select(step):
        nonlocal best
        row = dict(step=step, eval=evaluate(ema, val_batch, windows, stats, device, args.microbatch))
        if row['eval']['actor'] < best['actor']:
            best = dict(step=step, actor=row['eval']['actor'])
            save_pair(args.out/'best', ema, wm_info, actor_info, dict(extra, step=step, selected_by=best))
        row['best'] = dict(best)
        write(row)

    def save_state(step):
        temporary = state_path.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(), flow_rng=flow_gen.get_state(), step=step, best=best,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                        info=info), temporary)
        os.replace(temporary, state_path)

    if first == 1:
        evaluate_and_select(0)
        save_state(0)
    running, t0, wait = [], time.monotonic(), 0.
    tick = time.monotonic()
    for step, batch in zip(range(first, args.steps+1), loader):
        wait += time.monotonic()-tick
        opt.zero_grad(set_to_none=True)
        sums = backward_batch(model, batch, args, stats, flow_gen, device)
        sums.update(clip(model, groups))
        opt.step()
        sched.step()
        ema_update(ema, model, min(args.ema, (1+step)/(10+step)))
        running.append(sums)
        if step % 100 == 0 or step == args.steps:
            elapsed = time.monotonic()-t0
            row = {k: sum(r[k] for r in running)/len(running) for k in running[0]}
            row.update(step=step, lr_actor=sched.get_last_lr()[-1], steps_per_s=len(running)/elapsed,
                       data_wait_fraction=wait/elapsed)
            if device.type == 'cuda':
                row['max_memory_gb'] = torch.cuda.max_memory_allocated(device)/2**30
            write(row)
            running, t0, wait = [], time.monotonic(), 0.
        if step % args.eval_every == 0 or step == args.steps:
            evaluate_and_select(step)
        if step % args.save_every == 0:
            save_pair(args.out/f'step-{step:06d}', ema, wm_info, actor_info, dict(extra, step=step))
        if step % args.state_every == 0 or step == args.steps:
            save_state(step)
        tick = time.monotonic()
    save_pair(args.out/'final', ema, wm_info, actor_info, dict(extra, step=args.steps))
    info['selected'] = dict(best, folder='best', actor_sha256=sha256(args.out/'best'/'actor.pt'),
                            wm_sha256=sha256(args.out/'best'/'wm.pt'))
    (args.out/'run.json').write_text(json.dumps(info, indent=1)+'\n', encoding='utf-8')
    write(dict(stage='done', selected=info['selected']))
    log.close()


def main(argv=None):
    run(parser().parse_args(argv))


if __name__ == '__main__':
    main()
