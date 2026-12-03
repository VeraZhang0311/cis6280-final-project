"""v3 teacher-student step 1: imitation-train the history goal actor from scratch on full-stack teacher episodes.

Data: low-noise (sigma <= 0.04) teacher episodes that placed all four boxes; the train split holds 3,652.
Every pre-stop anchor is used, with a future goal K uniform in 1..R from the same episode (A4 recipe).
Training noise is Gaussian. Validation reports sampled-action MSE for both sampling inits (random and
zero). The checkpoint rule is fixed before training: final-step EMA (policy.pt), and with --select val_loss
also best.pt, the EMA with the lowest validation FM loss over the evaluations (earliest on ties).
--actor v3fh trains the frame-history actor (frames t-3..t-1 and action blocks t-8..t-1) on the same recipe.
"""
import argparse
import copy
import os
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.training.distill_policy import (
    ACTORS, FH_MODEL_TYPE, FULL_STACK, INITS, MODEL_TYPE, SuccessHistoryData, load_v3_policy, save_v3_policy,
    v3_actor_config,
)
from assignment.training.training.goal_policy import HORIZON, MAX_SIGMA
from assignment.training.training.jepa import amp_dtype
from assignment.training.training.train_goal_policy import (
    code_identity, empty_sampling_stats, optimizer_for, precision, record_sampling, save_training_state, sha256,
)


ACTOR_NAMES = {'v3': MODEL_TYPE, 'v3fh': FH_MODEL_TYPE}


def unpack(batch):
    """(current, goal, history, valid, actions, mask, past frame keywords) from a v3 or v3-FH batch."""
    past = dict(frames=batch[6], frames_valid=batch[7]) if len(batch) == 8 else {}
    return (*batch[:6], past)


def backward_batch(model, data, anchors, offsets, microbatch, generator):
    """Gradient of the full batch's masked block mean, including unequal tail lengths."""
    lengths = data.valid_lengths(anchors)
    valid_blocks = int(lengths.sum())
    total = 0.
    for start in range(0, len(anchors), microbatch):
        end = min(start+microbatch, len(anchors))
        current, goal, history, valid, actions, mask, past = unpack(
            data.batch_at(anchors[start:end], offsets[start:end]))
        with precision(data.device):
            loss = model.loss(current, goal, history, valid, actions, mask, generator, **past)
        weight = int(lengths[start:end].sum())/valid_blocks
        (loss*weight).backward()
        total += float(loss.detach())*weight
    return total


@torch.no_grad()
def evaluate(model, data, batch, microbatch, seed=1234):
    """Fixed validation anchors/K/noise; FM loss and sampled-action MSE for each sampling init."""
    data_gen = torch.Generator().manual_seed(seed)
    flow_gen = torch.Generator(data.device).manual_seed(seed+1)
    anchors, offsets = data.draw_indices(data_gen, batch)
    lengths = data.valid_lengths(anchors)
    valid_blocks = int(lengths.sum())
    metrics = dict(val_loss=0.)
    for init in INITS:
        metrics[f'mse_{init}_first'] = metrics[f'mse_{init}_all'] = 0.
    for start in range(0, batch, microbatch):
        end = min(start+microbatch, batch)
        current, goal, history, valid, actions, mask, past = unpack(
            data.batch_at(anchors[start:end], offsets[start:end]))
        with precision(data.device):
            loss = model.loss(current, goal, history, valid, actions, mask, flow_gen, **past)
            samples = {init: model.sample(current, goal, history, valid, init=init, generator=flow_gen, **past)
                       for init in INITS}
        metrics['val_loss'] += float(loss)*int(lengths[start:end].sum())/valid_blocks
        for init, predicted in samples.items():
            error = (predicted.float()-actions).square().mean(-1)
            metrics[f'mse_{init}_first'] += float(error[:, 0].sum())/batch
            metrics[f'mse_{init}_all'] += float((error*mask).sum())/valid_blocks
    metrics['valid_blocks'] = valid_blocks
    return metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--latents', type=Path, required=True)
    p.add_argument('--encoder', type=Path, required=True,
                   help='Frozen encoder/projector source checkpoint for the latent cache (identity only)')
    p.add_argument('--out', type=Path, required=True, help='New, empty checkpoint directory')
    p.add_argument('--actor', choices=tuple(ACTOR_NAMES), default='v3',
                   help='v3: three past action blocks; v3fh: frames t-3..t-1 and action blocks t-8..t-1')
    p.add_argument('--select', choices=('final', 'val_loss'), default='final',
                   help='val_loss also keeps best.pt, the EMA with the lowest validation FM loss')
    p.add_argument('--init-policy', type=Path,
                   help='Finetune from this v3 EMA checkpoint (self-imitation round); fresh optimizer, LR schedule, EMA')
    p.add_argument('--expected-init-sha256', help='Require the exact parent checkpoint content hash')
    p.add_argument('--batch', type=int, default=1024, help='Effective batch per optimizer step')
    p.add_argument('--microbatch', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=60000)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--state-every', type=int, default=1000, help='Atomic optimizer/RNG recovery interval')
    p.add_argument('--resume', action='store_true', help='Recover --out/train-state.pt after interruption')
    p.add_argument('--val-batch', type=int, default=1024)
    p.add_argument('--dim', type=int, default=512, help='Transformer width (official actor: 512)')
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--mlp', type=int, default=2048)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda', help='cpu is supported for correctness smoke tests')
    p.add_argument('--wandb-project', help='Enable online Weights & Biases logging in this project')
    p.add_argument('--wandb-entity')
    p.add_argument('--wandb-run-name')
    p.add_argument('--wandb-run-id', help='Stable W&B identity; required to match on --resume')
    return p


def validate_args(args):
    for name in ('batch', 'microbatch', 'steps', 'warmup', 'eval_every', 'save_every', 'state_every', 'val_batch',
                 'dim', 'depth', 'heads', 'mlp'):
        if getattr(args, name) <= 0:
            raise ValueError(f'{name} must be positive')
    if (not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay)
            or args.weight_decay < 0 or not 0 <= args.ema < 1):
        raise ValueError('Invalid optimizer or EMA settings')
    if args.microbatch > args.batch:
        raise ValueError('microbatch cannot exceed effective batch')
    if args.resume and not (args.out/'train-state.pt').is_file():
        raise ValueError('--resume requires an existing train-state.pt')
    if args.out.exists() and (not args.out.is_dir() or (any(args.out.iterdir()) and not args.resume)):
        raise ValueError(f'Refusing to overwrite a nonempty output directory: {args.out}')


def data_summary(train, val):
    def count(data):
        return dict(episodes=len(data.episodes), anchors=len(data.anchors), full_anchors=data.full_anchors,
                    tail_anchors=data.tail_anchors, R_anchor_counts=data.r_counts.tolist(),
                    history_complete_anchors=int((data.anchors-data.anchor_start >= data.n_actions).sum()))
    frames = dict(frame_history=train.n_frames) if train.n_frames else {}
    return dict(episode_filter=f'split, sigma <= {MAX_SIGMA}, placed == {FULL_STACK}',
                train=count(train), val=count(val), horizon=HORIZON, history_blocks=train.n_actions, **frames,
                include_tail=True,
                anchor_distribution='uniform over all pre-stop anchors of eligible episodes',
                k_distribution='discrete uniform in 1..R, not an actor input',
                mask='i < R; padding zero in normalized action space',
                train_episodes=train.episodes, val_episodes=val.episodes)


def tracker_for(args, info):
    if not args.wandb_project:
        return None
    import wandb
    config = {key: info[key] for key in ('model_type', 'config', 'interface', 'optimization', 'rng', 'runtime')}
    config['data'] = {key: value for key, value in info['data'].items() if not key.endswith('_episodes')}
    config['code'] = {key: info['code'][key] for key in ('commit', 'branch', 'dirty')}
    tracker = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_run_name,
                         id=args.wandb_run_id, resume='allow' if args.wandb_run_id else None, mode='online',
                         job_type='actor-distill', dir=str(args.out.resolve()), config=config)
    info['wandb'] = dict(project=tracker.project, entity=tracker.entity, id=tracker.id, url=tracker.url,
                         sdk_version=wandb.__version__)
    tracker.define_metric('trainer/step')
    tracker.define_metric('*', step_metric='trainer/step')
    print(json.dumps(dict(stage='wandb', **info['wandb'])), flush=True)
    return tracker


def run(args):
    validate_args(args)
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only cpu and cuda devices are supported')
    torch.manual_seed(args.seed)
    actor = ACTORS[ACTOR_NAMES[args.actor]]
    train = SuccessHistoryData(args.cache, args.latents, 'train', device, actions=actor.ACTIONS, frames=actor.FRAMES)
    val = SuccessHistoryData(args.cache, args.latents, 'val', device, actions=actor.ACTIONS, frames=actor.FRAMES)
    parent = None
    if args.init_policy:
        init_hash = sha256(args.init_policy)
        if args.expected_init_sha256 and init_hash != args.expected_init_sha256:
            raise ValueError('Parent v3 checkpoint SHA256 differs from the expected one')
        model, parent_info = load_v3_policy(args.init_policy, device)
        if type(model) is not actor:
            raise ValueError('The parent checkpoint is a different actor type than --actor')
        if (model.cfg.dim, model.cfg.depth, model.cfg.heads, model.cfg.mlp) != (args.dim, args.depth, args.heads, args.mlp):
            raise ValueError('Model size arguments differ from the parent checkpoint')
        # The actor's normalization is fixed: the merged cache must carry the parent's statistics.
        for key, values in (('z_mean', train.z_mean), ('z_std', train.z_std),
                            ('action_mean', train.a_mean), ('action_std', train.a_std)):
            if not np.array_equal(np.asarray(parent_info[key], np.float32), values):
                raise ValueError(f'Parent actor and cache {key} disagree')
        parent = dict(path=str(args.init_policy.resolve()), sha256=init_hash, step=parent_info.get('step'),
                      cumulative_step=parent_info.get('cumulative_step', parent_info.get('step')),
                      training_phase=parent_info.get('training_phase', 1))
    else:
        model = actor(v3_actor_config(actor, latent_dim=train.stats['dim'], action_dim=len(train.a_mean),
                                      dim=args.dim, depth=args.depth, heads=args.heads, mlp=args.mlp)).to(device)
    encoder_hash = sha256(args.encoder)
    cached_encoder_hash = train.stats.get('model_sha256')
    if cached_encoder_hash is not None and cached_encoder_hash != encoder_hash:
        raise ValueError('Frozen encoder identity disagrees with latent cache')
    model.train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = optimizer_for(model, args.lr, args.weight_decay, device)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    info = dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        code=code_identity(), model_type=actor.MODEL_TYPE, interface=model.interface(), config=asdict(model.cfg),
        init_policy=parent, training_phase=parent['training_phase']+1 if parent else 1,
        prior_optimizer_steps=parent['cumulative_step'] if parent else 0,
        encoder=str(args.encoder.resolve()), encoder_sha256=encoder_hash, encoder_cache_reference=train.stats['model'],
        encoder_identity_verification='cache_sha256' if cached_encoder_hash else 'legacy_cache_metadata_only',
        cache=dict(path=str(args.cache.resolve()), index_sha256=sha256(args.cache/'index.json'),
                   action_bytes=(args.cache/'actions.f32').stat().st_size),
        latents=dict(path=str(args.latents.resolve()), metadata_sha256=sha256(args.latents/'latents.json'),
                     bytes=(args.latents/'latents.f16').stat().st_size),
        z_mean=train.z_mean.tolist(), z_std=train.z_std.tolist(),
        action_mean=train.a_mean.tolist(), action_std=train.a_std.tolist(),
        data=data_summary(train, val),
        optimization=dict(algorithm='AdamW', betas=[.9, .95], weight_decay=args.weight_decay,
                          no_decay='pos and parameters with ndim < 2', lr=args.lr, steps=args.steps,
                          effective_batch=args.batch, microbatch=args.microbatch,
                          accumulation_weight='microbatch_valid_blocks / effective_batch_valid_blocks',
                          schedule='min(1,(s+1)/warmup)*0.5*(1+cos(pi*min(1,s/steps)))', warmup=args.warmup,
                          gradient_clip_norm=1., ema=args.ema, ema_schedule='min(ema,(1+step)/(10+step))',
                          initialization=('finetune from the parent v3 EMA; new AdamW, LR schedule and EMA startup'
                                          if parent else 'from scratch (no parent actor)'),
                          training_noise='gaussian'),
        rng=dict(seed=args.seed, data_generator='cpu', flow_generator=str(device),
                 validation_data_seed=1234, validation_flow_seed=1235),
        checkpoint_selection=(dict(rule='final_step_ema', step=args.steps, metric_selection=False)
                              if args.select == 'final' else
                              dict(rule='min_val_loss_ema', file='best.pt', metric='eval.val_loss',
                                   candidates=f'EMA at every evaluation (every {args.eval_every} steps and the final '
                                              'step)', ties='earliest', final_step_ema='policy.pt')),
        recovery=dict(state_every=args.state_every, atomic=True, includes='actor, EMA, optimizer, scheduler, RNG'),
        runtime=dict(torch=torch.__version__, numpy=np.__version__, device=str(device),
                     dtype=str(amp_dtype(training=True)) if device.type == 'cuda' else 'torch.float32',
                     gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None),
        parameters=sum(p.numel() for p in model.parameters()))
    info['sampling_observed'] = empty_sampling_stats()
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(stage='start', train=info['data']['train'] | dict(R_anchor_counts=None),
                          val=info['data']['val'] | dict(R_anchor_counts=None), parameters=info['parameters'],
                          effective_batch=args.batch, microbatch=args.microbatch)), flush=True)
    data_gen = torch.Generator().manual_seed(args.seed)
    flow_gen = torch.Generator(device).manual_seed(args.seed)
    first_step = 1
    best = dict(step=None, val_loss=math.inf)
    if args.resume:
        state = torch.load(args.out/'train-state.pt', map_location='cpu', weights_only=False)
        for key in ('config', 'interface', 'optimization', 'rng', 'init_policy', 'encoder_sha256', 'cache', 'latents',
                    'z_mean', 'z_std', 'action_mean', 'action_std', 'data'):
            if state['info'][key] != info[key]:
                raise ValueError(f'Recovery recipe differs from the original run: {key}')
        if state['info']['code']['source_sha256'] != info['code']['source_sha256']:
            raise ValueError('Cannot resume recovery state with changed training source')
        if state['info']['args'].get('wandb_run_id') != args.wandb_run_id:
            raise ValueError('Recovery must use the same W&B run identity')
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        data_gen.set_state(state['data_rng'])
        flow_gen.set_state(state['flow_rng'])
        info['sampling_observed'] = state['info']['sampling_observed']
        first_step = state['step']+1
        info['resumed_from_step'] = state['step']
        if args.select == 'val_loss':
            best = recover_best(args.out, state['step'])
        del state
        print(json.dumps(dict(stage='resume', next_step=first_step)), flush=True)
    tracker = tracker_for(args, info)
    running, t0 = [], time.monotonic()
    try:
        with (args.out/'train-log.jsonl').open('a' if args.resume else 'w', encoding='utf-8') as log:
            (args.out/'run.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
            if not args.resume:
                save_training_state(args.out/'train-state.pt', model, ema, opt, sched, data_gen, flow_gen, 0, info)
            for step in range(first_step, args.steps+1):
                anchors, offsets = train.draw_indices(data_gen, args.batch)
                record_sampling(info['sampling_observed'], train.valid_lengths(anchors), offsets)
                opt.zero_grad(set_to_none=True)
                loss = backward_batch(model, train, anchors, offsets, args.microbatch, flow_gen)
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
                opt.step()
                sched.step()
                with torch.no_grad():
                    decay = min(args.ema, (1+step)/(10+step))
                    for e, m in zip(ema.parameters(), model.parameters()):
                        e.lerp_(m, 1-decay)
                running.append((loss, grad))
                do_eval = step % args.eval_every == 0 or step == args.steps
                if step % 100 == 0 or do_eval:
                    losses, grads = zip(*running)
                    row = dict(step=step, loss=sum(losses)/len(losses), grad_norm=sum(grads)/len(grads),
                               lr=sched.get_last_lr()[0], steps_per_s=len(running)/(time.monotonic()-t0))
                    if do_eval:
                        row['eval'] = evaluate(ema, val, args.val_batch, args.microbatch)
                        if args.select == 'val_loss' and row['eval']['val_loss'] < best['val_loss']:
                            best = dict(step=step, val_loss=row['eval']['val_loss'])
                            save_atomic(args.out/'best.pt', ema, dict(
                                info, step=step, cumulative_step=info['prior_optimizer_steps']+step,
                                selected_by=dict(best, rule='min_val_loss_ema')))
                        if args.select == 'val_loss':
                            row['best'] = dict(best)
                    log.write(json.dumps(row, allow_nan=False)+'\n')
                    log.flush()
                    print(json.dumps(row), flush=True)
                    if tracker is not None:
                        metrics = {'trainer/step': step, 'train/loss': row['loss'], 'train/grad_norm': row['grad_norm'],
                                   'train/lr': row['lr'], 'train/steps_per_s': row['steps_per_s']}
                        metrics.update({f'val/{k}': v for k, v in row.get('eval', {}).items()
                                        if isinstance(v, (int, float))})
                        tracker.log(metrics, step=step)
                    running, t0 = [], time.monotonic()
                if step % args.save_every == 0 or step == args.steps:
                    save_v3_policy(args.out/f'step-{step:06d}.pt', ema,
                                   dict(info, step=step, cumulative_step=info['prior_optimizer_steps']+step))
                if step % args.state_every == 0 or step == args.steps:
                    save_training_state(args.out/'train-state.pt', model, ema, opt, sched, data_gen, flow_gen,
                                        step, info)
            save_v3_policy(args.out/'policy.pt', ema,
                           dict(info, step=args.steps, cumulative_step=info['prior_optimizer_steps']+args.steps))
            if args.select == 'val_loss':
                info['selected'] = dict(best, file='best.pt', sha256=sha256(args.out/'best.pt'))
            (args.out/'run.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    except BaseException:
        if tracker is not None:
            tracker.finish(exit_code=1)
        raise
    chosen = 'policy.pt' if args.select == 'final' else 'best.pt'
    rule = info['checkpoint_selection']['rule']
    if tracker is not None:
        tracker.summary['selected_checkpoint'] = str((args.out/chosen).resolve())
        tracker.summary['checkpoint_rule'] = rule
        if args.select == 'val_loss':
            tracker.summary['selected_step'] = best['step']
        tracker.finish(exit_code=0)
    print(json.dumps(dict(stage='done', checkpoint=str(args.out/chosen), selection=rule,
                          selected=info.get('selected'))), flush=True)


def save_atomic(path, model, info):
    temporary = path.with_name(path.name+'.tmp')
    save_v3_policy(temporary, model, info)
    os.replace(temporary, path)


def recover_best(out, step):
    """Best validation loss among the logged evaluations up to the recovered step (earliest on ties)."""
    best = dict(step=None, val_loss=math.inf)
    for line in (out/'train-log.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if 'eval' in row and row['step'] <= step and row['eval']['val_loss'] < best['val_loss']:
            best = dict(step=row['step'], val_loss=row['eval']['val_loss'])
    path = out/'best.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)['info']['selected_by'] if path.is_file() else None
    if saved is not None and saved['step'] > step:
        # Written after the last recovery state (between an evaluation and its state save): keep that file.
        return dict(step=saved['step'], val_loss=saved['val_loss'])
    if (saved or {}).get('step') != best['step']:
        raise ValueError(f"best.pt ({saved}) disagrees with the log (step {best['step']})")
    return best


def main(argv=None):
    run(parser().parse_args(argv))


if __name__ == '__main__':
    main()
