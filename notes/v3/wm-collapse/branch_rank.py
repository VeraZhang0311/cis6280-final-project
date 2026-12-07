"""Branch ranking test, collection: run every candidate of a decision in the restored simulator (notes/v3/wm-collapse).

The agent is the benchmark planner (control `final/` actor, control WM, D-32-XMIN). At every planned decision whose
state already holds a physical tower of at least --min-no-hand boxes (`no_hand`, hand contact ignored), up to
--max-branches per episode, the 32 candidates the planner just sampled are each executed open loop for 16 blocks from
the same restored state, exactly like the v2/v3 BranchOracle (same success hold rule, budget and physics-error
handling). Then the simulator is restored and the episode continues with the planner's own pick.

Per branched decision it saves, to <out>/episodes/<scene>-s<sample>.npz (compressed):

  decision, step, dec_count, dec_no_hand, dec_stack  (B,)       decision index, control step, counts of the state
  pick (B,), wm_min_distance (B, N), wm_nearest (B, N)           the planner's pick and its imagined scores
  block_no_hand, block_count, block_min_no_hand (B, N, 16) int8  counts at each block end / lowest in the block,
                                                                 -1 where the branch did not reach the block
  success, error (B, N) bool; success_step, executed (B, N) int16
  anchor_<family> (B, D), real_<family> (B, N, 16, D) float16    real latents of the decision and branch frames
  imag_<wm> (B, N, 16, D) float16                                that WM's 16-block imagination of each candidate

A family is a set of WMs that share one frozen encoder (checked): the imagination of each starts from the same
context latents (the last 3 decision frames and the 2 executed blocks between them, like GoalActorAgent._plan).

  python notes/v3/wm-collapse/branch_rank.py <actor.pt> --world-model <agent wm.pt> \
      --family ref=<smwm-c3>,ref-ft=<ref-ft> --family control=<wm.pt>,control-ft=<control-ft> \
      --units notes/v3/self-imitation/pool/working-chunk-00.json ... --split test --out <dir>
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from assignment.training.planning.evaluate import init_worker
from collect import counts, sha256
from evaluate_wm import H, split_of

TRAINABLE = ('predictor.', 'pred_proj.', 'action_encoder.')
_worker = {}
_captured = {}


def families_on_gpu(families):
    """{family: {name: path}} -> {family: {name: model}}, loaded once per worker; one encoder per family."""
    import torch
    from assignment.training.training.jepa import load_model
    key = json.dumps(families, sort_keys=True)
    if _worker.get('key') != key:
        out = {}
        for family, wms in families.items():
            models = {name: load_model(path, 'cuda')[0].requires_grad_(False) for name, path in wms.items()}
            first, reference = next(iter(models.items()))
            frozen = {k: v for k, v in reference.state_dict().items() if not k.startswith(TRAINABLE)}
            for name, model in models.items():
                for k, v in model.state_dict().items():
                    if k in frozen and not torch.equal(v, frozen[k]):
                        raise ValueError(f'{name} and {first} differ in frozen {k}; a family shares one encoder')
            out[family] = models
        _worker.update(key=key, families=out)
    return _worker['families']


def capture(agent):
    """Wrap agent._plan once to keep the candidates and the executed blocks that precede them."""
    if getattr(agent, '_branch_rank_wrapped', False):
        return
    original = agent._plan

    def plan(z, active):
        k = len(agent.frames)
        _captured.clear()
        _captured['past'] = [b.float().clone() for b in agent.executed[-(k-1):]] if k > 1 else []
        out = original(z, active)
        _captured['raw'], _captured['normalized'] = out[0].float().clone(), out[1].float().clone()
        return out
    agent._plan = plan
    agent._branch_rank_wrapped = True


def run_branches(env, raw, horizon):
    """Execute raw [N, H, STRIDE, 25] open loop from the current state, then restore it (BranchOracle rules)."""
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.collect_goal_onpolicy import restore, snapshot
    sim = env.env
    n = len(raw)
    budget = int(min(H*STRIDE, horizon-env.steps, sim.max_steps-sim.elapsed_steps))
    target = env.start_count+env.task.target_count
    out = dict(block_no_hand=np.full((n, H), -1, np.int8), block_count=np.full((n, H), -1, np.int8),
               block_min_no_hand=np.full((n, H), -1, np.int8), success=np.zeros(n, bool),
               success_step=np.full(n, -1, np.int16), executed=np.zeros(n, np.int16), error=np.zeros(n, bool))
    frames, owners = [], []
    saved = snapshot(sim)
    try:
        for c in range(n):
            restore(sim, saved)
            hold = env.hold
            for k, action in enumerate(raw[c].reshape(-1, RAW_ACTION_DIM)[:budget]):
                try:
                    sim.step(action)
                except RuntimeError:
                    out['error'][c] = True
                    break
                out['executed'][c] = k+1
                row = sim.history[-1]
                count, no_hand, _ = counts(row, env.goal, env.half)
                released = bool(np.asarray(row['object_hand_contacts']).sum() == 0)
                block = k//STRIDE
                low = out['block_min_no_hand'][c, block]
                out['block_min_no_hand'][c, block] = no_hand if low < 0 else min(low, no_hand)
                hold = hold+1 if count >= target and released else 0
                reached = hold >= env.task.success_hold_steps
                stopped = sim.status != 'running'
                if reached or stopped or (k+1) % STRIDE == 0 or k+1 == budget:
                    frames.append(np.concatenate(list(sim.render()), axis=1))
                    owners.append((c, block))
                    out['block_no_hand'][c, block], out['block_count'][c, block] = no_hand, count
                if reached:
                    out['success'][c], out['success_step'][c] = True, k+1
                    break
                if stopped:
                    break
    finally:
        restore(sim, saved)
    return out, frames, owners


def encode(model, frames, batch=128):
    import torch
    from assignment.training.training.jepa import amp_dtype
    x = torch.from_numpy(np.ascontiguousarray(np.stack(frames))).cuda()
    with torch.inference_mode(), torch.autocast('cuda', amp_dtype()):
        return torch.cat([model.encode(x[i:i+batch, None])[:, 0].float() for i in range(0, len(x), batch)])


def episode(job):
    (kind, checkpoint, world_model, families, goals, seed, sample_seed, out, horizon, min_no_hand,
     max_branches) = job
    path = Path(out)/'episodes'/f'{seed}-s{sample_seed}.npz'
    if path.exists():
        with np.load(path) as f:
            return json.loads(str(f['summary']))
    import torch
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.evaluate import make_agent, scene_goal_frames
    from assignment.training.training.jepa import amp_dtype
    start = time.time()
    models = families_on_gpu(families)
    agent = make_agent(kind, checkpoint, world_model, {})
    capture(agent)
    goal_frames, init_frame = scene_goal_frames(goals, seed)
    agent.reset(goal_frames, init_frame, seed+1_000_000*sample_seed)
    task = TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    rows, recent, max_placed, info, success = [], [], 0, {}, False
    branch_s = 0.
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            recent = (recent+[frame])[-3:]
            c, nh, st = counts(env.env.history[-1], env.goal, env.half)
            block = agent.step(frame)
            trace = agent.last_trace
            if (trace['planned'] and nh >= min_no_hand and len(rows) < max_branches and len(recent) == 3
                    and len(_captured.get('past', [])) == 2):
                t0 = time.time()
                raw = _captured['raw'].cpu().numpy().reshape(-1, H, STRIDE, RAW_ACTION_DIM)
                result, frames, owners = run_branches(env, raw, horizon)
                n = len(raw)
                row = dict(decision=trace['decision'], step=step, dec_count=c, dec_no_hand=nh, dec_stack=st,
                           pick=trace['selected_candidate'],
                           wm_min_distance=np.asarray(trace['candidate_min_distance'], np.float32),
                           wm_nearest=np.asarray(trace['candidate_nearest_block'], np.int16), **result)
                past = torch.stack(_captured['past'])
                for family, wms in models.items():
                    encoder = next(iter(wms.values()))
                    context = encode(encoder, recent)
                    real = np.full((n, H, context.size(1)), np.nan, np.float16)
                    if frames:
                        z = encode(encoder, frames).cpu().numpy().astype(np.float16)
                        for (cand, blk), latent in zip(owners, z):
                            real[cand, blk] = latent
                    row[f'anchor_{family}'] = context[-1].cpu().numpy().astype(np.float16)
                    row[f'real_{family}'] = real
                    acts = torch.cat([past[None].expand(n, -1, -1), _captured['normalized']], 1)
                    for name, model in wms.items():
                        with torch.inference_mode(), torch.autocast('cuda', amp_dtype()):
                            imagined = model.rollout(context[None].expand(n, -1, -1), model.action_encoder(acts), H)
                        row[f'imag_{name}'] = imagined.float().cpu().numpy().astype(np.float16)
                rows.append(row)
                branch_s += time.time()-t0
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        max_placed = max(max_placed, info['placed'])
        if terminated or truncated:
            success = bool(info['success'])
            break
    env.close()
    summary = dict(scene_seed=seed, sample_seed=sample_seed, success=success, steps=step+1,
                   max_placed=int(max_placed), final_count=int(info.get('count', 0)), branches=len(rows),
                   branch_seconds=round(branch_s, 1), seconds=round(time.time()-start, 1))
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem+'.tmp.npz')
    np.savez_compressed(temp, summary=json.dumps(summary), **arrays)
    temp.replace(path)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--world-model', type=Path, required=True, help="The agent's own WM")
    p.add_argument('--kind', default='D-32-XMIN')
    p.add_argument('--family', action='append', required=True,
                   help='family=path,name=path,...: WMs sharing one encoder; the first names the family')
    p.add_argument('--units', type=Path, nargs='+', required=True)
    p.add_argument('--split', choices=('all', 'train', 'test'), default='test',
                   help='Keep the scenes of this evaluate_wm split (test fraction .3)')
    p.add_argument('--scenes', type=int, default=None)
    p.add_argument('--sample-seeds', type=int, nargs='+', default=[0])
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--min-no-hand', type=int, default=2)
    p.add_argument('--max-branches', type=int, default=40)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    families = {}
    for item in args.family:
        pairs = [x.split('=', 1) for x in item.split(',')]
        families[pairs[0][0]] = {name: str(Path(path)) for name, path in pairs}
    scenes, goals = [], {}
    for unit in args.units:
        data = json.loads(unit.read_text())
        actual = sha256(data['goals'])
        if actual != data['goals_sha256']:
            raise ValueError(f"{data['goals']} sha256 {actual} != {data['goals_sha256']}")
        for seed in data['scene_seeds']:
            if seed not in goals and (args.split == 'all' or split_of(seed, .3) == args.split):
                scenes.append(seed)
                goals[seed] = data['goals']
    scenes = scenes[:args.scenes] if args.scenes else scenes
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(kind=args.kind, policy=str(args.checkpoint), policy_sha256=sha256(args.checkpoint),
                    world_model=str(args.world_model), world_model_sha256=sha256(args.world_model),
                    families={f: {n: dict(path=p, sha256=sha256(p)) for n, p in w.items()} for f, w in families.items()},
                    units=[str(u) for u in args.units], split=args.split, scenes=scenes,
                    sample_seeds=args.sample_seeds, horizon=args.horizon, min_no_hand=args.min_no_hand,
                    max_branches=args.max_branches)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=1))
    jobs = [(args.kind, str(args.checkpoint), str(args.world_model), families, goals[s], s, sample, str(args.out),
             args.horizon, args.min_no_hand, args.max_branches) for sample in args.sample_seeds for s in scenes]
    ctx = mp.get_context('spawn')
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), [int(g) for g in args.gpus.split(',')])) as pool:
        for i, result in enumerate(pool.map(episode, jobs)):
            results.append(result)
            if (i+1) % 10 == 0 or i+1 == len(jobs):
                print(f'{i+1}/{len(jobs)} episodes, {sum(r["branches"] for r in results)} branched decisions, '
                      f'{time.time()-t0:.0f} s', flush=True)
    n = len(results)
    summary = dict(episodes=n, success=sum(r['success'] for r in results)/n,
                   mean_max_placed=float(np.mean([r['max_placed'] for r in results])),
                   mean_final=float(np.mean([r['final_count'] for r in results])),
                   branched_decisions=sum(r['branches'] for r in results), wall_s=round(time.time()-t0))
    (args.out/'summary.json').write_text(json.dumps(dict(summary=summary, episodes=results), indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
