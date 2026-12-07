"""Collect on-policy episodes for the WM collapse diagnostic: agent frames, executed blocks and tower counts.

Each (scene, sample seed) runs like planning/evaluate.run_episode (same agent, 128 px tiled frames every STRIDE
control steps, episode seed scene + 1e6 * sample seed, target count 4, horizon 1795). Every episode is saved as
<out>/episodes/<scene>-s<sample>.npz (compressed):

  frames        (D, 128, 256, 3) uint8   the agent's frame at each decision
  blocks        (D, STRIDE, 25) float32  the raw block executed after each decision
  decision_step (D,) int32               control step of each decision (0, 5, 10, ...)
  dec_count, dec_no_hand, dec_stack (D,) int8   tower counts of the state each frame shows
  dec_touched   (D,) bool                the hand touches a box in that state
  goal_index, chunk_length, chunk_block (D,) int16, planned (D,) bool   the agent's trace
  count, no_hand, stack (T,) int8        counts after every control step
  summary       JSON string: scene, sample seed, success, max_placed, final_count, stage_steps

Counts: `count` is the benchmark tower() (hand-touched boxes and boxes on the ground excluded, base inside the
goal zone); `no_hand` ignores hand contact; `stack` also ignores the goal zone.

  python notes/v3/wm-collapse/collect.py <actor.pt> --world-model <wm.pt> --kind D-32-XMIN \
      --units notes/v3/self-imitation/pool/working-chunk-00.json ... --sample-seeds 0 --out <dir>
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from assignment.training.planning.evaluate import init_worker


def counts(row, goal, half):
    from assignment.training.data.signals import tower
    count = int(tower(row, goal, half)[0].sum())
    free_hand = dict(row, object_hand_contacts=np.zeros_like(row['object_hand_contacts']))
    no_hand = int(tower(free_hand, goal, half)[0].sum())
    stack = int(tower(free_hand, goal, 10.)[0].sum())
    return count, no_hand, stack


def collect(job):
    kind, checkpoint, world_model, goals, seed, sample_seed, out, horizon = job
    path = Path(out)/'episodes'/f'{seed}-s{sample_seed}.npz'
    if path.exists():
        return json.loads(str(np.load(path)['summary']))
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.evaluate import make_agent, scene_goal_frames
    start = time.time()
    agent = make_agent(kind, checkpoint, world_model, {})
    goal_frames, init_frame = scene_goal_frames(goals, seed)
    agent.reset(goal_frames, init_frame, seed + 1_000_000*sample_seed)
    task = TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    dec = {k: [] for k in ('frames', 'blocks', 'decision_step', 'dec_count', 'dec_no_hand', 'dec_stack',
                           'dec_touched', 'goal_index', 'chunk_length', 'chunk_block', 'planned')}
    per_step = {k: [] for k in ('count', 'no_hand', 'stack')}
    max_placed, stage_steps, info, success = 0, [], {}, False
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            row = env.env.history[-1]
            c, nh, st = counts(row, env.goal, env.half)
            block = agent.step(frame)
            trace = agent.last_trace
            for key, value in (('frames', frame), ('blocks', np.asarray(block, np.float32)),
                               ('decision_step', step), ('dec_count', c), ('dec_no_hand', nh), ('dec_stack', st),
                               ('dec_touched', bool((row['object_hand_contacts'] > 0).any())),
                               ('goal_index', agent.index), ('chunk_length', trace['execute_blocks']),
                               ('chunk_block', trace['chunk_block']), ('planned', bool(trace['planned']))):
                dec[key].append(value)
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step+1)
        max_placed = max(max_placed, info['placed'])
        c, nh, st = counts(env.env.history[-1], env.goal, env.half)
        assert c == info['count']
        for key, value in (('count', c), ('no_hand', nh), ('stack', st)):
            per_step[key].append(value)
        if terminated or truncated:
            success = bool(info['success'])
            break
    env.close()
    summary = dict(scene_seed=seed, sample_seed=sample_seed, success=success, steps=step+1,
                   max_placed=int(max_placed), final_count=int(info.get('count', 0)), stage_steps=stage_steps,
                   decisions=len(dec['frames']), seconds=round(time.time()-start, 1))
    dtypes = dict(frames=np.uint8, blocks=np.float32, decision_step=np.int32, dec_count=np.int8,
                  dec_no_hand=np.int8, dec_stack=np.int8, dec_touched=bool, goal_index=np.int16,
                  chunk_length=np.int16, chunk_block=np.int16, planned=bool)
    arrays = {k: np.asarray(v, dtypes[k]) for k, v in dec.items()}
    arrays.update({k: np.asarray(v, np.int8) for k, v in per_step.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem+'.tmp.npz')
    np.savez_compressed(temp, summary=json.dumps(summary), **arrays)
    temp.replace(path)
    return summary


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--world-model', type=Path, required=True)
    p.add_argument('--kind', default='D-32-XMIN')
    p.add_argument('--units', type=Path, nargs='+', required=True,
                   help='Scene unit files with scene_seeds, goals and goals_sha256 (notes/v3/self-imitation/pool)')
    p.add_argument('--exclude-units', type=Path, nargs='*', default=[], help='Scenes to leave out')
    p.add_argument('--scenes', type=int, default=None, help='Use only the first N scenes')
    p.add_argument('--sample-seeds', type=int, nargs='+', default=[0])
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    excluded = {s for u in args.exclude_units for s in json.loads(u.read_text())['scene_seeds']}
    scenes, goals = [], {}
    for unit in args.units:
        data = json.loads(unit.read_text())
        actual = sha256(data['goals'])
        if actual != data['goals_sha256']:
            raise ValueError(f"{data['goals']} sha256 {actual} != {data['goals_sha256']}")
        for seed in data['scene_seeds']:
            if seed not in excluded and seed not in goals:
                scenes.append(seed)
                goals[seed] = data['goals']
    scenes = scenes[:args.scenes] if args.scenes else scenes
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(kind=args.kind, policy=str(args.checkpoint), policy_sha256=sha256(args.checkpoint),
                    world_model=str(args.world_model), world_model_sha256=sha256(args.world_model),
                    units=[str(u) for u in args.units], excluded=sorted(excluded), scenes=scenes,
                    sample_seeds=args.sample_seeds, horizon=args.horizon)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=1))
    jobs = [(args.kind, str(args.checkpoint), str(args.world_model), goals[s], s, sample, str(args.out), args.horizon)
            for sample in args.sample_seeds for s in scenes]
    ctx = mp.get_context('spawn')
    gpus = [int(g) for g in args.gpus.split(',')]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), gpus)) as pool:
        for i, result in enumerate(pool.map(collect, jobs)):
            results.append(result)
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(f'{i+1}/{len(jobs)} episodes, {time.time()-t0:.0f} s', flush=True)
    n = len(results)
    summary = dict(episodes=n, success=sum(r['success'] for r in results)/n,
                   mean_max_placed=float(np.mean([r['max_placed'] for r in results])),
                   mean_final=float(np.mean([r['final_count'] for r in results])),
                   below_peak=sum(r['final_count'] < r['max_placed'] for r in results), wall_s=round(time.time()-t0))
    (args.out/'summary.json').write_text(json.dumps(dict(summary=summary, episodes=results), indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
