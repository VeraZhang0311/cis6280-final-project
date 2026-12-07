"""Replay chosen Stage 5 benchmark episodes with a viewer video and a per-step timeline.

Each (scene, sample seed) runs exactly like planning/evaluate.run_episode: the same agent, the same 128 px agent
frames every STRIDE steps, the same episode seed. On top of that, every control step:
- the front and side cameras are rendered at --view px with a separate renderer, for the video only, next to the
  agent's active subgoal and an overlay;
- the tower count is recorded three ways, to separate why boxes stop counting:
  - `count`: the benchmark's tower() (boxes touched by the hand or the ground are excluded, the base must be inside
    the goal zone);
  - `no_hand`: tower() with hand contact ignored;
  - `stack`: tower() with hand contact and the goal zone ignored (the tallest table-rooted stack anywhere);
- boxes touched by the hand, boxes on the ground, and each box's top height are recorded.
Per decision, the agent's goal index, whether it planned, and the chunk length are recorded.

Writes <out>/<scene>-s<sample>.mp4 (frame k is the state after control step k+1) and <out>/<scene>-s<sample>.json.

  python notes/v3/official/replay_drops.py <actor.pt> --world-model <wm.pt> --kind D-32-XMIN --goals <goals.npz> \
      --episodes 100164:0 101015:0 --report-glob '<official reports>*.json' --out <dir>
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from assignment.training.planning.evaluate import init_worker


def counts(row, goal, half):
    """count, no_hand, stack and the benchmark's tower members."""
    from assignment.training.data.signals import tower
    members, _ = tower(row, goal, half)
    free_hand = dict(row, object_hand_contacts=np.zeros_like(row['object_hand_contacts']))
    no_hand = int(tower(free_hand, goal, half)[0].sum())
    # A goal zone large enough to hold every box: the tallest table-rooted stack anywhere.
    stack = int(tower(free_hand, goal, 10.)[0].sum())
    return int(members.sum()), no_hand, stack, members


def text_panel(lines, size, font):
    from PIL import Image, ImageDraw
    image = Image.new('RGB', size, (18, 22, 30))
    draw = ImageDraw.Draw(image)
    y = 8
    for text, color in lines:
        draw.text((10, y), text, fill=color, font=font)
        y += font.size+6 if hasattr(font, 'size') else 18
    return np.asarray(image)


def replay(job):
    kind, checkpoint, world_model, goals, seed, sample_seed, out, view, fps = job
    import imageio
    import mujoco
    from PIL import Image, ImageFont
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.evaluate import make_agent, scene_goal_frames
    try:
        font = ImageFont.load_default(size=17)
    except TypeError:
        font = ImageFont.load_default()
    agent = make_agent(kind, checkpoint, world_model, {})
    episode_seed = seed + 1_000_000*sample_seed
    goal_frames, init_frame = scene_goal_frames(goals, seed)
    agent.reset(goal_frames, init_frame, episode_seed)
    task = TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    goal_xy, half = env.goal, env.half
    viewer = mujoco.Renderer(env.env.model, height=view, width=view)
    name = f'{seed}-s{sample_seed}'
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out/f'{name}.mp4', fps=fps, codec='libx264', quality=7, macro_block_size=16,
                                ffmpeg_params=['-movflags', '+faststart'])
    goal_size = (view//2*goal_frames.shape[2]//goal_frames.shape[1], view//2)  # PIL (width, height)
    steps, decisions, events = [], [], []
    max_placed, stage_steps, info, success = 0, [], {}, False
    previous = None
    trace = None
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            block = agent.step(frame)
            trace = agent.last_trace
            decisions.append(dict(step=step, goal_index=agent.index, planned=bool(trace['planned']),
                                  chunk_length=int(trace['execute_blocks']), chunk_block=int(trace['chunk_block']),
                                  goal_distance=round(trace['goal_distance'], 4),
                                  goal_threshold=round(trace['goal_threshold'], 4)))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step+1)
        max_placed = max(max_placed, info['placed'])
        row = env.env.history[-1]
        count, no_hand, stack, members = counts(row, goal_xy, half)
        assert count == info['count']
        touched = [int(i) for i in np.flatnonzero(row['object_hand_contacts'] > 0)]
        ground = [int(i) for i in np.flatnonzero(row['object_ground_contacts'] > 0)]
        tops = [round(float(z), 3) for z in row['object_bounds'][:, 1, 2]]
        steps.append(dict(step=step+1, count=count, no_hand=no_hand, stack=stack, touched=touched, ground=ground,
                          tops=tops, members=[int(i) for i in np.flatnonzero(members)]))
        if previous is not None and count < previous['count']:
            lost = sorted(set(previous['members'])-set(steps[-1]['members']))
            events.append(dict(step=step+1, count_before=previous['count'], count_after=count,
                               no_hand_before=previous['no_hand'], no_hand_after=no_hand,
                               stack_before=previous['stack'], stack_after=stack, lost=lost, touched=touched,
                               goal_index=agent.index, chunk_length=int(trace['execute_blocks']),
                               chunk_block=int(trace['chunk_block'])))
        previous = steps[-1]

        viewer.update_scene(env.env.data, camera='front')
        front = viewer.render().copy()
        viewer.update_scene(env.env.data, camera='side')
        side = viewer.render().copy()
        goal_image = goal_frames[min(agent.index, len(goal_frames)-1)]
        goal_image = np.asarray(Image.fromarray(goal_image).resize(goal_size, Image.NEAREST))
        alarm = (255, 110, 110)
        lines = [(f'scene {seed}  sample {sample_seed}  step {step+1}/{task.horizon}  t {0.1*(step+1):.1f}s',
                  (230, 230, 230)),
                 (f'tower count {count}   peak {max_placed}', alarm if count < max_placed else (140, 230, 140)),
                 (f'ignoring hand {no_hand}   stack anywhere {stack}', (200, 200, 120)),
                 (f'hand touches box {touched or "-"}   ground {ground or "-"}', (200, 200, 200)),
                 (f'subgoal {agent.index+1}/{len(goal_frames)} (left image)', (170, 190, 255)),
                 (f'chunk block {trace["chunk_block"]+1}/{trace["execute_blocks"]}'
                  + ('  new plan' if trace['planned'] and trace['chunk_block'] == 0 else ''), (170, 190, 255))]
        panel = text_panel(lines, (2*view-goal_size[0], view//2), font)
        composite = np.concatenate([np.concatenate([front, side], axis=1),
                                    np.concatenate([goal_image, panel], axis=1)], axis=0)
        writer.append_data(composite)
        if terminated or truncated:
            success = bool(info['success'])
            break
    writer.close()
    viewer.close()
    env.close()
    result = dict(scene_seed=seed, sample_seed=sample_seed, kind=kind, success=success, steps=step+1,
                  max_placed=int(max_placed), final_count=int(info.get('count', 0)), stage_steps=stage_steps,
                  final=steps[-1], events=events, decisions=decisions, timeline=steps)
    (out/f'{name}.json').write_text(json.dumps(result))
    return {k: v for k, v in result.items() if k not in ('decisions', 'timeline')}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--world-model', type=Path, required=True)
    p.add_argument('--kind', default='D-32-XMIN')
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--episodes', nargs='+', required=True, help='scene:sample_seed')
    p.add_argument('--report-glob', default=None, help='Official reports to check the replay against')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--view', type=int, default=384)
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=None)
    args = p.parse_args()
    episodes = [tuple(int(x) for x in e.split(':')) for e in args.episodes]
    official = {}
    for report in sorted(glob.glob(args.report_glob)) if args.report_glob else []:
        data = json.loads(Path(report).read_text())
        for e in data['episodes']:
            official[(e['scene_seed'], data['sample_seed'])] = e
    ctx = mp.get_context('spawn')
    gpus = [int(g) for g in args.gpus.split(',')]
    jobs = [(args.kind, str(args.checkpoint), str(args.world_model), str(args.goals), seed, sample, str(args.out),
             args.view, args.fps) for seed, sample in episodes]
    with ProcessPoolExecutor(args.workers or len(jobs), mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), gpus)) as pool:
        for result in pool.map(replay, jobs):
            key = (result['scene_seed'], result['sample_seed'])
            ref = official.get(key)
            if ref is not None:
                result['reproduced'] = all(result[k] == ref[k] for k in ('max_placed', 'final_count', 'stage_steps'))
                result['official'] = {k: ref[k] for k in ('max_placed', 'final_count', 'stage_steps')}
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
