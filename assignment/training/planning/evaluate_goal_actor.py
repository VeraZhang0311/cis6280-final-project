"""Paired A1/A2/A3/A4 evaluation with per-decision evidence and labeled videos."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from assignment.training.planning.evaluate import scene_goal_frames
from assignment.training.planning.variants import (
    BRANCH_LOG_MODES, BRANCH_MODES, CANDIDATES, DISTILL_DIRECT_MODES, DISTILL_MODES, EXECUTE_MODES, MODES,
    PLANNING_HORIZONS, RISK_MODES, RISK_PROBE_SLOT, RISK_WEIGHTS, TRAJECTORY_SPECS,
)

_agents = {}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def init_worker(counter, gpus, device):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    if device == 'cuda':
        with counter.get_lock():
            rank = counter.value
            counter.value += 1
        logical = gpus[rank % len(gpus)]
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        physical = visible.split(',')[logical].strip() if visible else str(logical)
        os.environ['CUDA_VISIBLE_DEVICES'] = physical
        if physical.isdigit():
            os.environ['MUJOCO_EGL_DEVICE_ID'] = physical
    import torch
    torch.set_num_threads(1)


def make_agent(job):
    key = (job['mode'], job['policy'], job['world_model'], job['device'],
           job.get('a4_cumulative_step', 150000), job.get('wm_selection'), job.get('wm_evaluation_receipt'),
           job.get('risk_probe'))
    if key not in _agents:
        _agents.clear()
        from assignment.training.planning.goal_actor import GoalActorAgent
        _agents[key] = GoalActorAgent(job['policy'], job['device'], mode=job['mode'], world_model=job['world_model'],
                                     a4_cumulative_step=job.get('a4_cumulative_step', 150000),
                                     wm_selection=job.get('wm_selection'),
                                     wm_evaluation_receipt=job.get('wm_evaluation_receipt'),
                                     risk_probe=job.get('risk_probe'))
    return _agents[key]


def video_frame(current, goals, index, mode, scene, sample_seed, step, count, peak):
    from PIL import Image, ImageDraw
    height, width = current.shape[:2]
    panels = [('Observed', current), (f'Active goal {index}', goals[index])]
    if mode == 'A3':
        panels.append((f'Next goal {index+1}' if index+1 < len(goals) else 'Next goal: none',
                       goals[index+1] if index+1 < len(goals) else np.zeros_like(current)))
    canvas = Image.new('RGB', (width, 32+len(panels)*(height+32)), (22, 24, 29))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 1), f'{mode} scene={scene} sample={sample_seed}', fill='white')
    draw.text((5, 16), f'step={step} boxes={count} peak={peak}', fill='white')
    for panel, (label, pixels) in enumerate(panels):
        top = 32+panel*(height+32)
        draw.text((5, top+7), label, fill='white')
        canvas.paste(Image.fromarray(pixels), (0, top+32))
    return np.asarray(canvas)


def completed_episode(job):
    """The atomic episode.json is written only after logs and video finish."""
    folder = Path(job['folder'])
    marker = folder/'episode.json'
    if not job.get('resume') or not marker.is_file():
        return None
    result = json.loads(marker.read_text(encoding='utf-8'))
    expected = dict(mode=job['mode'], scene_seed=job['scene'], sample_seed=job['sample_seed'],
                    policy_seed=job['scene']+1_000_000*job['sample_seed'])
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Cached episode identity differs: {folder}')
    required = ['steps.jsonl', 'counts.jsonl']+(['video.mp4'] if job['video'] else [])
    required += ['branches.npz'] if job['mode'] in BRANCH_LOG_MODES else []
    required += ['trajectory.npz'] if job.get('record') else []
    if (not 0 < result['steps'] <= job['horizon']
            or result.get('video') != ('video.mp4' if job['video'] else None)
            or any(not (folder/name).is_file() or (folder/name).stat().st_size == 0 for name in required)):
        raise ValueError(f'Incomplete cached episode: {folder}')
    return dict(result, _reused=True)


def validate_resume(previous, current):
    # run.json is a JSON round trip (tuples such as TRAJECTORY_SPECS values come back as lists),
    # so compare the current manifest in the same form.
    current = json.loads(json.dumps(current, allow_nan=False))
    for key in ('groups', 'scene_seeds', 'sample_seeds', 'split', 'policy_seed', 'models', 'actor_config',
                'actor_interface', 'training_source', 'config', 'task', 'runtime'):
        if previous[key] != current[key]:
            raise ValueError(f'Evaluation resume requires the same {key}')
    if previous['code']['source_sha256'] != current['code']['source_sha256']:
        raise ValueError('Evaluation resume requires the same source snapshot')
    if previous.get('reference') != current.get('reference'):
        raise ValueError('Evaluation resume requires the same reference run')
    if previous.get('experiment') != current.get('experiment'):
        raise ValueError('Evaluation resume requires the same experiment plan')


def stage_transition(reach, end_step, before, after, dt=.1):
    first, second = reach.get(str(before)), reach.get(str(after))
    duration = (second if second is not None else end_step)-first if first is not None else None
    return dict(at_risk=first is not None, event=second is not None,
                duration_steps=duration, duration_s=duration*dt if duration is not None else None)


def run_episode(job):
    cached = completed_episode(job)
    if cached is not None:
        return cached
    import torch
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.recording import write_video
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from cube_pick.env import DT
    folder = Path(job['folder'])
    folder.mkdir(parents=True, exist_ok=job.get('resume', False))
    agent = make_agent(job)
    goals, init = scene_goal_frames(job['goals'], job['scene'])
    agent.reset(goals, init, job['scene']+1_000_000*job['sample_seed'])
    env = StackTaskEnv(TaskConfig(target_count=job['target'], horizon=job['horizon'], terminate_on_ground=False), job['scene'])
    frames, traces, counts, stage, calls = [], [], [], {}, dict(agent.total_calls)
    started = time.perf_counter()
    try:
        env.reset(('init', job['scene']))
        env.env.resolution = 128
        if job['mode'] in BRANCH_MODES:
            from assignment.training.planning.oracle import BranchOracle
            agent.attach_oracle(BranchOracle(env, job['horizon']))
        count = peak = env.start_count
        for k in range(1, min(count, job['target'])+1):
            stage[str(k)] = 0
        step, success, stop = 0, False, False
        with (folder/'steps.jsonl').open('w', encoding='utf-8') as stream:
            while step < job['horizon'] and not stop:
                begin = step
                frame = np.concatenate(list(env.env.render()), axis=1)
                block = agent.step(frame)
                if block.shape != (STRIDE, 25):
                    raise ValueError('Agent must return exactly one action block')
                if job['video']:
                    frames.append(video_frame(frame, goals, agent.index, job['mode'], job['scene'],
                                               job['sample_seed'], step, count, peak))
                for action in block:
                    _, _, terminated, truncated, info = env.step(action)
                    step += 1
                    count = int(info['count'])
                    peak = max(peak, count)
                    for k in range(1, min(count, job['target'])+1):
                        stage.setdefault(str(k), step)
                    counts.append(dict(control_step=step, count=count, placed=int(info['placed']),
                                       success=bool(info['success'])))
                    stop = terminated or truncated or step >= job['horizon']
                    success = bool(info['success'])
                    if stop:
                        break
                trace = dict(agent.last_trace, control_step=begin, end_control_step=step,
                             sim_time_s=begin*DT, end_sim_time_s=step*DT,
                             count_after=count, peak_count=peak, success_after=success)
                traces.append(trace)
                stream.write(json.dumps(trace, allow_nan=False)+'\n')
                stream.flush()
            if job['video']:
                frames.append(video_frame(np.concatenate(list(env.env.render()), axis=1), goals, agent.index,
                                           job['mode'], job['scene'], job['sample_seed'], step, count, peak))
        calls = dict(agent.total_calls)
        if (job['mode'] == 'A1' or job['mode'] in DISTILL_DIRECT_MODES) and calls['predictor'] != 0:
            raise AssertionError(f"{job['mode']} must never call the WM predictor")
        if job.get('record'):
            # Self-imitation data in latent-cache layout; written before the episode.json marker.
            latents, actions = agent.trajectory(np.concatenate(list(env.env.render()), axis=1), step)
            temporary = folder/'trajectory.tmp.npz'
            np.savez(temporary, latents=latents, actions=actions, executed_steps=step, success=success,
                     final_boxes=count, peak_boxes=peak, scene_seed=job['scene'], sample_seed=job['sample_seed'])
            temporary.replace(folder/'trajectory.npz')
        with (folder/'counts.jsonl').open('w', encoding='utf-8') as stream:
            for row in counts:
                stream.write(json.dumps(row)+'\n')
        transition = stage_transition(stage, step, 1, 2, DT)
        result = dict(mode=job['mode'], scene_seed=job['scene'], sample_seed=job['sample_seed'],
                      policy_seed=job['scene']+1_000_000*job['sample_seed'], success=success,
                      steps=step, peak_boxes=peak, final_boxes=count, start_count=env.start_count,
                      first_reach_step={str(k): stage.get(str(k)) for k in range(1, job['target']+1)},
                      first_to_second=transition, third_to_fourth=stage_transition(stage, step, 3, 4, DT),
                      active_index=agent.index, goals=len(goals),
                      calls=calls, setup_calls=agent.setup_calls, seconds=time.perf_counter()-started,
                      decision_times_s=[trace['timings_s']['total'] for trace in traces],
                      lookahead_applicable=sum(trace['eligible'] is not None for trace in traces),
                      eligible_nonempty=sum(bool(trace['eligible']) and any(trace['eligible']) for trace in traces),
                      lookahead_used=sum(trace['lookahead_used'] for trace in traces),
                      decisions=len(traces), plans=sum(trace['planned'] for trace in traces),
                      video='video.mp4' if job['video'] else None,
                      runtime=dict(device=str(agent.device), dtype=str(agent._amp_dtype),
                                   gpu=(torch.cuda.get_device_name(agent.device)
                                        if agent.device.type == 'cuda' else None),
                                   cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                   egl_device=os.environ.get('MUJOCO_EGL_DEVICE_ID')))
        if job['mode'] in BRANCH_MODES:
            from assignment.training.planning.oracle import episode_summary
            result['oracle'] = episode_summary(traces)
        if job['mode'] in BRANCH_LOG_MODES:
            from assignment.training.planning.oracle import save_branch_records
            result['branch_log'] = save_branch_records(folder/'branches.npz', agent.branch_records,
                                                       agent.goals.float().cpu().numpy(),
                                                       agent.thresholds.float().cpu().numpy())
        if job['video']:
            write_video(folder/'video.mp4', [frame[None] for frame in frames], STRIDE)
        write_json(folder/'episode.json', result)
        return result
    finally:
        if job['mode'] in BRANCH_MODES:
            agent.attach_oracle(None)
        env.close()


def km_median(transitions):
    risk = [row for row in transitions if row['at_risk']]
    survival, remaining = 1., len(risk)
    for duration in sorted({row['duration_s'] for row in risk}):
        group = [row for row in risk if row['duration_s'] == duration]
        events = sum(row['event'] for row in group)
        survival *= 1-events/remaining
        if survival <= .5:
            return duration
        remaining -= len(group)
    return None


def summarize(episodes, target=4):
    if not episodes:
        raise ValueError('Cannot summarize an empty evaluation')
    times = [value for episode in episodes for value in episode['decision_times_s']]
    risk = [episode['first_to_second'] for episode in episodes if episode['first_to_second']['at_risk']]
    events = sum(row['event'] for row in risk)
    late = [r.get('third_to_fourth', stage_transition(r.get('first_reach_step', {}), r.get('steps', 0), 3, 4))
            for r in episodes]
    late_risk = [row for row in late if row['at_risk']]
    late_events = sum(row['event'] for row in late_risk)
    applicable = sum(row['lookahead_applicable'] for row in episodes)
    decisions = sum(row['decisions'] for row in episodes)
    reached_target = [row for row in episodes if row['peak_boxes'] >= target]
    retained_target = sum(row['final_boxes'] >= target for row in reached_target)
    extra = {}
    if all('oracle' in row for row in episodes):
        from assignment.training.planning.oracle import pooled_summary
        extra['oracle'] = pooled_summary([row['oracle'] for row in episodes])
    if all('branch_log' in row for row in episodes):
        extra['branch_log'] = dict(decisions=sum(row['branch_log']['decisions'] for row in episodes),
                                   bytes=sum(row['branch_log']['bytes'] for row in episodes))
    return dict(episodes=len(episodes), mean_peak_boxes=float(np.mean([r['peak_boxes'] for r in episodes])),
                mean_final_boxes=float(np.mean([r['final_boxes'] for r in episodes])),
                mean_peak_to_final_loss=float(np.mean([r['peak_boxes']-r['final_boxes'] for r in episodes])),
                success=float(np.mean([r['success'] for r in episodes])),
                peak_reached={str(k): float(np.mean([r['peak_boxes'] >= k for r in episodes])) for k in range(1, target+1)},
                final_reached={str(k): float(np.mean([r['final_boxes'] >= k for r in episodes])) for k in range(1, target+1)},
                mean_decision_s=float(np.mean(times)) if times else None,
                p95_decision_s=float(np.quantile(times, .95)) if times else None,
                calls={key: sum(r['calls'][key] for r in episodes) for key in episodes[0]['calls']},
                first_to_second=dict(at_risk=len(risk), events=events, censored=len(risk)-events,
                                     conversion=events/len(risk) if risk else None, km_median_s=km_median(risk)),
                third_to_fourth=dict(at_risk=len(late_risk), events=late_events, censored=len(late_risk)-late_events,
                                     conversion=late_events/len(late_risk) if late_risk else None,
                                     km_median_s=km_median(late)),
                target_retention=dict(target=target, at_risk=len(reached_target), retained=retained_target,
                                      rate=retained_target/len(reached_target) if reached_target else None),
                lookahead=dict(applicable_decisions=applicable, all_decisions=decisions,
                               eligible_nonempty_rate=(sum(r['eligible_nonempty'] for r in episodes)/applicable
                                                       if applicable else None),
                               used_rate=sum(r['lookahead_used'] for r in episodes)/decisions if decisions else None),
                **extra)


def paired_comparisons(results, draws=2000):
    comparisons = {}
    pairs = [('A2', 'A1'), ('A3', 'A2'), ('A4-16', 'A2'), ('A4-32', 'A4-16'),
             ('A4-32-HOLD', 'A4-32'), ('A4-32-LOCAL-HOLD', 'A4-32'),
             ('A4-32-LOCAL-HOLD', 'A4-32-HOLD'),
             ('A4-32-T1', 'A4-32'), ('A4-32-T2', 'A4-32'),
             ('A4-32-T2', 'A4-32-T1'),
             ('A4-32-T1-L4', 'A4-32-T1'),
             ('A4-32-T1-H8', 'A4-32-T1'),
             ('A4-32-T1-H12', 'A4-32-T1'),
             ('A4-32-T1-L4-HOLD', 'A4-32-T1-L4'),
             ('A5-16', 'A4-16'), ('A5-32', 'A4-32'), ('A5-32', 'A5-16')]
    pairs += [(mode, 'A4-32') for mode in (*TRAJECTORY_SPECS, *PLANNING_HORIZONS)]
    pairs += [('A4-16-RUIMING', 'A4-16'), ('A4-32-T1', 'A4-16-RUIMING')]
    pairs += [('A4-32-ORACLE-LATENT', 'A4-32'), ('A4-32-ORACLE-TASK', 'A4-32'),
              ('A4-32-ORACLE-TASK', 'A4-32-ORACLE-LATENT')]
    pairs += [(mode, 'A4-32') for mode in RISK_WEIGHTS]
    pairs += [('A4-32-RISK4', 'A4-32-RISK1'), ('A4-32-RISK16', 'A4-32-RISK4')]
    pairs += [('A4-32-FRISK16', 'A4-32-FRISK4'), ('A4-32-FRISK4-V2', 'A4-32-FRISK4')]
    pairs += [('D1-ZERO', 'D1-RANDOM'), ('D-32', 'D1-RANDOM'), ('D-32-BRANCH-LOG', 'D1-RANDOM'),
              ('D-32-BRANCH-LOG', 'D-32'), ('D-32-END', 'D1-RANDOM'), ('D-32-END', 'D-32')]
    for left, right in dict.fromkeys(pairs):
        if left not in results or right not in results:
            continue
        a = {(r['scene_seed'], r['sample_seed']): r for r in results[left]}
        b = {(r['scene_seed'], r['sample_seed']): r for r in results[right]}
        if a.keys() != b.keys():
            raise ValueError('Paired comparison requires the same scenes and sample seeds')
        scenes = sorted({key[0] for key in a})
        metrics = {}
        for metric in ('peak_boxes', 'final_boxes', 'success'):
            per_scene = np.array([np.mean([float(a[key][metric])-float(b[key][metric])
                                          for key in a if key[0] == scene]) for scene in scenes])
            samples = np.random.default_rng(0).integers(len(scenes), size=(draws, len(scenes)))
            means = per_scene[samples].mean(-1)
            metrics[metric] = dict(difference=float(per_scene.mean()),
                                   ci95=np.quantile(means, [.025, .975]).tolist() if len(scenes) > 1 else None)
        comparisons[f'{left}_minus_{right}'] = dict(scenes=len(scenes), resampling_unit='scene', metrics=metrics)
    return comparisons


def scene_list(args):
    values = args.scenes
    if args.scene_file:
        values = json.loads(args.scene_file.read_text(encoding='utf-8-sig'))
        if isinstance(values, dict):
            values = values.get('scene_seeds', values.get('scenes'))
        if isinstance(values, list):
            values = [item['scene_seed'] if isinstance(item, dict) else item for item in values]
    if (not isinstance(values, list) or not values or any(type(value) is not int or value < 0 for value in values)
            or len(set(values)) != len(values)):
        raise ValueError('Expected unique nonnegative integer scene seeds')
    return values


def load_a2_reference(folder, current, launch_path=None):
    """Read the completed 100k A2 reference only after checking comparable conditions."""
    from assignment.training.training.goal_policy import A4_PARENT_SHA256
    from assignment.training.training.train_goal_policy import sha256
    original = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    if original['models']['goal_actor']['sha256'] != A4_PARENT_SHA256:
        raise ValueError('A4 reference A2 must use the locked 100k parent actor')
    for key in ('scene_seeds', 'sample_seeds', 'split', 'policy_seed', 'task'):
        if original[key] != current[key]:
            raise ValueError(f'A2 reference has different {key}; rerun matched-condition A2')
    for key in ('world_model', 'goals'):
        if original['models'][key]['sha256'] != current['models'][key]['sha256']:
            raise ValueError(f'A2 reference has different {key}; rerun matched-condition A2')
    for key in ('generate', 'execute', 'n_steps', 'lag', 'switch_tau', 'action_handling', 'goal_switch',
                'tie_break', 'decision_timing', 'A2'):
        if original['config'][key] != current['config'][key]:
            raise ValueError(f'A2 reference has different {key}; rerun matched-condition A2')
    if original['config']['candidates']['A2'] != 16:
        raise ValueError('Reference A2 must use 16 candidates')
    for key in ('device', 'gpus', 'workers', 'videos', 'versions'):
        if original['runtime'][key] != current['runtime'][key]:
            raise ValueError(f'A2 reference has different runtime {key}; rerun matched-condition A2')
    hardware = original['runtime'].get('gpu')
    if launch_path is not None:
        launch = json.loads(launch_path.read_text(encoding='utf-8'))
        if (launch['checkpoint_sha256'] != A4_PARENT_SHA256
                or launch['workers'] != original['runtime']['workers']):
            raise ValueError('Reference launch receipt does not identify the A2 run')
        if hardware is not None and hardware != launch['gpu']:
            raise ValueError('Reference GPU metadata is inconsistent')
        hardware = launch['gpu']
    if current['runtime']['device'] == 'cuda' and (hardware is None or hardware != current['runtime']['gpu']):
        raise ValueError('Reference GPU must be verified equal via manifest/launch receipt; otherwise rerun A2')
    rows = [json.loads(path.read_text(encoding='utf-8')) for path in sorted((folder/'A2/episodes').glob('*/episode.json'))]
    expected = {(scene, sample) for scene in current['scene_seeds'] for sample in current['sample_seeds']}
    identities = [(row['scene_seed'], row['sample_seed']) for row in rows]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError('Reference A2 is incomplete or has duplicate/unexpected episodes')
    if any(row['mode'] != 'A2' or row['runtime']['dtype'] != current['runtime']['dtype']
           or row['runtime']['device'] != current['runtime']['device'] for row in rows):
        raise ValueError('Reference A2 mode/device/dtype differs')
    receipt = dict(path=str(folder.resolve()), manifest_sha256=sha256(folder/'run.json'),
                   launch_sha256=sha256(launch_path) if launch_path else None, gpu=hardware,
                   episode_sha256={f"{row['scene_seed']}.{row['sample_seed']}": sha256(path)
                                   for row, path in zip(rows, sorted((folder/'A2/episodes').glob('*/episode.json')))})
    return rows, receipt


def load_a4_reference(folder, current, wm_info):
    """Reuse each same-budget A4 group only under identical inference conditions."""
    from assignment.training.training.onpolicy_a5 import ACTOR_SHA256, sha256
    original = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    if (original['models']['goal_actor']['sha256'] != ACTOR_SHA256
            or current['models']['goal_actor']['sha256'] != ACTOR_SHA256
            or original['training_source']['cumulative_step'] != 120000
            or original['models']['world_model']['sha256'] != wm_info['a5']['original_wm_sha256']):
        raise ValueError('A5 reference must use the same locked 120k actor and original A4 WM')
    for key in ('scene_seeds', 'sample_seeds', 'split', 'policy_seed', 'task', 'actor_config', 'actor_interface'):
        if original[key] != current[key]:
            raise ValueError(f'A4 reference has different {key}; rerun matched-condition A4')
    if original['models']['goals']['sha256'] != current['models']['goals']['sha256']:
        raise ValueError('A4 reference has different goals')
    for key in ('generate', 'execute', 'n_steps', 'lag', 'switch_tau', 'action_handling', 'goal_switch',
                'tie_break', 'decision_timing', 'A2'):
        if original['config'][key] != current['config'][key]:
            raise ValueError(f'A4 reference has different {key}')
    for key in ('device', 'gpus', 'workers', 'videos', 'versions', 'gpu', 'dtype'):
        if original['runtime'].get(key) != current['runtime'].get(key):
            raise ValueError(f'A4 reference has different runtime {key}; rerun matched-condition A4')
    rows, hashes = {}, {}
    expected = {(s, r) for s in current['scene_seeds'] for r in current['sample_seeds']}
    for mode in current['groups']:
        baseline = mode.replace('A5-', 'A4-')
        count = int(mode.split('-')[1])
        if original['config']['candidates'][baseline] != count:
            raise ValueError('A4 reference candidate budget differs')
        paths = sorted((folder/baseline/'episodes').glob('*/episode.json'))
        values = [json.loads(p.read_text()) for p in paths]
        if (len(values) != len(expected) or {(r['scene_seed'], r['sample_seed']) for r in values} != expected
                or any(r['mode'] != baseline or r['runtime']['dtype'] != current['runtime']['dtype']
                       or r['runtime']['device'] != current['runtime']['device'] for r in values)):
            raise ValueError('A4 reference group incomplete or incompatible')
        rows[baseline] = values
        hashes[baseline] = {p.parent.name: sha256(p) for p in paths}
    return rows, dict(path=str(folder.resolve()), manifest_sha256=sha256(folder/'run.json'), episode_sha256=hashes)


def risk_probe_path(args, mode):
    """The probe checkpoint a risk mode loads, by its probe slot; None for every other mode."""
    if mode not in RISK_WEIGHTS:
        return None
    return str((args.risk_probe if RISK_PROBE_SLOT[mode] == 'v1' else args.risk_probe_v2).resolve())


def episode_jobs(args, mode, scenes):
    """One job per (sample seed, scene); only risk modes receive a drop-risk probe."""
    return [dict(mode=mode, policy=str(args.policy.resolve()), world_model=str(args.world_model.resolve()),
                 a4_cumulative_step=args.a4_cumulative_step,
                 wm_selection=str(args.wm_selection.resolve()) if args.wm_selection else None,
                 wm_evaluation_receipt=(str(args.wm_evaluation_receipt.resolve())
                                        if args.wm_evaluation_receipt else None),
                 risk_probe=risk_probe_path(args, mode), record=getattr(args, 'record_trajectories', False),
                 goals=str(args.goals.resolve()), device=args.device, scene=scene, sample_seed=sample,
                 target=4, horizon=args.horizon, video=i < args.videos, resume=args.resume,
                 folder=str((args.out/mode/'episodes'/f'scene-{scene}.sample-{sample}').resolve()))
            for sample in args.sample_seeds for i, scene in enumerate(scenes)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True, help='One locked goal actor for every group')
    parser.add_argument('--world-model', type=Path, required=True)
    parser.add_argument('--goals', type=Path, required=True)
    parser.add_argument('--official-policy', type=Path, help='Optional provenance for the original actor, not executed')
    parser.add_argument('--experiment-plan', type=Path, help='Frozen integration plan, checked against this evaluation')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--scenes', type=int, nargs='+')
    source.add_argument('--scene-file', type=Path)
    parser.add_argument('--groups', choices=MODES, nargs='+', default=['A1', 'A2', 'A3'])
    parser.add_argument('--a4-cumulative-step', type=int, default=150000,
                        help='Explicit A4 EMA checkpoint step; default is the original final 150k')
    parser.add_argument('--reference-run', type=Path, help='Completed matched-condition 100k A2 evaluation directory')
    parser.add_argument('--reference-launch', type=Path, help='Verified launch.json for legacy references missing GPU metadata')
    parser.add_argument('--wm-selection', type=Path, help='A5 completed shared WM selection.json receipt')
    parser.add_argument('--wm-evaluation-receipt', type=Path,
                        help='Explicit user-requested intermediate WM identity; leaves original selection unchanged')
    parser.add_argument('--risk-probe', type=Path, help='Drop-risk probe checkpoint for risk groups using probe v1')
    parser.add_argument('--risk-probe-v2', type=Path, help='Drop-risk probe checkpoint for risk groups using probe v2')
    parser.add_argument('--sample-seeds', type=int, nargs='+', default=[0, 2, 3])
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Skip atomically completed episodes; retry partial episodes')
    parser.add_argument('--horizon', type=int, default=1795)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--gpus', default='0', help='Logical GPU indices within inherited CUDA_VISIBLE_DEVICES')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--videos', type=int, default=1, help='First N scenes per group, for each sample seed')
    parser.add_argument('--record-trajectories', action='store_true',
                        help='D groups only: save trajectory.npz (frame latents, raw executed blocks) per episode')
    args = parser.parse_args(argv)
    if args.reference_launch and not args.reference_run:
        parser.error('--reference-launch requires --reference-run')
    a5 = all(mode.startswith('A5-') for mode in args.groups)
    if any(mode.startswith('A5-') for mode in args.groups) and not a5:
        parser.error('Run A5 groups separately with their shared selected WM')
    if a5 and not args.wm_selection:
        parser.error('A5 requires --wm-selection')
    if args.wm_evaluation_receipt and not a5:
        parser.error('--wm-evaluation-receipt requires only A5 groups')
    for slot, flag, value in (('v1', '--risk-probe', args.risk_probe), ('v2', '--risk-probe-v2', args.risk_probe_v2)):
        if any(RISK_PROBE_SLOT.get(mode) == slot for mode in args.groups) != (value is not None):
            parser.error(f'{flag} is required by and only valid with risk groups that use probe {slot}')
    distill = all(mode in DISTILL_MODES for mode in args.groups)
    if args.record_trajectories and not distill:
        parser.error('--record-trajectories is only valid with D groups')
    if any(mode in DISTILL_MODES for mode in args.groups) and not distill:
        parser.error('Run v3 D groups separately: they load a v3 actor checkpoint')
    if args.reference_run and not (a5 or all(mode.startswith('A4-') for mode in args.groups)):
        parser.error('Reference reuse requires only A4 groups or only A5 groups')
    scenes = scene_list(args)
    if (args.horizon < 1 or args.workers < 1 or args.videos < 0 or len(set(args.groups)) != len(args.groups)
            or len(set(args.sample_seeds)) != len(args.sample_seeds) or min(args.sample_seeds) < 0):
        parser.error('Invalid horizon/workers/videos or duplicate groups/sample seeds')
    gpus = [int(value) for value in args.gpus.split(',')]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if (not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus)
            or (args.device == 'cuda' and visible and max(gpus) >= len(visible.split(',')))):
        parser.error('GPU indices must refer to the inherited visible devices')
    if args.resume and not (args.out/'run.json').is_file():
        parser.error('--resume requires the original run.json')
    if args.out.exists() and (not args.out.is_dir() or (any(args.out.iterdir()) and not args.resume)):
        parser.error('Use a new empty output directory')
    from assignment.training.data.signals import scene_split
    if any(scene_split(seed) != args.split for seed in scenes):
        parser.error('Scene list does not match the requested existing scene split')
    with np.load(args.goals) as goals:
        required = {'seeds', 'sub_frames', 'sub_count', 'init_frames'}
        if not required <= set(goals.files) or not set(scenes) <= set(goals['seeds'].tolist()):
            parser.error('Goals must contain official init frames and dense subgoals for every scene')
    from assignment.training.training.goal_policy import load_goal_policy, validate_a4_checkpoint
    from assignment.training.training.jepa import amp_dtype
    from assignment.training.training.train_goal_policy import code_identity, sha256
    import torch
    if distill:
        from assignment.training.training.distill_policy import load_v3_policy
        policy, training_info = load_v3_policy(args.policy)
    else:
        policy, training_info = load_goal_policy(args.policy)
    if any(mode.startswith('A4-') for mode in args.groups):
        validate_a4_checkpoint(training_info, args.a4_cumulative_step)
    wm_info = None
    if a5:
        from assignment.training.training.jepa import load_model
        from assignment.training.training.onpolicy_a5 import validate_a5_wm
        validate_a4_checkpoint(training_info, 120000)
        wm, wm_info = load_model(args.world_model)
        validate_a5_wm(wm, wm_info, args.policy, args.world_model, args.wm_selection, args.wm_evaluation_receipt)
        del wm
    actor_config, actor_interface = vars(policy.cfg), policy.interface()
    del policy
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(code=code_identity(), groups=args.groups, scene_seeds=scenes, sample_seeds=args.sample_seeds,
                    split=args.split, policy_seed='scene_seed + 1000000 * sample_seed',
                    models={key: dict(path=str(path.resolve()), sha256=sha256(path)) if path else None for key, path in
                            (('world_model', args.world_model), ('goal_actor', args.policy),
                             ('official_actor', args.official_policy), ('goals', args.goals))},
                    actor_config=actor_config, actor_interface=actor_interface,
                    training_source=dict(step=training_info.get('step'), cumulative_step=training_info.get('cumulative_step'),
                                         wandb=training_info.get('wandb'), init_policy=training_info.get('init_policy')),
                    config=dict(candidates=CANDIDATES,
                                planning_horizons=PLANNING_HORIZONS,
                                trajectory_specs=TRAJECTORY_SPECS,
                                generate=16, execute=1, n_steps=10,
                                lag=0, switch_tau=.25, next_goal_weight=.25, score_epsilon=1e-8,
                                action_handling='unnormalize, clip to [-1,1], renormalize for WM/history',
                                goal_switch='real observation only; strict distance < tau * reference_gap',
                                A2='min over future blocks 1..16',
                                T1='normalized arrival distance + 0.05 * arrival/H + 0.25 * terminal distance',
                                T2='normalized arrival distance + 0.05 * arrival/H + 0.50 * terminal distance',
                                T1_L4='T1 with 0.25 * mean normalized distance over blocks 13..16',
                                T1_H8='T1 with 0.25 * normalized distance at block 8',
                                T1_H12='T1 with 0.25 * normalized distance at block 12',
                                A4_32_HOLD=('A4-32 until two consecutive real observations satisfy the final-goal '
                                            'threshold; then minimize the late-four mean'),
                                A4_32_LOCAL_HOLD=('A4-32 until two consecutive real observations satisfy the final-goal '
                                                  'threshold; then require four locally safe blocks and minimize '
                                                  'first-block wrist RMS; exit after two misses'),
                                T1_L4_HOLD=('T1-L4 until two consecutive real observations satisfy the final-goal '
                                            'threshold; then minimize the late-four mean'),
                                A3='eligible q<1 over blocks 1..15; q+0.25*r; otherwise A2',
                                ORACLE_LATENT=('diagnostic: execute all 32 A4-32 candidates in a restored simulator '
                                               'copy for <=16 blocks (stop at horizon/time limit/success/physics '
                                               'error), encode the real frame after each block, choose the minimum '
                                               'true latent distance to the active goal; WM pick logged only'),
                                ORACLE_TASK=('diagnostic: same branches; lexicographic official success inside the '
                                             'branch, then hands-free tower count at branch end, then ORACLE_LATENT '
                                             'cost; earliest tie'),
                                BRANCH_LOG=('data collection, not a planner: execute the unchanged A4-32 pick; at '
                                            'decisions with index % 3 == 0 or a real tower count >= 3, also run the '
                                            'ORACLE branches for the same 32 candidates and save per-block real '
                                            'latents, distances, tower counts, WM predictions and actions to '
                                            'branches.npz'),
                                distill_modes=DISTILL_MODES, record_trajectories=args.record_trajectories,
                                D1=('v3 distilled actor alone, no WM: one sample per decision from Gaussian noise '
                                    '(D1-RANDOM) or a fixed zero tensor (D1-ZERO), first block executed; the actor '
                                    'also sees its last three executed blocks (clipped, renormalized)'),
                                D_32=('v3 distilled actor, 32 samples from Gaussian noise per decision, ranked by the '
                                      'frozen WM with the A4-32 rule (min imagined distance to the active goal over '
                                      'blocks 1..16, earliest tie); first block of the pick executed; history is the '
                                      'executed blocks'),
                                D_32_BRANCH_LOG=('data collection, not a planner: the unchanged D-32 pick, with '
                                                 'BRANCH_LOG branches and branches.npz for its 32 candidates'),
                                D_32_END=('the D-32 candidates ranked like the course baseline planner: smallest '
                                          'imagined distance to the active goal at the last block (16), earliest tie'),
                                D_execute=('<D1-RANDOM or D-32>-X<k>: the base mode\'s sample and pick, but blocks '
                                           '1..k of the picked chunk are executed before the next sample (open '
                                           'loop); every block\'s frame is still observed (goal index, actor '
                                           'history, WM context). <base>-XMIN: k is the pick\'s nearest imagined '
                                           'block (1..16, earliest tie) under the D-32 rule; D1-RANDOM-XMIN has the '
                                           'WM roll out its one sample for that. decisions counts executed blocks, '
                                           'plans counts samples'),
                                execute_modes=EXECUTE_MODES,
                                D_actor_history=('v3: the last three executed blocks; v3-FH: the latents of the last '
                                                 'three observed frames and the last eight executed blocks (see '
                                                 'actor_interface)'),
                                risk_weights=RISK_WEIGHTS, risk_modes=RISK_MODES,
                                RISK=('A4-32-RISK<w>: minimum WM distance over blocks 1..16 divided by the active '
                                      'reference gap, plus w x the maximum drop-risk probe probability over '
                                      'imagined blocks 4/8/12/16 (probe input: float16 latent minus the active goal '
                                      'and minus the current observation latent); earliest tie. A4-32-FRISK<w>: '
                                      'the same, but only while the final goal is active; before it, exactly the '
                                      'A4-32 pick (the probe still runs and is logged). -V2: probe v2'),
                                oracle_timing='decision time includes simulator branches; not comparable to A4-32',
                                tie_break='earliest candidate', decision_timing='CUDA synchronized; excludes reset/render/video',
                                call_units='encoder batches; policy sample calls / velocity forwards; predictor autoregressive steps'),
                    task=dict(horizon=args.horizon, target_count=4, terminate_on_ground=False, resolution=128),
                    runtime=dict(device=args.device, gpus=gpus, workers=args.workers, videos=args.videos,
                                 gpu=torch.cuda.get_device_name(gpus[0]) if args.device == 'cuda' else None,
                                 dtype=str(amp_dtype()) if args.device == 'cuda' else 'torch.float32',
                                 versions={name: version(name) for name in ('torch', 'numpy', 'mujoco', 'imageio')}))
    probes = {key: path for key, path in (('risk_probe', args.risk_probe), ('risk_probe_v2', args.risk_probe_v2))
              if path is not None}
    for key, path in probes.items():
        from assignment.training.planning.drop_risk import load_probe
        _, probe_meta = load_probe(path)
        manifest['models'][key] = dict(path=str(path.resolve()), sha256=sha256(path), meta=probe_meta)
    if args.experiment_plan:
        plan = json.loads(args.experiment_plan.read_text(encoding='utf-8'))
        for key in ('scene_seeds', 'sample_seeds'):
            if plan[key] != manifest[key]:
                raise ValueError(f'Frozen experiment has different {key}')
        if (not set(args.groups) <= set(plan['groups']) or args.horizon != plan['horizon']
                or args.workers != plan['workers'] or args.videos != plan['videos']):
            raise ValueError('Frozen experiment groups/task/runtime differ')
        for key in ('goal_actor', 'world_model', 'goals', *probes):
            if plan['models'][key]['sha256'] != manifest['models'][key]['sha256']:
                raise ValueError(f'Frozen experiment has different {key}')
        manifest['experiment'] = dict(path=str(args.experiment_plan.resolve()),
                                      sha256=sha256(args.experiment_plan), plan=plan)
    if any(mode.startswith('A4-') for mode in args.groups):
        manifest['training_source']['evaluation_checkpoint'] = dict(
            cumulative_step=args.a4_cumulative_step,
            rule='final_step_ema' if args.a4_cumulative_step == 150000 else 'user_selected_intermediate_ema',
            original_training_selection=training_info.get('checkpoint_selection'))
    reference_rows = None
    reference_groups = []
    manifest['reference'] = None
    if a5:
        manifest['training_source']['wm'] = wm_info['a5']
        manifest['models']['wm_selection'] = dict(path=str(args.wm_selection.resolve()), sha256=sha256(args.wm_selection))
        if args.wm_evaluation_receipt:
            manifest['models']['wm_evaluation_receipt'] = dict(
                path=str(args.wm_evaluation_receipt.resolve()), sha256=sha256(args.wm_evaluation_receipt))
            manifest['training_source']['wm_evaluation'] = json.loads(args.wm_evaluation_receipt.read_text())
    if args.reference_run and a5:
        reference_rows, manifest['reference'] = load_a4_reference(args.reference_run, manifest, wm_info)
        reference_groups = list(reference_rows)
    elif args.reference_run:
        reference_rows, manifest['reference'] = load_a2_reference(args.reference_run, manifest, args.reference_launch)
        reference_rows = {'A2': reference_rows}
        reference_groups = ['A2']
    if args.resume:
        validate_resume(json.loads((args.out/'run.json').read_text(encoding='utf-8')), manifest)
    else:
        write_json(args.out/'run.json', manifest)
    with (args.out/'attempts.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(start_utc=datetime.now(timezone.utc).isoformat(), resume=args.resume,
                                     slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                                     restart_count=os.environ.get('SLURM_RESTART_COUNT', '0')))+'\n')
    ctx = mp.get_context('spawn')
    results = dict(reference_rows) if reference_rows is not None else {}
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), gpus, args.device)) as pool:
        for mode in args.groups:
            jobs = episode_jobs(args, mode, scenes)
            results[mode] = []
            for result in pool.map(run_episode, jobs):
                results[mode].append(result)
                print(json.dumps(dict(stage='episode', mode=mode, scene=result['scene_seed'], sample=result['sample_seed'],
                                      peak=result['peak_boxes'], final=result['final_boxes'],
                                      reused=result.pop('_reused', False))), flush=True)
            write_json(args.out/mode/'summary.json', summarize(results[mode]))
    write_json(args.out/'summary.json', dict(groups={mode: summarize(rows) for mode, rows in results.items()},
                                            paired_comparisons=paired_comparisons(results),
                                            reference_groups=reference_groups,
                                            wall_s=time.perf_counter()-start, wall_scope='current_attempt'))
    print(json.dumps(dict(stage='done', output=str(args.out))), flush=True)


if __name__ == '__main__':
    main()
