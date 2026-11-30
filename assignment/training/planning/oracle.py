"""Simulator-oracle candidate selection: an upper-bound diagnostic, not a deployable planner.

At every decision the same 32 actor candidates that A4-32 ranks with the frozen
WM are also executed open loop in a restored copy of the simulator. A real frame
is rendered after every block and encoded with the same frozen encoder.

* ``A4-32-ORACLE-LATENT`` keeps the A4-32 score (minimum over future blocks of
  the squared distance to the active goal) but uses these real latents instead
  of the WM rollout. Its gap to A4-32 bounds what any WM improvement can gain
  under this score, this actor and this candidate budget.
* ``A4-32-ORACLE-TASK`` ranks the same branches by simulator outcome first:
  official success reached inside the branch, then the hands-free tower count
  at the branch end, then the ORACLE-LATENT cost. Its gap to ORACLE-LATENT
  bounds what a better score or value function can gain with this actor.

Both modes still run the WM rollout and log its pick, so every decision also
records how often the WM agrees with each oracle at states the oracle visits.
Physics, controller state, score history and the task wrapper's success
counter are restored after every decision; the normal evaluation loop then
executes only the selected first block. Each branch stops at the episode
horizon, at the simulator time limit, at official success or at a physics
error, exactly where the real episode would stop.
"""
from dataclasses import dataclass

import numpy as np

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.variants import ORACLE_MODES

ORACLE_LATENT, ORACLE_TASK = ORACLE_MODES
RULES = {ORACLE_LATENT: 'oracle_true_latent_min', ORACLE_TASK: 'oracle_task_lexicographic'}
REGRET_EPS = 1e-8
# BRANCH-LOG schedule: every third decision, plus every decision once three boxes are stacked
# (the retention phase the score screen is about).
BRANCH_EVERY = 3
BRANCH_ALWAYS_FROM_COUNT = 3


@dataclass
class BranchOutcome:
    latents: np.ndarray          # [N, B, D] float32, NaN where a block was not reached
    available: np.ndarray        # [N, B] bool
    executed_steps: np.ndarray   # [N] control steps actually simulated
    executable: np.ndarray       # [N] no physics error before the first block ends (early success counts)
    success: np.ndarray          # [N] official success (hold counter) reached inside the branch
    success_step: np.ndarray     # [N] control step of success within the branch, -1 if none
    end_count: np.ndarray        # [N] hands-free tower count after the last simulated step
    min_count: np.ndarray        # [N] lowest tower count seen during the branch
    errors: list                 # [N] physics error message or None
    count_before: int            # tower count at the decision state
    budget_steps: int            # control steps every branch may use
    block_count: np.ndarray = None      # [N, B] int8 tower count at each reached block's last step, -1 if unreached
    block_released: np.ndarray = None   # [N, B] bool hands free at that step
    block_min_count: np.ndarray = None  # [N, B] int8 lowest tower count during the block, -1 if unreached


class BranchOracle:
    """Executes candidate plans from the current state of one StackTaskEnv, then restores it."""

    def __init__(self, task_env, horizon):
        self.task_env, self.horizon = task_env, int(horizon)

    def progress(self, row):
        from assignment.training.data.signals import tower
        env = self.task_env
        count = int(tower(row, env.goal, env.half)[0].sum())
        return count, bool(np.asarray(row['object_hand_contacts']).sum() == 0)

    def count_now(self):
        return self.progress(self.task_env.env.history[-1])[0]

    def budget(self, blocks):
        env, sim = self.task_env, self.task_env.env
        return int(min(blocks*STRIDE, self.horizon-env.steps, sim.max_steps-sim.elapsed_steps))

    def evaluate(self, raw, encode):
        """raw: clipped actions [N, B, STRIDE, 25]; encode: uint8 frames [M, H, W, 3] -> [M, D]."""
        from assignment.training.data.collect_goal_onpolicy import restore, snapshot
        raw = np.asarray(raw, np.float32)
        if raw.ndim != 4 or raw.shape[2:] != (STRIDE, RAW_ACTION_DIM) or len(raw) < 1:
            raise ValueError(f'Expected candidate actions [N,B,{STRIDE},{RAW_ACTION_DIM}]')
        if not np.isfinite(raw).all() or np.abs(raw).max() > 1:
            raise ValueError('Oracle branches execute only finite actions clipped to [-1, 1]')
        env = self.task_env
        sim = env.env
        if sim.status != 'running':
            raise RuntimeError('Oracle branches require a running simulator')
        n, blocks = raw.shape[:2]
        budget = self.budget(blocks)
        if budget < 1:
            raise RuntimeError('No control steps remain for oracle branches')
        first_block = min(STRIDE, budget)
        target = env.start_count+env.task.target_count
        count_before, _ = self.progress(sim.history[-1])
        executed = np.zeros(n, np.int32)
        success, success_step = np.zeros(n, bool), np.full(n, -1, np.int32)
        end_count, min_count = np.full(n, count_before, np.int32), np.full(n, count_before, np.int32)
        errors, frames, owners = [None]*n, [], []
        block_count, block_min = np.full((n, blocks), -1, np.int8), np.full((n, blocks), -1, np.int8)
        block_released = np.zeros((n, blocks), bool)
        saved = snapshot(sim)
        try:
            for candidate in range(n):
                restore(sim, saved)
                hold, count = env.hold, count_before
                actions = raw[candidate].reshape(-1, RAW_ACTION_DIM)[:budget]
                for k, action in enumerate(actions):
                    try:
                        sim.step(action)
                    except RuntimeError as error:
                        errors[candidate] = str(error) or type(error).__name__
                        break
                    executed[candidate] = k+1
                    count, released = self.progress(sim.history[-1])
                    min_count[candidate] = min(min_count[candidate], count)
                    block = k//STRIDE
                    low = block_min[candidate, block]
                    block_min[candidate, block] = count if low < 0 else min(low, count)
                    # Same consecutive-step rule as StackTaskEnv.step, continued from the real counter.
                    hold = hold+1 if count >= target and released else 0
                    reached = hold >= env.task.success_hold_steps
                    stopped = sim.status != 'running'
                    if reached or stopped or (k+1) % STRIDE == 0 or k+1 == len(actions):
                        frames.append(np.concatenate(list(sim.render()), axis=1))
                        owners.append((candidate, block))
                        block_count[candidate, block], block_released[candidate, block] = count, released
                    if reached:
                        success[candidate], success_step[candidate] = True, k+1
                        break
                    if stopped:
                        break
                end_count[candidate] = count
        finally:
            restore(sim, saved)
        if not frames:
            raise RuntimeError('oracle_no_executable_candidate')
        encoded = np.asarray(encode(np.stack(frames)), np.float32)
        if encoded.ndim != 2 or len(encoded) != len(frames) or not np.isfinite(encoded).all():
            raise ValueError('Oracle encoder returned invalid latents')
        latents = np.full((n, blocks, encoded.shape[1]), np.nan, np.float32)
        available = np.zeros((n, blocks), bool)
        for (candidate, block), latent in zip(owners, encoded):
            latents[candidate, block] = latent
            available[candidate, block] = True
        # Only a physics error before the first block ends rules a candidate out. A branch that reaches
        # official success inside its first block stops early but is a legitimate (best) choice: the
        # real episode would terminate at the same step.
        failed_early = np.array([error is not None for error in errors]) & (executed < first_block)
        executable = available.any(-1) & ~failed_early
        # A block cut short by a physics error has no frame: report its counts as unreached too.
        block_min[~available] = -1
        return BranchOutcome(latents, available, executed, executable, success, success_step, end_count,
                             min_count, errors, int(count_before), budget, block_count, block_released, block_min)


@dataclass
class OracleSelection:
    best: int
    latent_pick: int
    task_pick: int
    latent_cost: list            # per candidate, None when not executable
    nearest_block: list          # 1-based block of the true minimum, None when not executable


def select_oracle(mode, distances, outcome):
    """distances: true squared goal distances [N, B] (values where unavailable are ignored).

    Ties keep the earliest candidate, as in every other planner mode.
    """
    import torch
    if mode not in ORACLE_MODES:
        raise ValueError('Unknown oracle mode')
    available = torch.as_tensor(outcome.available, device=distances.device)
    if distances.shape != available.shape:
        raise ValueError('Oracle distances must match branch availability [N,B]')
    executable = torch.as_tensor(outcome.executable, device=distances.device)
    if not bool(executable.any()):
        raise RuntimeError('oracle_no_executable_candidate')
    masked = distances.float().masked_fill(~available, float('inf'))
    if not torch.isfinite(masked[available]).all() or bool((masked[available] < 0).any()):
        raise ValueError('Oracle distances must be finite and nonnegative where available')
    cost, nearest = masked.min(-1)
    cost = cost.masked_fill(~executable, float('inf'))
    latent_pick = int(cost.argmin())
    values = cost.cpu().tolist()
    keys = [(not bool(outcome.success[n]), -int(outcome.end_count[n]), values[n], n)
            for n in range(len(values)) if bool(outcome.executable[n])]
    task_pick = min(keys)[-1]
    usable = outcome.executable
    return OracleSelection(latent_pick if mode == ORACLE_LATENT else task_pick, latent_pick, task_pick,
                           [v if usable[n] else None for n, v in enumerate(values)],
                           [int(b)+1 if usable[n] else None for n, b in enumerate(nearest.cpu().tolist())])


def trace_fields(mode, selection, outcome, wm_pick):
    """JSON-safe per-decision record; overrides the WM-based selection fields."""
    def drop(pick):
        return bool(outcome.end_count[pick] < outcome.count_before)
    return dict(
        selected_candidate=selection.best, selection_rule=RULES[mode], selection_cost=selection.latent_cost,
        wm_selected_candidate=int(wm_pick), oracle_latent_selected_candidate=selection.latent_pick,
        oracle_task_selected_candidate=selection.task_pick,
        candidate_true_min_distance=selection.latent_cost, candidate_true_nearest_block=selection.nearest_block,
        candidate_success=outcome.success.tolist(),
        candidate_success_step=[int(v) if v >= 0 else None for v in outcome.success_step.tolist()],
        candidate_end_count=outcome.end_count.tolist(), candidate_min_count=outcome.min_count.tolist(),
        candidate_executed_steps=outcome.executed_steps.tolist(), candidate_executable=outcome.executable.tolist(),
        candidate_error=list(outcome.errors), oracle_budget_steps=outcome.budget_steps,
        oracle_count_before=outcome.count_before,
        oracle_wm_pick_drops=drop(wm_pick), oracle_selected_drops=drop(selection.best))


SUM_KEYS = ('decisions', 'wm_agrees_latent', 'wm_agrees_task', 'latent_agrees_task', 'task_informative',
            'wm_pick_drops', 'latent_pick_drops', 'task_pick_drops', 'selected_drops',
            'wm_pick_misses_success', 'wm_task_count_gap', 'wm_latent_regret', 'regret_decisions',
            'non_executable_candidates', 'branch_errors', 'realized_checks', 'realized_error_sum')


def episode_summary(traces):
    """Per-episode sums; rates are computed after pooling decisions across episodes."""
    out = {key: 0 for key in SUM_KEYS}
    out.update(realized_error_max=None, oracle_seconds=0.)
    for trace in traces:
        executable = trace.get('candidate_executable')
        if executable is None or not any(executable):   # BRANCH-LOG decisions without branches
            continue
        wm, latent, task = (trace['wm_selected_candidate'], trace['oracle_latent_selected_candidate'],
                            trace['oracle_task_selected_candidate'])
        counts, before = trace['candidate_end_count'], trace['oracle_count_before']
        succeeded = trace['candidate_success']
        out['decisions'] += 1
        out['wm_agrees_latent'] += wm == latent
        out['wm_agrees_task'] += wm == task
        out['latent_agrees_task'] += latent == task
        outcomes = {(succeeded[n], counts[n]) for n, ok in enumerate(executable) if ok}
        out['task_informative'] += len(outcomes) > 1
        for key, pick in (('wm_pick_drops', wm), ('latent_pick_drops', latent), ('task_pick_drops', task),
                          ('selected_drops', trace['selected_candidate'])):
            out[key] += counts[pick] < before
        out['wm_pick_misses_success'] += succeeded[task] and not succeeded[wm]
        out['wm_task_count_gap'] += counts[task]-counts[wm]
        costs = [c for c, ok in zip(trace['candidate_true_min_distance'], executable) if ok]
        if len(costs) > 1 and executable[wm]:
            spread = float(np.std(costs, ddof=1))
            out['wm_latent_regret'] += (trace['candidate_true_min_distance'][wm]-min(costs))/(spread+REGRET_EPS)
            out['regret_decisions'] += 1
        out['non_executable_candidates'] += sum(not ok for ok in executable)
        out['branch_errors'] += sum(error is not None for error in trace['candidate_error'])
        error = trace.get('oracle_realized_block1_error')
        if error is not None:
            out['realized_checks'] += 1
            out['realized_error_sum'] += error
            out['realized_error_max'] = max(error, out['realized_error_max'] or 0.)
        out['oracle_seconds'] += trace['timings_s'].get('oracle', 0.)
    return out


def pooled_summary(rows):
    """Pool episode_summary dicts across episodes into decision-weighted rates."""
    total = {key: sum(row[key] for row in rows) for key in SUM_KEYS}
    maxima = [row['realized_error_max'] for row in rows if row['realized_error_max'] is not None]
    decisions = total['decisions']

    def rate(key, denominator=None):
        denominator = decisions if denominator is None else denominator
        return total[key]/denominator if denominator else None
    return dict(decisions=decisions,
                wm_agrees_latent=rate('wm_agrees_latent'), wm_agrees_task=rate('wm_agrees_task'),
                latent_agrees_task=rate('latent_agrees_task'), task_informative=rate('task_informative'),
                wm_pick_drop_rate=rate('wm_pick_drops'), latent_pick_drop_rate=rate('latent_pick_drops'),
                task_pick_drop_rate=rate('task_pick_drops'), selected_drop_rate=rate('selected_drops'),
                wm_pick_misses_success=total['wm_pick_misses_success'],
                mean_wm_task_count_gap=rate('wm_task_count_gap'),
                mean_wm_latent_regret=rate('wm_latent_regret', total['regret_decisions']),
                non_executable_candidates=total['non_executable_candidates'], branch_errors=total['branch_errors'],
                realized_block1_checks=total['realized_checks'],
                mean_realized_block1_error=rate('realized_error_sum', total['realized_checks']),
                max_realized_block1_error=max(maxima) if maxima else None,
                oracle_hours=sum(row['oracle_seconds'] for row in rows)/3600)


def should_branch(decision, count_before):
    """BRANCH-LOG schedule; a deterministic function of the decision index and real tower count."""
    return decision % BRANCH_EVERY == 0 or count_before >= BRANCH_ALWAYS_FROM_COUNT


def branch_record(outcome, distances, wm_pick, *, decision, active_index, goal_threshold, hold_before, current,
                  context, past, context_size, actions, imagined, wm_distances):
    """BRANCH-LOG: JSON trace fields (the A4-32 pick is kept) and the arrays one decision adds to branches.npz.

    distances: true squared distances [N, B] to the active goal (any value where unavailable).
    actions: normalized candidate actions [N, B, 125]; imagined / wm_distances: the WM rollout and the
    distances A4-32 ranked. Context and past are padded to the WM context; *_len gives the real size.
    """
    import torch
    selection = select_oracle(ORACLE_TASK, distances, outcome)
    fields = trace_fields(ORACLE_TASK, selection, outcome, wm_pick)
    for key in ('selected_candidate', 'selection_rule', 'selection_cost', 'oracle_selected_drops'):
        fields.pop(key)

    def array(value, dtype):
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
        return np.asarray(value).astype(dtype)
    n, blocks = outcome.available.shape
    dim = outcome.latents.shape[-1]
    if (tuple(actions.shape[:2]) != (n, blocks) or tuple(imagined.shape) != (n, blocks, dim)
            or tuple(wm_distances.shape) != (n, blocks) or not 1 <= len(context) <= context_size
            or len(past) != len(context)-1):
        raise ValueError('BRANCH-LOG record shapes disagree')
    ctx = np.zeros((context_size, dim), np.float32)
    ctx[:len(context)] = array(torch.stack(list(context)), np.float32)
    previous = np.zeros((context_size-1, actions.shape[-1]), np.float32)
    if len(past):
        previous[:len(past)] = array(torch.stack(list(past)), np.float32)
    true = np.where(outcome.available, array(distances, np.float32), np.nan).astype(np.float32)
    record = dict(
        decision=np.int32(decision), active_index=np.int16(active_index), goal_threshold=np.float32(goal_threshold),
        hold_before=np.int16(hold_before), count_before=np.int8(outcome.count_before),
        budget_steps=np.int16(outcome.budget_steps), wm_pick=np.int16(wm_pick),
        latent_pick=np.int16(selection.latent_pick), task_pick=np.int16(selection.task_pick),
        executable=outcome.executable.astype(bool), success=outcome.success.astype(bool),
        success_step=outcome.success_step.astype(np.int16), executed_steps=outcome.executed_steps.astype(np.int16),
        end_count=outcome.end_count.astype(np.int8), min_count=outcome.min_count.astype(np.int8),
        error=np.array([error is not None for error in outcome.errors]),
        available=outcome.available.astype(bool), block_count=outcome.block_count.astype(np.int8),
        block_released=outcome.block_released.astype(bool), block_min_count=outcome.block_min_count.astype(np.int8),
        true_distance=true, wm_distance=array(wm_distances, np.float32),
        real=outcome.latents.astype(np.float16), imagined=array(imagined, np.float16),
        actions=array(actions, np.float16), current=array(current, np.float32),
        context=ctx, context_len=np.int8(len(context)), past=previous, past_len=np.int8(len(past)))
    return fields, record


def save_branch_records(path, records, goals, thresholds):
    """Atomic per-episode branches.npz: one row per branched decision plus the episode's goal latents."""
    from pathlib import Path
    path = Path(path)
    if not records:
        raise ValueError('BRANCH-LOG episode has no branched decision')
    arrays = {key: np.stack([row[key] for row in records]) for key in records[0]}
    arrays['goals'] = np.asarray(goals, np.float32)
    arrays['thresholds'] = np.asarray(thresholds, np.float32)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)
    return dict(file=path.name, decisions=len(records), bytes=path.stat().st_size)
