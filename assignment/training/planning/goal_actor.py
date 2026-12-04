"""Frozen goal actor deployment and reproducible candidate-selection variants."""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.goal_policy import HORIZON, load_goal_policy, validate_a4_checkpoint
from assignment.training.training.jepa import amp_dtype, load_model
from assignment.training.planning.variants import (
    BRANCH_LOG_MODES, BRANCH_MODES, CANDIDATES, D_END_MODE, DISTILL_DIRECT_MODES, DISTILL_MODES, EXECUTE_MODES,
    FINAL_GATED_RISK, MODES, ORACLE_MODES, PLANNING_HORIZONS, RISK_WEIGHTS, TRAJECTORY_SPECS,
)

SWITCH_TAU = .25
NEXT_GOAL_WEIGHT = .25
ARRIVAL_TIME_WEIGHT = .05
HOLD_CONFIRMATIONS = 2
HOLD_EXIT_CONFIRMATIONS = 2
LOCAL_HOLD_BLOCKS = 4
SCORE_EPS = 1e-8


@dataclass
class Selection:
    best: int
    active_min: torch.Tensor
    nearest_block: torch.Tensor
    cost: torch.Tensor
    q: torch.Tensor | None = None
    r: torch.Tensor | None = None
    eligible: torch.Tensor | None = None
    arrival: torch.Tensor | None = None
    terminal: torch.Tensor | None = None
    retention: torch.Tensor | None = None
    risk: torch.Tensor | None = None
    risk_weight: float | None = None
    risk_active: bool | None = None
    wrist_rms: torch.Tensor | None = None
    action_rms: torch.Tensor | None = None
    retention_rule: str | None = None
    arrival_time_weight: float | None = None
    terminal_weight: float | None = None
    selection_rule: str = 'active_min'
    lookahead_used: bool = False
    fallback: str | None = None

    def trace(self):
        def values(tensor):
            if tensor is None:
                return None
            return tensor.detach().cpu().tolist()
        costs = self.cost.detach().cpu().tolist()
        trace = dict(selected_candidate=self.best, candidate_min_distance=values(self.active_min),
                     candidate_nearest_block=values(self.nearest_block),
                     candidate_arrival_block=values(self.arrival),
                     candidate_terminal_distance=values(self.terminal),
                     candidate_retention_distance=values(self.retention),
                     candidate_first_block_wrist_rms=values(self.wrist_rms),
                     candidate_first_block_action_rms=values(self.action_rms),
                     # Ineligible lookahead candidates have no selection cost, not JSON Infinity.
                     selection_cost=[v if np.isfinite(v) else None for v in costs],
                     q=values(self.q), r=values(self.r), eligible=values(self.eligible),
                     arrival_time_weight=self.arrival_time_weight, terminal_weight=self.terminal_weight,
                     retention_rule=self.retention_rule,
                     lookahead_used=self.lookahead_used, fallback=self.fallback,
                     selection_rule='active_first_lookahead' if self.lookahead_used else self.selection_rule)
        if self.risk is not None:
            trace.update(candidate_drop_risk=values(self.risk), risk_weight=self.risk_weight,
                         risk_active=self.risk_active, min_candidate=int(self.active_min.argmin()))
        return trace


def select_candidate(active_distances, mode, threshold, next_distances=None, next_threshold=None,
                     hold_active=False, first_block_actions=None, drop_risk=None, risk_active=True):
    """Pure selection over future distances; ties retain the earliest candidate.

    next_distances contains only each candidate's terminal distance to next goal.
    No observed state or real active index is changed here.
    drop_risk [N] is the learned probe's drop probability, required by and only valid for risk modes.
    risk_active=False (final-gated risk modes before the final goal) keeps A4-32's pick exactly and
    only logs the risk.
    """
    original_mode = mode
    hold_modes = ('A4-32-HOLD', 'A4-32-LOCAL-HOLD', 'A4-32-T1-L4-HOLD')
    if hold_active and original_mode not in hold_modes:
        raise ValueError('hold_active is only valid for a hold mode')
    if (drop_risk is not None) != (original_mode in RISK_WEIGHTS):
        raise ValueError('drop_risk is required by and only valid for a risk mode')
    if not risk_active and original_mode not in FINAL_GATED_RISK:
        raise ValueError('risk_active=False is only valid for a final-gated risk mode')
    if mode in ('A4-16', 'A4-32', 'A4-32-HOLD', 'A4-32-LOCAL-HOLD', 'A5-16', 'A5-32', 'D-32', *BRANCH_MODES):
        # Oracle modes log the unchanged A4-32 WM pick; the oracle choice is applied by the agent.
        # BRANCH-LOG modes execute that pick. D-32 ranks v3 candidates with the same A4-32 rule.
        mode = 'A2'
    horizon = PLANNING_HORIZONS.get(mode, HORIZON)
    if mode not in ('A2', 'A3', D_END_MODE, *TRAJECTORY_SPECS, *PLANNING_HORIZONS, *RISK_WEIGHTS):
        raise ValueError('Unknown candidate-selection mode')
    if (active_distances.ndim != 2 or active_distances.shape[1] != horizon
            or active_distances.shape[0] < 1 or not torch.isfinite(active_distances).all()
            or (active_distances < 0).any()):
        raise ValueError(f'Expected finite nonnegative future distances [N,{horizon}]')
    threshold = torch.as_tensor(threshold, device=active_distances.device, dtype=torch.float32)
    if threshold.numel() != 1 or not torch.isfinite(threshold).all() or (threshold < 0).any():
        raise ValueError('Invalid active goal threshold')
    minimum, nearest = active_distances.min(-1)
    selection = Selection(int(minimum.argmin()), minimum, nearest+1, minimum)
    if original_mode == D_END_MODE:
        # The course baseline's rule: the predicted final latent closest to the active goal.
        selection.cost = selection.terminal = active_distances[:, -1]
        selection.best = int(selection.cost.argmin())
        selection.selection_rule = 'baseline_final_latent'
        return selection
    if original_mode == 'A4-32-HOLD':
        if hold_active:
            # Preserve the released A4-32 selector until the final-goal latch.
            # Once latched, prefer candidates that remain close throughout the
            # last two imagined seconds instead of briefly touching the goal.
            selection.retention = active_distances[:, -4:].mean(-1)
            selection.terminal = active_distances[:, -1]
            selection.cost = selection.retention
            selection.best = int(selection.cost.argmin())
            selection.retention_rule = 'late4_mean'
            selection.selection_rule = 'active_hold_late4_mean'
        return selection
    if original_mode == 'A4-32-LOCAL-HOLD':
        if hold_active:
            if (first_block_actions is None or first_block_actions.shape !=
                    (len(active_distances), STRIDE*RAW_ACTION_DIM)
                    or not torch.isfinite(first_block_actions).all()):
                raise ValueError('Local HOLD requires finite first-block raw actions [N,125]')
            local = active_distances[:, :LOCAL_HOLD_BLOCKS]
            selection.retention = local.mean(-1)
            selection.retention_rule = 'first4_mean'
            selection.eligible = (local < threshold).all(-1)
            actions = first_block_actions.reshape(-1, STRIDE, RAW_ACTION_DIM)
            selection.wrist_rms = actions[:, :, :3].square().mean((1, 2)).sqrt()
            selection.action_rms = actions.square().mean((1, 2)).sqrt()
            if selection.eligible.any():
                selection.cost = selection.wrist_rms.masked_fill(~selection.eligible, float('inf'))
                best_wrist = selection.cost.min()
                tied = selection.eligible & (selection.wrist_rms == best_wrist)
                tie_cost = selection.action_rms.masked_fill(~tied, float('inf'))
                selection.best = int(tie_cost.argmin())
                selection.selection_rule = 'local_hold_safe_min_wrist'
            else:
                selection.cost = selection.retention
                selection.best = int(selection.cost.argmin())
                selection.selection_rule = 'local_hold_first4_mean_fallback'
                selection.fallback = 'no_safe_local_candidate'
        return selection
    if mode in RISK_WEIGHTS:
        # Matches the offline screen: min distance in reference-gap units plus w x drop risk.
        if (drop_risk.shape != minimum.shape or not torch.isfinite(drop_risk).all()
                or (drop_risk < 0).any() or (drop_risk > 1).any()):
            raise ValueError('Expected one drop probability in [0, 1] per candidate')
        gap = threshold/SWITCH_TAU
        selection.risk, selection.risk_weight = drop_risk, RISK_WEIGHTS[mode]
        selection.risk_active = bool(risk_active)
        if not risk_active:
            # Gate closed: A4-32's own pick and cost (the earliest minimum distance).
            selection.selection_rule = 'active_min_risk_gate_closed'
            return selection
        selection.cost = minimum/gap.clamp_min(SCORE_EPS)+RISK_WEIGHTS[mode]*drop_risk.float()
        selection.best = int(selection.cost.argmin())
        selection.selection_rule = 'min_plus_drop_risk'
        return selection
    if mode in PLANNING_HORIZONS:
        selection.cost = active_distances[:, -1]
        selection.best = int(selection.cost.argmin())
        selection.terminal = selection.cost
        selection.selection_rule = 'horizon_terminal'
        return selection
    if mode in TRAJECTORY_SPECS:
        # Match the independently screened PARCC trajectory score. Distances are
        # normalized by the reference gap so the fixed time term has consistent
        # meaning across active goals. T2 is the predeclared stronger terminal-
        # retention variant; it differs from T1 only in terminal weight.
        gap = threshold/SWITCH_TAU
        # Preserve Ruiming's original numerical floor; Emoo used 1e-8.
        gap_epsilon = 1e-6 if mode == 'A4-16-RUIMING' else SCORE_EPS
        normalized = active_distances/gap.clamp_min(gap_epsilon)
        time_cost = ARRIVAL_TIME_WEIGHT*torch.arange(
            1, HORIZON+1, device=normalized.device, dtype=normalized.dtype)/HORIZON
        arrival_objective = normalized+time_cost
        arrival_value, arrival = arrival_objective.min(-1)
        retention_rule, terminal_weight = TRAJECTORY_SPECS[mode]
        if retention_rule == 'block8':
            retention = normalized[:, 7]
            retention_raw = active_distances[:, 7]
        elif retention_rule == 'block12':
            retention = normalized[:, 11]
            retention_raw = active_distances[:, 11]
        elif retention_rule == 'late4_mean':
            retention = normalized[:, -4:].mean(-1)
            retention_raw = active_distances[:, -4:].mean(-1)
        else:
            retention = normalized[:, -1]
            retention_raw = active_distances[:, -1]
        if hold_active:
            selection.cost = retention
            selection.selection_rule = 'trajectory_hold_late4_mean'
        else:
            selection.cost = arrival_value+terminal_weight*retention
            selection.selection_rule = ('trajectory_arrival_terminal' if retention_rule == 'block16'
                                        else 'trajectory_arrival_retention')
        selection.best = int(selection.cost.argmin())
        selection.arrival = arrival+1
        selection.terminal = active_distances[:, -1]
        selection.retention = retention_raw
        selection.retention_rule = retention_rule
        selection.arrival_time_weight = ARRIVAL_TIME_WEIGHT
        selection.terminal_weight = terminal_weight
        return selection
    if mode == 'A2':
        return selection
    if next_distances is None:
        if next_threshold is not None:
            raise ValueError('next_threshold requires next_distances')
        selection.fallback = 'last_goal'
        return selection
    if (next_distances.shape != minimum.shape or not torch.isfinite(next_distances).all()
            or (next_distances < 0).any() or next_threshold is None):
        raise ValueError('Expected finite terminal distances and next goal threshold')
    next_threshold = torch.as_tensor(next_threshold, device=active_distances.device, dtype=torch.float32)
    if next_threshold.numel() != 1 or not torch.isfinite(next_threshold).all() or (next_threshold < 0).any():
        raise ValueError('Invalid next goal threshold')
    selection.q = active_distances[:, :HORIZON-1].min(-1).values/threshold.clamp_min(SCORE_EPS)
    selection.r = next_distances/next_threshold.clamp_min(SCORE_EPS)
    selection.eligible = selection.q < 1
    if not selection.eligible.any():
        selection.fallback = 'no_eligible'
        return selection
    selection.cost = (selection.q+NEXT_GOAL_WEIGHT*selection.r).masked_fill(~selection.eligible, float('inf'))
    selection.best = int(selection.cost.argmin())
    selection.lookahead_used = True
    return selection


class GoalActorAgent:
    """step(tiled RGB) -> exactly one [5,25] raw block; always observe before replanning.

    The actor sees normalized current/active-goal latents only. World-model
    context and goal distances stay in the original frozen latent coordinates.
    last_trace is JSON-serializable and contains no full latent/action tensors.
    """

    def __init__(self, policy_path, device='cuda', mode='A1', world_model=None, seed=0,
                 a4_cumulative_step=150000, wm_selection=None, wm_evaluation_receipt=None, risk_probe=None):
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        self.device = torch.device(device)
        self.mode = mode
        if mode in DISTILL_MODES:
            from assignment.training.training.distill_policy import load_v3_policy
            self.policy, self.info = load_v3_policy(policy_path, self.device)
        else:
            self.policy, self.info = load_goal_policy(policy_path, self.device)
        if mode.startswith('A4-'):
            validate_a4_checkpoint(self.info, a4_cumulative_step)
        if mode.startswith('A5-'):
            validate_a4_checkpoint(self.info, 120000)
        wm_path = Path(world_model or self.info['encoder'])
        if not wm_path.is_file():
            raise FileNotFoundError(f'Pass world_model with the frozen encoder checkpoint: {wm_path}')
        self.encoder, self.wm_info = load_model(wm_path, self.device)
        if mode.startswith('A5-'):
            from assignment.training.training.onpolicy_a5 import validate_a5_wm
            validate_a5_wm(self.encoder, self.wm_info, policy_path, wm_path, wm_selection, wm_evaluation_receipt)
        self.policy.eval().requires_grad_(False)
        self.encoder.eval().requires_grad_(False)
        if (self.encoder.cfg.dim != self.policy.cfg.latent_dim
                or self.encoder.cfg.action_dim != self.policy.cfg.action_dim or self.encoder.cfg.proprio_dim):
            raise ValueError('World-model and goal actor dimensions/modalities disagree')
        self.risk_probe = self.risk_probe_info = None
        if mode in RISK_WEIGHTS:
            if risk_probe is None:
                raise ValueError('Risk modes require the trained drop-risk probe')
            from assignment.training.planning.drop_risk import load_probe
            self.risk_probe, self.risk_probe_info = load_probe(risk_probe, self.device)
            if self.risk_probe.dim != self.encoder.cfg.dim:
                raise ValueError('Drop-risk probe and world-model latent dimensions disagree')
        elif risk_probe is not None:
            raise ValueError('risk_probe is only used by risk modes')
        self.candidates = CANDIDATES[mode]
        self.planning_horizon = PLANNING_HORIZONS.get(mode, HORIZON)
        # Open-loop chunk modes select like their base mode and execute `execute` blocks of the pick per sample;
        # 'min' (XMIN) executes through the pick's nearest imagined block, scored with the D-32 rule.
        base, self.execute = EXECUTE_MODES.get(mode, (mode, 1))
        self.select_mode = 'D-32' if self.execute == 'min' else base
        if self.execute != 'min' and not 1 <= self.execute <= HORIZON:
            raise ValueError('Executed blocks must be within the generated chunk')
        self.generate, self.n_steps, self.lag = HORIZON, 10, 0
        self.tau, self.lookahead_weight = SWITCH_TAU, NEXT_GOAL_WEIGHT
        self._amp_dtype = amp_dtype() if self.device.type == 'cuda' else torch.float32
        self.z_mean = self._stat('z_mean', self.policy.cfg.latent_dim)
        self.z_std = self._stat('z_std', self.policy.cfg.latent_dim, positive=True)
        self.a_mean = self._stat('action_mean', STRIDE*RAW_ACTION_DIM)
        self.a_std = self._stat('action_std', STRIDE*RAW_ACTION_DIM, positive=True)
        for key, actual in (('action_mean', self.a_mean), ('action_std', self.a_std)):
            if key in self.wm_info:
                expected = torch.as_tensor(self.wm_info[key], device=self.device, dtype=torch.float32)
                if expected.shape == (RAW_ACTION_DIM,):
                    expected = expected.repeat(STRIDE)
                if not torch.equal(actual, expected):
                    raise ValueError(f'Actor and world-model {key} disagree')
        self.generator = torch.Generator(self.device).manual_seed(seed)
        self.oracle = None
        self.reset()

    def attach_oracle(self, oracle):
        """Oracle and BRANCH-LOG modes only: a BranchOracle bound to this episode's simulator (None detaches)."""
        if self.mode not in BRANCH_MODES:
            raise ValueError('Only oracle modes execute simulator branches')
        self.oracle = oracle

    def _padded(self, items, slots, width, n):
        """The last `slots` items, oldest first, left-padded with zeros; a validity mask; both expanded to n."""
        missing = slots-len(items)
        values = torch.stack([torch.zeros(width, device=self.device)]*missing+list(items))
        valid = torch.tensor([False]*missing+[True]*len(items), device=self.device)
        return values[None].expand(n, -1, -1), valid[None].expand(n, -1)

    def _stat(self, name, size, positive=False):
        value = torch.tensor(self.info[name], dtype=torch.float32, device=self.device)
        if value.shape != (size,) or not torch.isfinite(value).all() or (positive and (value <= 0).any()):
            raise ValueError(f'Invalid actor {name}')
        return value

    def _autocast(self):
        return torch.autocast('cuda', self._amp_dtype) if self.device.type == 'cuda' else nullcontext()

    def _sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    @torch.inference_mode()
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        encoded = None
        if goal_frames is not None:
            goals, init = np.asarray(goal_frames), np.asarray(init_frame)
            if (init_frame is None or goals.ndim != 4 or len(goals) == 0
                    or init.shape != goals.shape[1:] or goals.shape[-1] != 3
                    or goals.dtype != np.uint8 or init.dtype != np.uint8):
                raise ValueError('Expected nonempty uint8 goal RGB frames and matching official init_frame')
            encoded = self._encode(np.concatenate([init[None], goals]))
            if not torch.isfinite(encoded).all():
                raise ValueError('Nonfinite reference latents')
        elif init_frame is not None:
            raise ValueError('init_frame requires goal_frames')
        if seed is not None:
            self.generator.manual_seed(int(seed))
        self.frames, self.executed, self.index = [], [], 0
        self.history = []  # v3 only: normalized executed blocks of the last decisions (actor.ACTIONS), oldest first
        self.past_frames = []  # v3-FH only: raw observed latents of the last actor.FRAMES decisions, oldest first
        self.trajectory_latents, self.trajectory_actions = [], []  # v3 only: per-decision frame latent, raw block
        self.hold_streak, self.hold_exit_streak, self.hold_latched = 0, 0, False
        # The picked chunk (raw and normalized blocks), its candidate, how many blocks to execute and the next one.
        self.chunk = None
        self.goals = self.gap = self.thresholds = self.last_trace = None
        self.decision = 0
        self.setup_calls = dict(encoder=int(encoded is not None), policy=0, predictor=0)
        self.total_calls = dict(encoder=0, policy=0, policy_velocity=0, action_encoder=0, wm_rollout=0, predictor=0)
        self._oracle_expected = None
        self.branch_records = []
        if self.mode in BRANCH_MODES:
            self.total_calls.update(oracle_branches=0, oracle_control_steps=0, oracle_frames=0)
        if self.mode in RISK_WEIGHTS:
            self.total_calls['risk_probe'] = 0
        if encoded is not None:
            self.goals = encoded[1:]
            self.gap = (encoded[1:]-encoded[:-1]).square().sum(-1)
            self.thresholds = SWITCH_TAU*self.gap

    def _advance_goal(self, current):
        switches = []
        while self.index < len(self.goals)-1:
            distance = (current-self.goals[self.index]).square().sum()
            if not distance < self.thresholds[self.index]:
                break
            switches.append(dict(previous=self.index, active=self.index+1,
                                 distance=float(distance), threshold=float(self.thresholds[self.index])))
            self.index += 1
        return switches

    def _oracle_choice(self, raw, active, wm_pick, wm_choice, encode_batch=64):
        """Replace the WM pick with the simulator oracle's pick; keep the WM fields for comparison."""
        from assignment.training.planning.oracle import select_oracle, trace_fields
        if self.oracle is None:
            raise RuntimeError('Oracle modes require attach_oracle(BranchOracle(env, horizon)) for every episode')

        def encode(frames):
            return torch.cat([self._encode(frames[i:i+encode_batch])
                              for i in range(0, len(frames), encode_batch)]).cpu().numpy()
        self._sync()
        started = time.perf_counter()
        n = len(raw)
        outcome = self.oracle.evaluate(raw.reshape(n, HORIZON, STRIDE, RAW_ACTION_DIM).cpu().numpy(), encode)
        latents = torch.from_numpy(outcome.latents).to(self.device)
        distances = (latents-active).square().sum(-1)
        selection = select_oracle(self.mode, distances, outcome)
        if not outcome.available[selection.best, 0]:
            raise AssertionError('Oracle pick must have a real first-block frame')
        self._oracle_expected = latents[selection.best, 0].clone()
        self._sync()
        calls = dict(oracle_branches=n, oracle_control_steps=int(outcome.executed_steps.sum()),
                     oracle_frames=int(outcome.available.sum()))
        choice = dict(wm_choice, **trace_fields(self.mode, selection, outcome, wm_pick))
        return selection.best, choice, calls, time.perf_counter()-started

    def _branch_log(self, raw, normalized, active, wm_pick, wm_choice, wm_distances, imagined, encode_batch=64):
        """BRANCH-LOG modes: keep the WM pick (A4-32 or D-32); at scheduled decisions also branch and record
        all candidates."""
        from assignment.training.planning.oracle import branch_record, should_branch
        if self.oracle is None:
            raise RuntimeError('BRANCH-LOG requires attach_oracle(BranchOracle(env, horizon)) for every episode')
        count_before = self.oracle.count_now()
        if not should_branch(self.decision, count_before):
            return dict(wm_choice, branch_logged=False), dict(oracle_branches=0), 0.

        def encode(frames):
            return torch.cat([self._encode(frames[i:i+encode_batch])
                              for i in range(0, len(frames), encode_batch)]).cpu().numpy()
        self._sync()
        started = time.perf_counter()
        n = len(raw)
        outcome = self.oracle.evaluate(raw.reshape(n, HORIZON, STRIDE, RAW_ACTION_DIM).cpu().numpy(), encode)
        latents = torch.from_numpy(outcome.latents).to(self.device)
        if outcome.available[wm_pick, 0]:
            self._oracle_expected = latents[wm_pick, 0].clone()
        fields, record = branch_record(
            outcome, (latents-active).square().sum(-1), wm_pick, decision=self.decision,
            active_index=self.index, goal_threshold=float(self.thresholds[self.index]),
            hold_before=int(self.oracle.task_env.hold), current=self.frames[-1], context=self.frames,
            past=self.executed[-(len(self.frames)-1):] if len(self.frames) > 1 else [],
            context_size=self.encoder.cfg.context, actions=normalized, imagined=imagined,
            wm_distances=wm_distances)
        self.branch_records.append(record)
        self._sync()
        calls = dict(oracle_branches=n, oracle_control_steps=int(outcome.executed_steps.sum()),
                     oracle_frames=int(outcome.available.sum()))
        return dict(wm_choice, branch_logged=True, **fields), calls, time.perf_counter()-started

    @torch.inference_mode()
    def trajectory(self, final_frame, executed_steps):
        """Cache-layout record of a D1 episode: float16 latents of frames 0..n and the n full raw blocks.

        Frame k is the observation after k blocks (STRIDE*k control steps); n = executed_steps // STRIDE.
        If the episode stopped on a block boundary, frame n is the final observation, encoded here.
        Otherwise decision n observed frame n and its block was cut short, so it is not a label.
        """
        if self.mode not in DISTILL_MODES:
            raise ValueError('Only D modes record self-imitation trajectories')
        n, decisions = executed_steps//STRIDE, len(self.trajectory_latents)
        if executed_steps < 1 or decisions != -(-executed_steps//STRIDE):
            raise AssertionError('Decisions and executed control steps disagree')
        if executed_steps % STRIDE == 0:
            final = self._encode(np.asarray(final_frame)[None])[0].float().cpu().numpy().astype(np.float16)
            latents = self.trajectory_latents[:n]+[final]
        else:
            latents = self.trajectory_latents[:n+1]
        actions = (np.stack(self.trajectory_actions[:n]) if n
                   else np.zeros((0, STRIDE*RAW_ACTION_DIM), np.float32))
        return np.stack(latents), actions.astype(np.float32)

    @torch.inference_mode()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call reset(goal_frames, init_frame, seed) before step')
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError('Expected a tiled uint8 RGB observation')
        self._sync()
        start = time.perf_counter()
        z = self._encode(frame[None])[0]
        self._sync()
        encoded_at = time.perf_counter()
        if not torch.isfinite(z).all():
            raise ValueError('Nonfinite observation latent')
        realized = None
        if self._oracle_expected is not None:
            # The real first block must reproduce the branch frame it was chosen from.
            realized = float((z-self._oracle_expected).square().sum())
            self._oracle_expected = None
        previous = self.index
        switches = self._advance_goal(z)
        active = self.goals[self.index]
        observed_distance = (z-active).square().sum()
        hold_entered = hold_exited = False
        if self.mode in ('A4-32-HOLD', 'A4-32-LOCAL-HOLD', 'A4-32-T1-L4-HOLD'):
            close_to_final = self.index == len(self.goals)-1 and observed_distance < self.thresholds[self.index]
            if self.mode == 'A4-32-LOCAL-HOLD' and self.hold_latched:
                self.hold_exit_streak = 0 if close_to_final else self.hold_exit_streak+1
                if self.hold_exit_streak >= HOLD_EXIT_CONFIRMATIONS:
                    self.hold_latched, hold_exited = False, True
                    self.hold_streak = self.hold_exit_streak = 0
            else:
                self.hold_streak = self.hold_streak+1 if close_to_final else 0
                if not self.hold_latched and self.hold_streak >= HOLD_CONFIRMATIONS:
                    self.hold_latched, hold_entered = True, True
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        planned = self.chunk is None or self.chunk['next'] >= self.chunk['length']
        oracle_s = None
        if planned:
            n = self.candidates
            raw, normalized, selected, choice, calls, policy_s, predictor_s, oracle_s = self._plan(z, active)
            # XMIN: through the pick's nearest imagined block (1-based); the remaining blocks are dropped.
            length = choice['candidate_nearest_block'][selected] if self.execute == 'min' else self.execute
            self.chunk = dict(raw=raw[selected], normalized=normalized[selected], selected=selected,
                              length=int(length), next=0)
        else:
            # Open-loop chunk: the next block of the last pick, without a new sample or WM rollout.
            n, policy_s, predictor_s = 0, 0., 0.
            calls = dict(encoder=1, policy=0, policy_velocity=0, action_encoder=0, wm_rollout=0, predictor=0)
            choice = dict(selected_candidate=self.chunk['selected'], selection_rule='chunk', selection_cost=None,
                          candidate_min_distance=None, candidate_nearest_block=None,
                          q=None, r=None, eligible=None, lookahead_used=False, fallback=None)
        chunk_block = self.chunk['next']
        self.chunk['next'] += 1
        raw_block, normalized_block = self.chunk['raw'][chunk_block], self.chunk['normalized'][chunk_block]
        block = raw_block.reshape(STRIDE, RAW_ACTION_DIM).cpu().numpy().copy()
        if self.encoder.cfg.context > 1:
            self.executed = (self.executed+[normalized_block.clone()])[-(self.encoder.cfg.context-1):]
        if self.mode in DISTILL_MODES:
            self.history = (self.history+[normalized_block.float().clone()])[-self.policy.ACTIONS:]
            if self.policy.FRAMES:
                self.past_frames = (self.past_frames+[z.float().clone()])[-self.policy.FRAMES:]
            # Self-imitation record: the observed frame latent (float16, like the latent cache) and the raw
            # clipped block returned for execution, in cache layout.
            self.trajectory_latents.append(z.float().cpu().numpy().astype(np.float16))
            self.trajectory_actions.append(raw_block.float().cpu().numpy().copy())
        for key, count in calls.items():
            self.total_calls[key] += count
        self.last_trace = dict(
            decision=self.decision, mode=self.mode, active_index_before=previous, active_index=self.index,
            next_index=self.index+1 if self.index+1 < len(self.goals) else None,
            goal_distance=float(observed_distance), goal_threshold=float(self.thresholds[self.index]),
            next_goal_threshold=float(self.thresholds[self.index+1]) if self.index+1 < len(self.goals) else None,
            switches=switches, candidates=n, generated_blocks=HORIZON, execute_blocks=self.chunk['length'],
            planned=planned, chunk_block=chunk_block, imagined_blocks=self.planning_horizon,
            hold_streak=self.hold_streak, hold_exit_streak=self.hold_exit_streak,
            hold_latched=self.hold_latched, hold_entered=hold_entered, hold_exited=hold_exited,
            calls=calls, **choice,
            timings_s=dict(encoder=encoded_at-start, policy=policy_s, predictor=predictor_s))
        if self.mode in BRANCH_MODES:
            self.last_trace['oracle_realized_block1_error'] = realized
            self.last_trace['timings_s']['oracle'] = oracle_s
        self._sync()
        self.last_trace['timings_s']['total'] = time.perf_counter()-start
        self.decision += 1
        return block

    def _plan(self, z, active):
        """Sample the candidates and pick one: raw and normalized chunks [N,16,125], pick, trace fields, calls and
        the policy, predictor and oracle seconds."""
        n = self.candidates
        current = ((z-self.z_mean)/self.z_std)[None, None].expand(n, 1, -1)
        goal = ((active-self.z_mean)/self.z_std)[None, None].expand(n, 1, -1)
        oracle_s = None
        self._sync()
        policy_start = time.perf_counter()
        with self._autocast():
            if self.mode in DISTILL_MODES:
                history, valid = self._padded(self.history, self.policy.ACTIONS, STRIDE*RAW_ACTION_DIM, n)
                past = {}
                if self.policy.FRAMES:
                    seen = [(f-self.z_mean)/self.z_std for f in self.past_frames]
                    frames, frames_valid = self._padded(seen, self.policy.FRAMES, self.policy.cfg.latent_dim, n)
                    past = dict(frames=frames, frames_valid=frames_valid)
                blocks = self.policy.sample(current, goal, history, valid, init=DISTILL_MODES[self.mode],
                                            steps=HORIZON, n_steps=10, generator=self.generator, **past)
            else:
                blocks = self.policy.sample(current, goal, steps=HORIZON, n_steps=10, lag=0, generator=self.generator)
        self._sync()
        policy_end = time.perf_counter()
        if blocks.shape != (n, HORIZON, STRIDE*RAW_ACTION_DIM) or not torch.isfinite(blocks).all():
            raise ValueError('Actor returned invalid action chunks')
        raw = (blocks.float()*self.a_std+self.a_mean).clamp(-1, 1)
        # WM predicts the bounded actions that would actually be executed.
        normalized = (raw-self.a_mean)/self.a_std
        calls = dict(encoder=1, policy=1, policy_velocity=10, action_encoder=0, wm_rollout=0, predictor=0)
        predictor_s = 0.
        if self.mode == 'A1' or self.mode in DISTILL_DIRECT_MODES:
            selected = 0
            choice = dict(selected_candidate=0, selection_rule='direct', selection_cost=None,
                          candidate_min_distance=None, candidate_nearest_block=None,
                          q=None, r=None, eligible=None, lookahead_used=False, fallback=None)
        else:
            past = self.executed[-(len(self.frames)-1):] if len(self.frames) > 1 else []
            future = normalized[:, :self.planning_horizon]
            actions = torch.cat([torch.stack(past)[None].expand(n, -1, -1), future], 1) if past else future
            self._sync()
            predictor_start = time.perf_counter()
            with self._autocast():
                imagined = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(actions), self.planning_horizon)
            self._sync()
            predictor_s = time.perf_counter()-predictor_start
            distances = (imagined.float()-active).square().sum(-1)
            next_distances = next_threshold = None
            if self.mode == 'A3' and self.index+1 < len(self.goals):
                next_distances = (imagined[:, -1].float()-self.goals[self.index+1]).square().sum(-1)
                next_threshold = self.thresholds[self.index+1]
            drop_risk, risk_active = None, True
            if self.mode in RISK_WEIGHTS:
                # Final-gated modes still run (and log) the probe before the final goal.
                drop_risk = self.risk_probe(imagined.float(), active, z)
                calls['risk_probe'] = 1
                risk_active = self.mode not in FINAL_GATED_RISK or self.index == len(self.goals)-1
            selection = select_candidate(distances, self.select_mode, self.thresholds[self.index],
                                         next_distances, next_threshold, hold_active=self.hold_latched,
                                         first_block_actions=raw[:, 0], drop_risk=drop_risk,
                                         risk_active=risk_active)
            selected, choice = selection.best, selection.trace()
            calls.update(action_encoder=1, wm_rollout=1, predictor=self.planning_horizon)
            if self.mode in ORACLE_MODES:
                selected, choice, oracle_calls, oracle_s = self._oracle_choice(raw, active, selected, choice)
                calls.update(oracle_calls)
            elif self.mode in BRANCH_LOG_MODES:
                choice, oracle_calls, oracle_s = self._branch_log(raw, normalized, active, selected, choice,
                                                                  distances, imagined)
                calls.update(oracle_calls)
        return raw, normalized, selected, choice, calls, policy_end-policy_start, predictor_s, oracle_s
