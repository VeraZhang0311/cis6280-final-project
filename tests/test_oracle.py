"""Simulator-oracle branches, selection rules, agent wiring and pooled diagnostics."""
from collections import deque
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None


def outcome(**overrides):
    from assignment.training.planning.oracle import BranchOutcome
    n, blocks = overrides.pop('n', 3), overrides.pop('blocks', 4)
    values = dict(latents=np.zeros((n, blocks, 2), np.float32), available=np.ones((n, blocks), bool),
                  executed_steps=np.full(n, blocks*5, np.int32), executable=np.ones(n, bool),
                  success=np.zeros(n, bool), success_step=np.full(n, -1, np.int32),
                  end_count=np.ones(n, np.int32), min_count=np.ones(n, np.int32), errors=[None]*n,
                  count_before=1, budget_steps=blocks*5)
    values.update(overrides)
    return BranchOutcome(**values)


@unittest.skipIf(torch is None, 'torch is not installed')
class SelectionTests(unittest.TestCase):
    def test_latent_oracle_is_a4_score_over_real_blocks_only(self):
        from assignment.training.planning.oracle import select_oracle
        distances = torch.full((3, 4), 5.)
        distances[0, 2], distances[1, 3], distances[2, 1] = .2, .1, .1
        available = np.ones((3, 4), bool)
        available[1, 3] = False          # unreached block cannot count
        result = select_oracle('A4-32-ORACLE-LATENT', distances, outcome(available=available))
        self.assertEqual(result.best, 2)
        self.assertEqual(result.latent_pick, 2)
        self.assertEqual(result.nearest_block, [3, 1, 2])
        self.assertAlmostEqual(result.latent_cost[1], 5.)
        tied = select_oracle('A4-32-ORACLE-LATENT', torch.ones(3, 4), outcome())
        self.assertEqual(tied.best, 0)

    def test_task_oracle_is_lexicographic_success_count_then_latent(self):
        from assignment.training.planning.oracle import select_oracle
        distances = torch.tensor([[1.], [2.], [3.], [.5]])
        data = outcome(n=4, blocks=1, end_count=np.array([2, 3, 3, 1]), success=np.array([False, False, False, False]))
        result = select_oracle('A4-32-ORACLE-TASK', distances, data)
        self.assertEqual((result.best, result.task_pick, result.latent_pick), (1, 1, 3))
        data.success[2] = True
        self.assertEqual(select_oracle('A4-32-ORACLE-TASK', distances, data).best, 2)
        data.executable[2] = False       # a branch that crashes in its first block is never chosen
        result = select_oracle('A4-32-ORACLE-TASK', distances, data)
        self.assertEqual(result.best, 1)
        self.assertIsNone(result.latent_cost[2])
        data.executable[:] = False
        with self.assertRaisesRegex(RuntimeError, 'no_executable'):
            select_oracle('A4-32-ORACLE-TASK', distances, data)
        with self.assertRaises(ValueError):
            select_oracle('A4-32', distances, data)


class FakeSim:
    """Counts follow 1 + cumulative action[0]; action[1] == .75 triggers a physics error."""

    def __init__(self):
        self.status, self.elapsed_steps, self.max_steps = 'running', 30, 1800
        self.value = 1.
        self.history = deque([dict(count=1, released=True)], maxlen=31)

    def step(self, action):
        if action[1] == .75:
            raise RuntimeError('Invalid physics state or warning')
        self.value += float(action[0])
        self.elapsed_steps += 1
        self.history.append(dict(count=int(round(self.value)), released=action[2] == 0))
        if self.elapsed_steps >= self.max_steps:
            self.status = 'finalizing'

    def render(self):
        return np.full((2, 1, 1, 3), self.elapsed_steps % 256, np.uint8)


def fake_snapshot(sim):
    return copy.deepcopy(dict(status=sim.status, elapsed_steps=sim.elapsed_steps, value=sim.value,
                              history=list(sim.history)))


def fake_restore(sim, saved):
    saved = copy.deepcopy(saved)
    sim.status, sim.elapsed_steps, sim.value = saved['status'], saved['elapsed_steps'], saved['value']
    sim.history.clear()
    sim.history.extend(saved['history'])


@unittest.skipIf(torch is None, 'torch is not installed')
class BranchTests(unittest.TestCase):
    def setUp(self):
        from assignment.training.planning.oracle import BranchOracle

        class Oracle(BranchOracle):
            def progress(self, row):
                return row['count'], row['released']
        self.sim = FakeSim()
        self.env = types.SimpleNamespace(env=self.sim, steps=30, hold=0, start_count=0,
                                         task=types.SimpleNamespace(target_count=4, success_hold_steps=10))
        self.oracle = Oracle(self.env, horizon=1795)
        for name, function in (('snapshot', fake_snapshot), ('restore', fake_restore)):
            patch = mock.patch(f'assignment.training.data.collect_goal_onpolicy.{name}', function)
            patch.start()
            self.addCleanup(patch.stop)
        self.encoded = []

    def encode(self, frames):
        self.encoded.append(len(frames))
        return frames[:, 0, 0, :2].astype(np.float32)

    def test_branches_record_real_blocks_errors_counts_and_restore_state(self):
        raw = np.zeros((3, 16, 5, 25), np.float32)
        raw[0, 2, :, 0] = .2                          # +1 box during block 3, kept to the end
        raw[1, 0, 2, 1] = .75                         # physics error inside the first block
        raw[2, 0, :, 0] = .2
        raw[2, 2, 1, 1] = .75                         # error during block 3 after gaining a box
        before = fake_snapshot(self.sim)
        result = self.oracle.evaluate(raw, self.encode)
        self.assertEqual(fake_snapshot(self.sim), before)
        self.assertEqual(result.executed_steps.tolist(), [80, 2, 11])
        self.assertEqual(result.executable.tolist(), [True, False, True])
        self.assertEqual(result.available.sum(-1).tolist(), [16, 0, 2])
        self.assertEqual(result.end_count.tolist(), [2, 1, 2])
        self.assertEqual(result.count_before, 1)
        self.assertIsNone(result.errors[0])
        self.assertIn('physics', result.errors[1])
        # Frames are rendered after every block: elapsed 35, 40, ...
        np.testing.assert_array_equal(result.latents[0, :, 0], np.arange(35, 111, 5))
        self.assertTrue(np.isnan(result.latents[2, 2:]).all())
        self.assertEqual(self.encoded, [18])

    def test_budget_stops_at_episode_horizon_and_success(self):
        self.env.steps = 1795-23
        raw = np.zeros((2, 16, 5, 25), np.float32)
        raw[1, 0, :3, 0] = 1.                         # four free boxes after the third step
        result = self.oracle.evaluate(raw, self.encode)
        self.assertEqual(result.budget_steps, 23)
        self.assertEqual(result.available[0].sum(), 5)  # 5, 10, 15, 20 and the final partial block
        self.assertEqual(result.latents[0, 4, 0], 30+23)
        self.assertFalse(result.success[0])
        self.assertTrue(result.success[1])
        self.assertEqual(result.success_step[1], 3+9)  # ten consecutive steps at or above the target
        self.assertEqual(result.executed_steps[1], 12)
        self.assertEqual(result.available[1].sum(), 3)  # steps 5, 10 and the success step 12
        self.assertEqual(result.end_count.tolist(), [1, 4])
        with self.assertRaises(ValueError):
            self.oracle.evaluate(raw*2, self.encode)  # never execute unclipped actions

    def test_success_counter_continues_from_the_real_wrapper(self):
        self.sim.value = 4.
        self.sim.history.append(dict(count=4, released=True))
        self.env.hold = 9
        result = self.oracle.evaluate(np.zeros((1, 16, 5, 25), np.float32), self.encode)
        self.assertEqual(result.success_step.tolist(), [1])
        self.assertEqual(result.available[0].tolist(), [True]+[False]*15)
        self.assertEqual(self.sim.elapsed_steps, 30)

    def test_success_inside_the_first_block_is_executable_and_preferred(self):
        # Regression (job 1575613): with the real hold counter at 7, every hands-free branch
        # succeeds after 3 steps. Such branches must stay selectable, not count as failures.
        from assignment.training.planning.oracle import select_oracle
        self.sim.value = 4.
        self.sim.history.append(dict(count=4, released=True))
        self.env.hold = 7
        raw = np.zeros((3, 16, 5, 25), np.float32)
        raw[1, :, :, 2] = 1.                          # keeps touching a box: the hold counter stays at 0
        raw[2, 0, 1, 1] = .75                         # physics error at step 2, before success
        result = self.oracle.evaluate(raw, self.encode)
        self.assertEqual(result.success.tolist(), [True, False, False])
        self.assertEqual(result.executed_steps.tolist(), [3, 80, 1])
        self.assertEqual(result.executable.tolist(), [True, True, False])
        distances = torch.tensor(np.where(result.available, 1., 0.), dtype=torch.float32)
        for mode in ('A4-32-ORACLE-TASK', 'A4-32-ORACLE-LATENT'):
            self.assertEqual(select_oracle(mode, distances, result).task_pick, 0)
        only = self.oracle.evaluate(np.zeros((2, 16, 5, 25), np.float32), self.encode)
        self.assertEqual(only.executable.tolist(), [True, True])  # all succeed early: no crash
        self.assertEqual(select_oracle('A4-32-ORACLE-LATENT', torch.zeros(2, 16), only).best, 0)

    def test_summary_pools_agreement_drops_and_regret(self):
        from assignment.training.planning.oracle import episode_summary, pooled_summary
        trace = dict(wm_selected_candidate=0, oracle_latent_selected_candidate=1, oracle_task_selected_candidate=1,
                     selected_candidate=1, candidate_executable=[True, True, False],
                     candidate_end_count=[0, 2, 1], oracle_count_before=1, candidate_success=[False, False, False],
                     candidate_true_min_distance=[3., 1., None], candidate_error=[None, None, 'boom'],
                     oracle_realized_block1_error=1e-6, timings_s=dict(oracle=2.))
        rows = [episode_summary([trace, dict(trace, wm_selected_candidate=1)])]
        pooled = pooled_summary(rows)
        self.assertEqual(pooled['decisions'], 2)
        self.assertEqual(pooled['wm_agrees_latent'], .5)
        self.assertEqual(pooled['wm_pick_drop_rate'], .5)
        self.assertEqual(pooled['selected_drop_rate'], 0.)
        self.assertEqual(pooled['task_informative'], 1.)
        self.assertEqual(pooled['mean_wm_task_count_gap'], 1.)
        self.assertAlmostEqual(pooled['mean_wm_latent_regret'], (2/np.std([3., 1.], ddof=1))/2, 5)
        self.assertEqual(pooled['non_executable_candidates'], 2)
        self.assertAlmostEqual(pooled['oracle_hours'], 4/3600)
        json.dumps(pooled, allow_nan=False)


@unittest.skipIf(torch is None, 'torch is not installed')
class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.wm_path = Path(self.temp.name)/'wm.pt'
        self.wm_path.write_bytes(b'mocked weights')

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(latent_dim=2, action_dim=125, context=1, horizon=16)
            def sample(self, current, goal, *, steps, n_steps, lag, generator):
                # Candidate n repeats action n/100, so the executed block identifies the pick.
                return (torch.arange(len(current)).float()/100)[:, None, None].expand(-1, 16, 125).clone()

        class WM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(dim=2, action_dim=125, context=3, proprio_dim=0)
                self.action_encoder = torch.nn.Identity()
            def encode(self, frames):
                red = frames[:, :, 0, 0, 0].float()
                return torch.stack([red, torch.zeros_like(red)], -1)
            def rollout(self, context, actions, steps):
                prediction = torch.full((len(context), steps, 2), 50.)
                prediction[0, :, 0] = 30.        # the WM always prefers candidate 0
                return prediction
        self.wm = WM()
        from assignment.training.training.goal_policy import A4_PARENT_SHA256
        info = dict(encoder=str(self.wm_path), z_mean=[0., 0.], z_std=[1., 1.],
                    action_mean=[0.]*125, action_std=[1.]*125, cumulative_step=120000, step=20000,
                    prior_optimizer_steps=100000, data=dict(include_tail=True),
                    init_policy=dict(sha256=A4_PARENT_SHA256), checkpoint_selection=dict(rule='final_step_ema'))
        patches = [mock.patch('assignment.training.planning.goal_actor.load_goal_policy', return_value=(Policy(), info)),
                   mock.patch('assignment.training.planning.goal_actor.load_model',
                              return_value=(self.wm, dict(action_mean=[0.]*25, action_std=[1.]*25)))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def frame(value):
        return np.full((1, 1, 3), value, np.uint8)

    def agent(self, mode):
        from assignment.training.planning.goal_actor import GoalActorAgent
        agent = GoalActorAgent('goal.pt', 'cpu', mode=mode, world_model=self.wm_path, a4_cumulative_step=120000)
        agent.reset(np.stack([self.frame(30), self.frame(60)]), self.frame(0), seed=4)
        return agent

    def test_oracle_overrides_wm_pick_logs_both_and_checks_realized_frame(self):
        agent = self.agent('A4-32-ORACLE-TASK')
        with self.assertRaisesRegex(RuntimeError, 'attach_oracle'):
            agent.step(self.frame(0))
        received = []

        class Oracle:
            def evaluate(self, raw, encode):
                received.append(raw.copy())
                n = len(raw)
                frames = np.full((n*16, 1, 1, 3), 7, np.uint8)
                latents = encode(frames).reshape(n, 16, 2)
                end = np.ones(n, np.int32)
                end[5] = 2                       # only candidate 5 adds a box in reality
                return outcome(n=n, blocks=16, latents=latents, end_count=end, min_count=end.copy())
        agent.attach_oracle(Oracle())
        block = agent.step(self.frame(0))
        np.testing.assert_allclose(block, np.full((5, 25), .05), atol=1e-6)
        trace = agent.last_trace
        self.assertEqual(received[0].shape, (32, 16, 5, 25))
        self.assertEqual((trace['selected_candidate'], trace['wm_selected_candidate']), (5, 0))
        self.assertEqual(trace['oracle_task_selected_candidate'], 5)
        self.assertEqual(trace['oracle_latent_selected_candidate'], 0)
        self.assertEqual(trace['selection_rule'], 'oracle_task_lexicographic')
        self.assertEqual(len(trace['candidate_min_distance']), 32)   # WM prediction kept for comparison
        self.assertIsNone(trace['oracle_realized_block1_error'])
        self.assertEqual(trace['calls']['oracle_branches'], 32)
        self.assertEqual(agent.total_calls['oracle_frames'], 32*16)
        json.dumps(trace, allow_nan=False)
        agent.step(self.frame(9))
        self.assertAlmostEqual(agent.last_trace['oracle_realized_block1_error'], 4.)
        np.testing.assert_allclose(agent.executed[-1].numpy(), np.full(125, .05), atol=1e-6)

    def test_latent_oracle_and_attach_guard(self):
        agent = self.agent('A4-32')
        with self.assertRaises(ValueError):
            agent.attach_oracle(object())
        self.assertNotIn('oracle_branches', agent.total_calls)
        agent.step(self.frame(0))
        self.assertNotIn('oracle_realized_block1_error', agent.last_trace)
        self.assertNotIn('oracle', agent.last_trace['timings_s'])


class ReportingTests(unittest.TestCase):
    def test_summary_and_pairs_include_oracle_groups(self):
        from assignment.training.planning.evaluate_goal_actor import paired_comparisons, summarize
        from assignment.training.planning.oracle import SUM_KEYS

        def episode(scene, peak, oracle=True):
            row = dict(scene_seed=scene, sample_seed=0, peak_boxes=peak, final_boxes=peak, success=False,
                       decision_times_s=[.1], calls=dict(predictor=1), decisions=1, lookahead_applicable=0,
                       eligible_nonempty=0, lookahead_used=0,
                       first_to_second=dict(at_risk=False, event=False, duration_s=None), first_reach_step={},
                       steps=10)
            if oracle:
                row['oracle'] = dict({key: 1 for key in SUM_KEYS}, realized_error_max=0., oracle_seconds=36.)
            return row
        base = [episode(1, 1, False), episode(2, 2, False)]
        latent, task = [episode(1, 2), episode(2, 2)], [episode(1, 3), episode(2, 3)]
        self.assertNotIn('oracle', summarize(base))
        self.assertEqual(summarize(latent)['oracle']['decisions'], 2)
        pairs = paired_comparisons({'A4-32': base, 'A4-32-ORACLE-LATENT': latent, 'A4-32-ORACLE-TASK': task})
        self.assertEqual(pairs['A4-32-ORACLE-LATENT_minus_A4-32']['metrics']['peak_boxes']['difference'], .5)
        self.assertEqual(pairs['A4-32-ORACLE-TASK_minus_A4-32-ORACLE-LATENT']['metrics']['peak_boxes']['difference'], 1.)


if __name__ == '__main__':
    unittest.main()
