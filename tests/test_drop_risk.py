"""A4-32-RISK* planner modes: selection rule, probe checkpoint parity with the offline screen, agent wiring."""
import importlib.util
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


def screen_module():
    spec = importlib.util.spec_from_file_location(
        'screen_scores', Path(__file__).resolve().parents[1]/'notes/v2/score-screen/screen_scores.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy_probe(path, dim=2):
    """Risk is high when a latent's first coordinate sits on the goal's (feature 0 = latent - goal)."""
    from assignment.training.planning.drop_risk import save_probe
    state = {'0.weight': torch.zeros(1, 2*dim), '0.bias': torch.tensor([10.]),
             '2.weight': torch.ones(1, 1), '2.bias': torch.tensor([-5.])}
    state['0.weight'][0, 0] = -1.
    save_probe(path, state, np.zeros(2*dim), np.ones(2*dim), 1, dict(note='toy'))


@unittest.skipIf(torch is None, 'torch is not installed')
class SelectionTests(unittest.TestCase):
    def test_risk_modes_add_weighted_risk_to_the_gap_normalized_minimum(self):
        from assignment.training.planning.goal_actor import select_candidate
        distances = torch.tensor([[4., 2., 3.], [5., 3., 4.], [9., 8., 7.]]).repeat(1, 6)[:, :16]
        risk = torch.tensor([.5, 0., 0.])
        # threshold .25 -> gap 1: normalized minima are 2, 3, 7
        a4 = select_candidate(distances, 'A4-32', .25)
        self.assertEqual(a4.best, 0)
        low = select_candidate(distances, 'A4-32-RISK1', .25, drop_risk=risk)
        self.assertEqual(low.best, 0)                   # 2 + .5 < 3
        np.testing.assert_allclose(low.cost.numpy(), [2.5, 3., 7.])
        high = select_candidate(distances, 'A4-32-RISK4', .25, drop_risk=risk)
        self.assertEqual(high.best, 1)                  # 2 + 2 > 3
        np.testing.assert_allclose(high.cost.numpy(), [4., 3., 7.])
        trace = high.trace()
        self.assertEqual((trace['selection_rule'], trace['risk_weight'], trace['min_candidate']),
                         ('min_plus_drop_risk', 4., 0))
        self.assertEqual(trace['candidate_drop_risk'], [.5, 0., 0.])
        json.dumps(trace, allow_nan=False)
        # gap normalization: threshold .5 -> gap 2 halves the distance term only
        np.testing.assert_allclose(select_candidate(distances, 'A4-32-RISK1', .5, drop_risk=risk).cost.numpy(),
                                   [1.5, 1.5, 3.5])
        self.assertEqual(select_candidate(distances, 'A4-32-RISK1', .5, drop_risk=risk).best, 0)   # earliest tie
        self.assertNotIn('candidate_drop_risk', a4.trace())

    def test_final_gate_keeps_the_a4_32_pick_until_it_opens(self):
        from assignment.training.planning.goal_actor import select_candidate
        distances = torch.tensor([[4., 2., 3.], [5., 3., 4.], [9., 8., 7.]]).repeat(1, 6)[:, :16]
        risk = torch.tensor([.5, 0., 0.])
        a4 = select_candidate(distances, 'A4-32', .25)
        closed = select_candidate(distances, 'A4-32-FRISK4', .25, drop_risk=risk, risk_active=False)
        self.assertEqual(closed.best, a4.best)
        np.testing.assert_array_equal(closed.cost.numpy(), a4.cost.numpy())
        trace = closed.trace()
        self.assertEqual((trace['selection_rule'], trace['risk_active'], trace['min_candidate']),
                         ('active_min_risk_gate_closed', False, 0))
        self.assertEqual(trace['candidate_drop_risk'], [.5, 0., 0.])
        opened = select_candidate(distances, 'A4-32-FRISK4', .25, drop_risk=risk)
        self.assertEqual((opened.best, opened.trace()['risk_active']), (1, True))
        np.testing.assert_allclose(opened.cost.numpy(), [4., 3., 7.])
        with self.assertRaises(ValueError):
            select_candidate(distances, 'A4-32-RISK4', .25, drop_risk=risk, risk_active=False)
        with self.assertRaises(ValueError):
            select_candidate(distances, 'A4-32', .25, risk_active=False)

    def test_risk_mode_table(self):
        from assignment.training.planning.variants import (
            CANDIDATES, FINAL_GATED_RISK, MODES, RISK_PROBE_SLOT, RISK_WEIGHTS)
        self.assertEqual(FINAL_GATED_RISK, {'A4-32-FRISK4', 'A4-32-FRISK16', 'A4-32-FRISK4-V2'})
        self.assertEqual({m for m, s in RISK_PROBE_SLOT.items() if s == 'v2'}, {'A4-32-RISK16-V2', 'A4-32-FRISK4-V2'})
        self.assertEqual((RISK_WEIGHTS['A4-32-FRISK4-V2'], RISK_WEIGHTS['A4-32-RISK16-V2']), (4., 16.))
        self.assertTrue(all(mode in MODES and CANDIDATES[mode] == 32 for mode in RISK_WEIGHTS))

    def test_risk_is_required_by_and_only_valid_for_risk_modes(self):
        from assignment.training.planning.goal_actor import select_candidate
        distances = torch.ones(3, 16)
        with self.assertRaises(ValueError):
            select_candidate(distances, 'A4-32-RISK4', .25)
        with self.assertRaises(ValueError):
            select_candidate(distances, 'A4-32', .25, drop_risk=torch.zeros(3))
        for bad in (torch.zeros(2), torch.tensor([0., 1.5, 0.]), torch.tensor([0., float('nan'), 0.])):
            with self.assertRaises(ValueError):
                select_candidate(distances, 'A4-32-RISK4', .25, drop_risk=bad)

    def test_pairs_compare_every_risk_group_with_a4_32(self):
        from assignment.training.planning.evaluate_goal_actor import paired_comparisons
        rows = lambda final: [dict(scene_seed=s, sample_seed=0, peak_boxes=final, final_boxes=final, success=False)
                              for s in (1, 2)]
        pairs = paired_comparisons({'A4-32': rows(1), 'A4-32-RISK1': rows(2), 'A4-32-RISK4': rows(3)})
        self.assertEqual(pairs['A4-32-RISK4_minus_A4-32']['metrics']['final_boxes']['difference'], 2.)
        self.assertEqual(pairs['A4-32-RISK4_minus_A4-32-RISK1']['metrics']['final_boxes']['difference'], 1.)
        self.assertNotIn('A4-32-RISK16_minus_A4-32', pairs)
        gated = paired_comparisons({'A4-32': rows(1), 'A4-32-FRISK4': rows(2), 'A4-32-FRISK4-V2': rows(4)})
        self.assertEqual(gated['A4-32-FRISK4-V2_minus_A4-32-FRISK4']['metrics']['final_boxes']['difference'], 2.)
        self.assertEqual(gated['A4-32-FRISK4_minus_A4-32']['metrics']['final_boxes']['difference'], 1.)


@unittest.skipIf(torch is None, 'torch is not installed')
class ProbeTests(unittest.TestCase):
    def test_saved_probe_reproduces_the_offline_screen_risk(self):
        from assignment.training.planning.drop_risk import load_probe
        ss = screen_module()
        rng = np.random.default_rng(0)
        dim, n = 3, 32
        features = rng.normal(size=(2000, 2*dim)).astype(np.float32)
        labels = features[:, 0] > .5
        predict = ss.train_probe(features, labels, epochs=2, hidden=16, min_steps=50)
        imagined = rng.normal(size=(n, len(ss.PROBE_BLOCKS), dim)).astype(np.float16)
        goal, current = rng.normal(size=dim).astype(np.float32), rng.normal(size=dim).astype(np.float32)
        row = dict(probe=dict(imagined=imagined, real=imagined, available=np.ones((n, 4), bool),
                              goal=goal.astype(np.float16), current=current.astype(np.float16)))
        expected = ss.candidate_risk(row, predict, 'imagined')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'probe.pt'
            ss.save_probe(path, predict, dict(heldout_block_auc_imagined=.8))
            probe, meta = load_probe(path)
        self.assertEqual(meta, dict(heldout_block_auc_imagined=.8))
        # The planner passes all 16 imagined blocks in float32; the probe picks blocks 4/8/12/16.
        full = torch.zeros(n, 16, dim)
        full[:, list(ss.PROBE_BLOCKS)] = torch.from_numpy(imagined.astype(np.float32))
        risk = probe(full, torch.from_numpy(goal), torch.from_numpy(current))
        np.testing.assert_allclose(risk.numpy(), expected, rtol=1e-5, atol=1e-6)
        self.assertGreater(float(expected.max()-expected.min()), .05)     # the comparison is not trivial
        self.assertEqual(probe.logit_shift, 0.)                            # v1-style checkpoint: no shift
        # A calibrated probe carries its logit shift into the checkpoint and the planner applies it.
        calibrated = ss.probe_predictor(predict.model, predict.mean, predict.std, predict.hidden, 2.)
        expected_cal = ss.candidate_risk(row, calibrated, 'imagined')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'probe-cal.pt'
            ss.save_probe(path, calibrated, {})
            probe_cal, _ = load_probe(path)
        self.assertEqual(probe_cal.logit_shift, 2.)
        risk_cal = probe_cal(full, torch.from_numpy(goal), torch.from_numpy(current))
        np.testing.assert_allclose(risk_cal.numpy(), expected_cal, rtol=1e-5, atol=1e-6)
        self.assertTrue((expected_cal < expected).all())

    def test_probe_rejects_wrong_shapes_and_formats(self):
        from assignment.training.planning.drop_risk import load_probe
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'probe.pt'
            toy_probe(path)
            probe, _ = load_probe(path)
            with self.assertRaises(ValueError):
                probe(torch.zeros(4, 8, 2), torch.zeros(2), torch.zeros(2))
            with self.assertRaises(ValueError):
                probe(torch.zeros(4, 16, 3), torch.zeros(3), torch.zeros(3))
            torch.save(dict(format='other'), path)
            with self.assertRaises(ValueError):
                load_probe(path)


@unittest.skipIf(torch is None, 'torch is not installed')
class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.wm_path = Path(self.temp.name)/'wm.pt'
        self.wm_path.write_bytes(b'mocked weights')
        self.probe_path = Path(self.temp.name)/'probe.pt'
        toy_probe(self.probe_path)
        self.probe_v2_path = Path(self.temp.name)/'probe-v2.pt'
        toy_probe(self.probe_v2_path)

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(latent_dim=2, action_dim=125, context=1, horizon=16)
            def sample(self, current, goal, *, steps, n_steps, lag, generator):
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
                prediction[0, :, 0] = 30.        # candidate 0 reaches the goal's x, and the probe flags it
                return prediction
        from assignment.training.training.goal_policy import A4_PARENT_SHA256
        info = dict(encoder=str(self.wm_path), z_mean=[0., 0.], z_std=[1., 1.],
                    action_mean=[0.]*125, action_std=[1.]*125, cumulative_step=120000, step=20000,
                    prior_optimizer_steps=100000, data=dict(include_tail=True),
                    init_policy=dict(sha256=A4_PARENT_SHA256), checkpoint_selection=dict(rule='final_step_ema'))
        patches = [mock.patch('assignment.training.planning.goal_actor.load_goal_policy', return_value=(Policy(), info)),
                   mock.patch('assignment.training.planning.goal_actor.load_model',
                              return_value=(WM(), dict(action_mean=[0.]*25, action_std=[1.]*25)))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def frame(value):
        return np.full((1, 1, 3), value, np.uint8)

    def agent(self, mode, probe=True, goals=(30, 60)):
        from assignment.training.planning.goal_actor import GoalActorAgent
        agent = GoalActorAgent('goal.pt', 'cpu', mode=mode, world_model=self.wm_path, a4_cumulative_step=120000,
                               risk_probe=self.probe_path if probe else None)
        agent.reset(np.stack([self.frame(g) for g in goals]), self.frame(0), seed=4)
        return agent

    def test_final_gate_opens_only_under_the_final_goal(self):
        # Two goals: the first is active and the observation is far from it, so the gate stays closed.
        before = self.agent('A4-32-FRISK4')
        np.testing.assert_allclose(before.step(self.frame(0)), np.zeros((5, 25)), atol=1e-6)    # A4-32's pick
        trace = before.last_trace
        self.assertEqual((trace['active_index'], trace['risk_active'], trace['selected_candidate']), (0, False, 0))
        self.assertEqual(trace['selection_rule'], 'active_min_risk_gate_closed')
        self.assertGreater(trace['candidate_drop_risk'][0], .99)                                 # logged anyway
        self.assertEqual(trace['calls']['risk_probe'], 1)
        # One goal: it is the final goal from the start, so the risk term counts.
        final = self.agent('A4-32-FRISK4', goals=(30,))
        np.testing.assert_allclose(final.step(self.frame(0)), np.full((5, 25), .01), atol=1e-6)
        self.assertEqual((final.last_trace['risk_active'], final.last_trace['selected_candidate']), (True, 1))

    def test_risk_mode_avoids_the_flagged_candidate_and_logs_it(self):
        a4 = self.agent('A4-32', probe=False)
        np.testing.assert_allclose(a4.step(self.frame(0)), np.zeros((5, 25)), atol=1e-6)   # WM min: candidate 0
        agent = self.agent('A4-32-RISK4')
        block = agent.step(self.frame(0))
        np.testing.assert_allclose(block, np.full((5, 25), .01), atol=1e-6)               # candidate 1 runs
        trace = agent.last_trace
        self.assertEqual((trace['selected_candidate'], trace['min_candidate']), (1, 0))
        self.assertGreater(trace['candidate_drop_risk'][0], .99)
        self.assertLess(trace['candidate_drop_risk'][1], .01)
        # gap = 900 (goal 30 from the init frame 0): normalized minima 2500/900 and 2900/900
        self.assertAlmostEqual(trace['selection_cost'][1], 2900/900+4*trace['candidate_drop_risk'][1], places=4)
        self.assertEqual((trace['calls']['risk_probe'], agent.total_calls['risk_probe']), (1, 1))
        json.dumps(trace, allow_nan=False)
        self.assertEqual(agent.risk_probe_info, dict(note='toy'))

    def test_evaluator_jobs_build_agents_for_a4_32_and_risk_groups(self):
        # Regression: the evaluator once handed the probe to every group, so A4-32 refused to start.
        from assignment.training.planning import evaluate_goal_actor as ev
        folder = Path(self.temp.name)
        args = types.SimpleNamespace(policy=folder/'goal.pt', world_model=self.wm_path, a4_cumulative_step=120000,
                                     wm_selection=None, wm_evaluation_receipt=None, risk_probe=self.probe_path,
                                     risk_probe_v2=self.probe_v2_path,
                                     goals=folder/'goals.npz', device='cpu', horizon=100, videos=1, resume=False,
                                     sample_seeds=[0, 2], out=folder/'out')
        self.addCleanup(ev._agents.clear)
        v1, v2 = str(self.probe_path.resolve()), str(self.probe_v2_path.resolve())
        for mode, probe in (('A4-32', None), ('A4-32-RISK4', v1), ('A4-32-FRISK16', v1),
                            ('A4-32-RISK16-V2', v2), ('A4-32-FRISK4-V2', v2)):
            jobs = ev.episode_jobs(args, mode, [7, 8])
            self.assertEqual([(j['sample_seed'], j['scene'], j['video']) for j in jobs],
                             [(0, 7, True), (0, 8, False), (2, 7, True), (2, 8, False)])
            self.assertEqual({j['risk_probe'] for j in jobs}, {probe})
            agent = ev.make_agent(jobs[0])
            self.assertEqual(agent.mode, mode)
            self.assertEqual(agent.risk_probe is None, probe is None)

    def test_probe_is_required_by_and_only_valid_for_risk_modes(self):
        with self.assertRaisesRegex(ValueError, 'drop-risk probe'):
            self.agent('A4-32-RISK1', probe=False)
        with self.assertRaisesRegex(ValueError, 'only used by risk modes'):
            self.agent('A4-32')


if __name__ == '__main__':
    unittest.main()
