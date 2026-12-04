"""v3 contracts: full-stack filter, history alignment, both sampling inits, checkpoints and the trainer.

Also the v3-FH actor (frames t-3..t-1 and eight action blocks), best-validation-loss selection and D-32-END.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None

SMALL = ['--dim', '16', '--depth', '2', '--heads', '2', '--mlp', '32']


class CacheFixture(unittest.TestCase):
    """Synthetic teacher cache: ep0/ep5 (train) and ep2 (val) are the low-noise full stacks."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache, self.latents = self.root/'cache', self.root/'latents'
        self.cache.mkdir()
        self.latents.mkdir()
        # (split, frames, control steps, sigma, placed): 0 and 5 are the only eligible train episodes.
        specs = [('train', 20, 90, .04, 4), ('train', 18, 85, None, 3), ('val', 19, 90, .02, 4),
                 ('test', 20, 95, 0., 4), ('train', 20, 95, .05, 4), ('train', 16, 75, .01, 4),
                 ('val', 12, 55, .0, 2)]
        episodes, start = [], 0
        for scene, (split, length, control, sigma, placed) in enumerate(specs):
            episodes.append(dict(episode_id=f'ep{scene}', scene_seed=scene, split=split, start=start, length=length,
                                 control_steps=control, sigma=sigma, placed=placed, outcome='x'))
            start += length
        self.index = dict(frames=start, stride=5, action_dim=125, action_mean=[.1]*25, action_std=[2.]*25,
                          episodes=episodes)
        (self.cache/'index.json').write_text(json.dumps(self.index))
        rng = np.random.default_rng(0)
        self.raw_z = rng.normal(size=(start, 4)).astype(np.float16)
        self.raw_actions = rng.uniform(-1, 1, size=(start, 125)).astype(np.float32)
        self.raw_z.tofile(self.latents/'latents.f16')
        self.raw_actions.tofile(self.cache/'actions.f32')
        (self.latents/'latents.json').write_text(json.dumps(dict(frames=start, dim=4, model='enc.pt',
                                                                 mean=[1.]*4, std=[2.]*4)))
        self.encoder = self.root/'encoder.pt'
        self.encoder.write_bytes(b'identity only')

    def data(self, split='train'):
        from assignment.training.training.distill_policy import SuccessHistoryData
        return SuccessHistoryData(self.cache, self.latents, split)

    def model(self, seed=0):
        from assignment.training.training.distill_policy import HistoryGoalPolicy, v3_config
        torch.manual_seed(seed)
        model = HistoryGoalPolicy(v3_config(latent_dim=4, dim=16, depth=2, heads=2, mlp=32))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0, .15)
        return model.eval()


@unittest.skipIf(torch is None, 'torch is not installed')
class DistillPolicyTests(CacheFixture):
    def test_only_low_noise_full_stacks_with_every_prestop_anchor(self):
        train, val = self.data(), self.data('val')
        self.assertEqual([e['episode_id'] for e in train.episodes], ['ep0', 'ep5'])
        self.assertEqual([e['episode_id'] for e in val.episodes], ['ep2'])
        # Pre-stop anchors: min(control//5, length-1) = 18 and 15 (tail included).
        np.testing.assert_array_equal(train.anchors, np.r_[np.arange(0, 18), np.arange(97, 112)])
        np.testing.assert_array_equal(train.anchor_start, np.r_[np.zeros(18), np.full(15, 97)])

    def test_history_is_the_previous_three_executed_blocks_within_the_episode(self):
        train = self.data()
        anchors = np.array([0, 1, 3, 17, 97, 99])
        history, valid = train.history_at(anchors)
        expected_valid = [[0, 0, 0], [0, 0, 1], [1, 1, 1], [1, 1, 1], [0, 0, 0], [0, 1, 1]]
        np.testing.assert_array_equal(valid.numpy(), np.array(expected_valid, bool))
        for row, anchor in enumerate(anchors):
            for slot in range(3):
                frame = anchor-3+slot
                want = (self.raw_actions[frame]-.1)/2 if expected_valid[row][slot] else np.zeros(125, np.float32)
                np.testing.assert_allclose(history[row, slot].numpy(), want, rtol=0, atol=1e-6)
        current, goal, hist, ok, actions, mask = train.batch_at([3, 99], [1, 4])
        np.testing.assert_array_equal(hist.numpy(), history.numpy()[[2, 5]])
        np.testing.assert_array_equal(current.numpy()[:, 0], (self.raw_z[[3, 99]].astype(np.float32)-1)/2)
        np.testing.assert_array_equal(goal.numpy()[:, 0], (self.raw_z[[4, 103]].astype(np.float32)-1)/2)
        self.assertEqual(tuple(actions.shape), (2, 16, 125))
        np.testing.assert_array_equal(mask.numpy()[0], np.arange(16) < 15)

    def test_padding_token_hides_invalid_history_and_conditions_matter(self):
        model = self.model()
        g = torch.Generator().manual_seed(1)
        current, goal = torch.randn(2, 1, 4, generator=g), torch.randn(2, 1, 4, generator=g)
        history = torch.randn(2, 3, 125, generator=g)
        valid = torch.tensor([[False, True, True], [True, True, True]])
        x, t = torch.randn(2, 16, 125, generator=g), torch.rand(2, 16, generator=g)
        base = model(current, goal, history, valid, x, t)
        changed = history.clone()
        changed[0, 0] += 5.
        out = model(current, goal, changed, valid, x, t)
        torch.testing.assert_close(out[0], base[0], rtol=0, atol=0)
        changed[1, 0] += 5.
        self.assertFalse(torch.allclose(model(current, goal, changed, valid, x, t)[1], base[1]))
        self.assertFalse(torch.allclose(model(current, goal+1, history, valid, x, t), base))

    def test_zero_init_is_deterministic_and_random_init_matches_the_original_sampler(self):
        from assignment.training.training.policy import sample_flow
        model = self.model()
        g = torch.Generator().manual_seed(2)
        args = (torch.randn(3, 1, 4, generator=g), torch.randn(3, 1, 4, generator=g),
                torch.randn(3, 3, 125, generator=g), torch.ones(3, 3, dtype=torch.bool))
        one = model.sample(*args, init='zero', generator=torch.Generator().manual_seed(5))
        two = model.sample(*args, init='zero', generator=torch.Generator().manual_seed(6))
        torch.testing.assert_close(one, two, rtol=0, atol=0)
        random = model.sample(*args, init='random', generator=torch.Generator().manual_seed(5))
        cond = model.condition(*args)
        reference = sample_flow(lambda x, t: model._velocity(cond, x, t), 3, 16, 125, 'cpu', 10, 0,
                                torch.Generator().manual_seed(5))
        torch.testing.assert_close(random, reference, rtol=0, atol=0)
        self.assertFalse(torch.allclose(random, one))
        with self.assertRaises(ValueError):
            model.sample(*args, init='uniform')

    def test_checkpoint_is_typed_and_roundtrips(self):
        from assignment.training.training.distill_policy import load_v3_policy, save_v3_policy
        from assignment.training.training.goal_policy import load_goal_policy
        model = self.model()
        path = self.root/'v3.pt'
        save_v3_policy(path, model, dict(step=7))
        loaded, info = load_v3_policy(path)
        self.assertEqual(info, dict(step=7))
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            load_goal_policy(path)

    def test_cpu_training_records_data_and_both_validation_inits(self):
        from assignment.training.training.distill_policy import load_v3_policy
        from assignment.training.training.train_distill_policy import main
        out = self.root/'run'
        main(['--cache', str(self.cache), '--latents', str(self.latents), '--encoder', str(self.encoder),
              '--out', str(out), '--device', 'cpu', '--steps', '2', '--batch', '8', '--microbatch', '3',
              '--warmup', '1', '--eval-every', '1', '--save-every', '1', '--val-batch', '5', *SMALL])
        info = json.loads((out/'run.json').read_text())
        self.assertEqual(info['data']['train']['episodes'], 2)
        self.assertEqual(info['data']['train']['anchors'], 33)
        self.assertEqual(info['data']['val']['episodes'], 1)
        self.assertEqual(info['checkpoint_selection']['rule'], 'final_step_ema')
        rows = [json.loads(line) for line in (out/'train-log.jsonl').read_text().splitlines()]
        for key in ('val_loss', 'mse_random_first', 'mse_random_all', 'mse_zero_first', 'mse_zero_all'):
            self.assertTrue(np.isfinite(rows[-1]['eval'][key]), key)
        model, saved = load_v3_policy(out/'policy.pt')
        self.assertEqual(saved['step'], 2)
        self.assertEqual(model.cfg.context, 4)

    def test_interrupted_training_resumes_to_the_same_weights(self):
        from assignment.training.training import train_distill_policy as trainer
        from assignment.training.training.distill_policy import load_v3_policy
        common = ['--cache', str(self.cache), '--latents', str(self.latents), '--encoder', str(self.encoder),
                  '--device', 'cpu', '--steps', '3', '--batch', '6', '--microbatch', '4', '--warmup', '1',
                  '--eval-every', '10', '--save-every', '10', '--state-every', '1', '--val-batch', '4', *SMALL]
        trainer.main([*common, '--out', str(self.root/'full')])
        original, calls = trainer.backward_batch, []

        class Interrupted(Exception):
            pass

        def interrupt(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:
                raise Interrupted
            return original(*args, **kwargs)
        with mock.patch.object(trainer, 'backward_batch', interrupt), self.assertRaises(Interrupted):
            trainer.main([*common, '--out', str(self.root/'cut')])
        trainer.main([*common, '--out', str(self.root/'cut'), '--resume'])
        full, _ = load_v3_policy(self.root/'full'/'policy.pt')
        cut, info = load_v3_policy(self.root/'cut'/'policy.pt')
        self.assertEqual(info['resumed_from_step'], 2)
        for name, tensor in full.state_dict().items():
            torch.testing.assert_close(cut.state_dict()[name], tensor, rtol=0, atol=0)


@unittest.skipIf(torch is None, 'torch is not installed')
class DistillAgentTests(unittest.TestCase):
    def setUp(self):
        import types
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.wm_path = Path(self.temp.name)/'wm.pt'
        self.wm_path.write_bytes(b'mocked weights')

        class Policy(torch.nn.Module):
            ACTIONS, FRAMES = 3, 0

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(latent_dim=2, action_dim=125, context=4, horizon=16)
                self.received = []

            def sample(self, current, goal, history, valid, *, init, steps, n_steps, generator):
                assert (steps, n_steps) == (16, 10)
                self.received.append((history.clone(), valid.clone(), init))
                blocks = torch.full((len(current), 16, 125), len(self.received)/10)
                blocks[:, :, 0] = 2  # clipped to 1 before it is executed and stored as history
                return blocks

        class WM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(dim=2, action_dim=125, context=3, proprio_dim=0)

            def encode(self, frames):
                red = frames[:, :, 0, 0, 0].float()
                return torch.stack([red, torch.zeros_like(red)], -1)

            def rollout(self, *args):
                raise AssertionError('D1 must not call the WM predictor')

        self.policy, self.wm = Policy(), WM()
        info = dict(encoder=str(self.wm_path), z_mean=[1., 0.], z_std=[2., 1.],
                    action_mean=[0.]*125, action_std=[1.]*125)
        patches = [mock.patch('assignment.training.training.distill_policy.load_v3_policy',
                              return_value=(self.policy, info)),
                   mock.patch('assignment.training.planning.goal_actor.load_model',
                              return_value=(self.wm, dict(action_mean=[0.]*25, action_std=[1.]*25)))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def frame(value):
        return np.full((1, 1, 3), value, np.uint8)

    def test_history_holds_the_last_three_executed_blocks_and_init_follows_the_mode(self):
        from assignment.training.planning.goal_actor import GoalActorAgent
        for mode, init in (('D1-ZERO', 'zero'), ('D1-RANDOM', 'random')):
            self.policy.received.clear()
            agent = GoalActorAgent('v3.pt', 'cpu', mode=mode, world_model=self.wm_path)
            agent.reset(np.stack([self.frame(30), self.frame(60)]), self.frame(0), seed=4)
            for _ in range(5):
                block = agent.step(self.frame(0))
            self.assertEqual(block.shape, (5, 25))
            self.assertEqual(agent.total_calls['predictor'], 0)
            valid = [r[1][0].tolist() for r in self.policy.received]
            self.assertEqual(valid, [[False]*3, [False, False, True], [False, True, True], [True]*3, [True]*3])
            self.assertEqual({r[2] for r in self.policy.received}, {init})
            history = self.policy.received[4][0][0]
            # Decision 4 sees the blocks executed at decisions 1, 2, 3 (markers .2, .3, .4), oldest first.
            torch.testing.assert_close(history[:, 1], torch.tensor([.2, .3, .4]))
            self.assertTrue((history[:, 0] == 1).all())
            torch.testing.assert_close(self.policy.received[0][0][0], torch.zeros(3, 125))
            agent.reset(np.stack([self.frame(30), self.frame(60)]), self.frame(0), seed=4)
            agent.step(self.frame(0))
            self.assertEqual(self.policy.received[-1][1][0].tolist(), [False]*3)

    def test_trajectory_record_is_in_cache_layout(self):
        from assignment.training.planning.goal_actor import GoalActorAgent
        agent = GoalActorAgent('v3.pt', 'cpu', mode='D1-RANDOM', world_model=self.wm_path)
        agent.reset(np.stack([self.frame(30), self.frame(60)]), self.frame(0), seed=4)
        for red in range(5):
            agent.step(self.frame(10*red))
        # Five full blocks: frames 0..4 come from the decisions, frame 5 is the encoded final observation.
        latents, actions = agent.trajectory(self.frame(77), 25)
        self.assertEqual(latents.dtype, np.float16)
        np.testing.assert_array_equal(latents[:, 0], [0, 10, 20, 30, 40, 77])
        self.assertEqual(actions.shape, (5, 125))
        np.testing.assert_allclose(actions[:, 0], 1)  # clipped raw value, as executed
        np.testing.assert_allclose(actions[:, 1], [.1, .2, .3, .4, .5], rtol=1e-6)
        # Stopped two steps into the fifth block: four labels; frame 4 was decision 4's observation.
        latents, actions = agent.trajectory(self.frame(77), 22)
        np.testing.assert_array_equal(latents[:, 0], [0, 10, 20, 30, 40])
        self.assertEqual(actions.shape, (4, 125))
        with self.assertRaises(AssertionError):
            agent.trajectory(self.frame(77), 30)


@unittest.skipIf(torch is None, 'torch is not installed')
class D32AgentTests(unittest.TestCase):
    """D-32: 32 v3 samples ranked by the WM with the A4-32 rule; D-32-BRANCH-LOG keeps that pick."""

    def setUp(self):
        import types
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.wm_path = Path(self.temp.name)/'wm.pt'
        self.wm_path.write_bytes(b'mocked weights')

        class Policy(torch.nn.Module):
            ACTIONS, FRAMES = 3, 0

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(latent_dim=2, action_dim=125, context=4, horizon=16)
                self.received = []

            def sample(self, current, goal, history, valid, *, init, steps, n_steps, generator):
                self.received.append((len(current), history.clone(), valid.clone(), init))
                # Candidate k repeats k/100, so the executed block identifies the pick.
                return (torch.arange(len(current)).float()/100)[:, None, None].expand(-1, 16, 125).clone()

        class WM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(dim=2, action_dim=125, context=3, proprio_dim=0)
                self.action_encoder = torch.nn.Identity()
                self.rollouts = []

            def encode(self, frames):
                red = frames[:, :, 0, 0, 0].float()
                return torch.stack([red, torch.zeros_like(red)], -1)

            def rollout(self, context, actions, steps):
                self.rollouts.append((context.shape, actions.shape, steps))
                prediction = torch.full((len(context), steps, 2), 50.)
                prediction[7, :, 0], prediction[7, :, 1] = 30., 0.   # candidate 7 reaches the goal [30, 0]
                return prediction

        self.policy, self.wm = Policy(), WM()
        info = dict(encoder=str(self.wm_path), z_mean=[0., 0.], z_std=[1., 1.],
                    action_mean=[0.]*125, action_std=[1.]*125)
        patches = [mock.patch('assignment.training.training.distill_policy.load_v3_policy',
                              return_value=(self.policy, info)),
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
        agent = GoalActorAgent('v3.pt', 'cpu', mode=mode, world_model=self.wm_path)
        agent.reset(np.stack([self.frame(30), self.frame(60)]), self.frame(0), seed=4)
        return agent

    def test_d32_executes_the_wm_pick_and_keeps_it_as_history(self):
        agent = self.agent('D-32')
        block = agent.step(self.frame(0))
        np.testing.assert_allclose(block, np.full((5, 25), .07), atol=1e-6)
        trace = agent.last_trace
        self.assertEqual((trace['selected_candidate'], trace['selection_rule'], trace['candidates']),
                         (7, 'active_min', 32))
        self.assertEqual(len(trace['candidate_min_distance']), 32)
        self.assertEqual(trace['calls']['predictor'], 16)
        self.assertEqual(self.policy.received[0][0], 32)
        self.assertEqual(self.policy.received[0][3], 'random')
        agent.step(self.frame(0))
        history, valid = self.policy.received[1][1], self.policy.received[1][2]
        self.assertEqual(history.shape, (32, 3, 125))
        self.assertEqual(valid[0].tolist(), [False, False, True])
        torch.testing.assert_close(history[:, -1], torch.full((32, 125), .07))
        # WM context: the last two observed frames and the executed (picked) block before the 16 candidates.
        self.assertEqual(self.wm.rollouts[1], (torch.Size([32, 2, 2]), torch.Size([32, 17, 125]), 16))

    def test_d32_selection_matches_a4_32(self):
        from assignment.training.planning.goal_actor import select_candidate
        distances = torch.rand(32, 16)
        a, b = select_candidate(distances, 'D-32', 1.), select_candidate(distances, 'A4-32', 1.)
        self.assertEqual((a.best, a.selection_rule), (b.best, b.selection_rule))

    def test_d32_branch_log_keeps_the_d32_pick_and_records_branches(self):
        import types
        from assignment.training.planning.oracle import BranchOutcome
        state = dict(count=0, evaluated=0)

        class Oracle:
            task_env = types.SimpleNamespace(hold=0)

            def count_now(self):
                return state['count']

            def evaluate(self, raw, encode):
                state['evaluated'] += 1
                n = len(raw)
                latents = encode(np.full((n*16, 1, 1, 3), 7, np.uint8)).reshape(n, 16, 2)
                end = np.ones(n, np.int32)
                blocks = np.ones((n, 16), np.int8)
                return BranchOutcome(latents=latents, available=np.ones((n, 16), bool),
                                     executed_steps=np.full(n, 80, np.int32), executable=np.ones(n, bool),
                                     success=np.zeros(n, bool), success_step=np.full(n, -1, np.int32),
                                     end_count=end, min_count=end.copy(), errors=[None]*n, count_before=0,
                                     budget_steps=80, block_count=blocks, block_released=np.ones((n, 16), bool),
                                     block_min_count=blocks.copy())
        agent = self.agent('D-32-BRANCH-LOG')
        with self.assertRaisesRegex(RuntimeError, 'attach_oracle'):
            agent.step(self.frame(0))
        agent = self.agent('D-32-BRANCH-LOG')
        agent.attach_oracle(Oracle())
        block = agent.step(self.frame(0))                 # decision 0: scheduled
        np.testing.assert_allclose(block, np.full((5, 25), .07), atol=1e-6)
        trace = agent.last_trace
        self.assertTrue(trace['branch_logged'])
        self.assertEqual((trace['selected_candidate'], trace['wm_selected_candidate']), (7, 7))
        record = agent.branch_records[0]
        self.assertEqual((record['real'].shape, record['actions'].shape), ((32, 16, 2), (32, 16, 125)))
        agent.step(self.frame(7))                         # decision 1: not scheduled
        self.assertFalse(agent.last_trace['branch_logged'])
        self.assertEqual(state['evaluated'], 1)

    def test_evaluator_pairs_and_branch_file(self):
        from assignment.training.planning.evaluate_goal_actor import completed_episode, paired_comparisons

        def episode(scene, final):
            return dict(scene_seed=scene, sample_seed=0, peak_boxes=final, final_boxes=final, success=final == 4)
        pairs = paired_comparisons({'D1-RANDOM': [episode(1, 2), episode(2, 2)],
                                    'D-32': [episode(1, 3), episode(2, 4)]})
        self.assertEqual(pairs['D-32_minus_D1-RANDOM']['metrics']['final_boxes']['difference'], 1.5)
        folder = Path(self.temp.name)/'ep'
        folder.mkdir()
        for name in ('steps.jsonl', 'counts.jsonl'):
            (folder/name).write_text('x')
        (folder/'episode.json').write_text(json.dumps(dict(mode='D-32-BRANCH-LOG', scene_seed=5, sample_seed=0,
                                                           policy_seed=5, steps=10, video=None)))
        job = dict(folder=str(folder), resume=True, mode='D-32-BRANCH-LOG', scene=5, sample_seed=0, video=False,
                   horizon=100)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            completed_episode(job)
        (folder/'branches.npz').write_bytes(b'x')
        self.assertEqual(completed_episode(job)['steps'], 10)


@unittest.skipIf(torch is None, 'torch is not installed')
class FrameHistoryTests(CacheFixture):
    """v3-FH: the latents of frames t-3..t-1 and the blocks executed after frames t-8..t-1."""

    def fh_model(self, seed=0):
        from assignment.training.training.distill_policy import FrameHistoryGoalPolicy, v3_actor_config
        torch.manual_seed(seed)
        model = FrameHistoryGoalPolicy(v3_actor_config(FrameHistoryGoalPolicy, latent_dim=4, dim=16, depth=2,
                                                       heads=2, mlp=32))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0, .15)
        return model.eval()

    def test_frames_and_eight_action_blocks_are_aligned_within_the_episode(self):
        from assignment.training.training.distill_policy import SuccessHistoryData
        train = SuccessHistoryData(self.cache, self.latents, 'train', actions=8, frames=3)
        anchors = np.array([0, 1, 3, 9, 97, 99])
        frames, frames_valid = train.frames_at(anchors)
        history, valid = train.history_at(anchors)
        self.assertEqual((tuple(frames.shape), tuple(history.shape)), ((6, 3, 4), (6, 8, 125)))
        for row, anchor in enumerate(anchors):
            start = 0 if anchor < 97 else 97
            for slot in range(3):
                frame = anchor-3+slot
                self.assertEqual(bool(frames_valid[row, slot]), frame >= start)
                want = (self.raw_z[frame].astype(np.float32)-1)/2 if frame >= start else np.zeros(4, np.float32)
                np.testing.assert_allclose(frames[row, slot].numpy(), want, rtol=0, atol=1e-6)
            for slot in range(8):
                frame = anchor-8+slot
                self.assertEqual(bool(valid[row, slot]), frame >= start)
                if frame >= start:
                    np.testing.assert_allclose(history[row, slot].numpy(), (self.raw_actions[frame]-.1)/2, atol=1e-6)
        batch = train.batch_at([3, 99], [1, 4])
        self.assertEqual(len(batch), 8)
        np.testing.assert_array_equal(batch[6].numpy(), frames.numpy()[[2, 5]])
        np.testing.assert_array_equal(batch[7].numpy(), frames_valid.numpy()[[2, 5]])
        self.assertEqual(len(self.data().batch_at([3], [1])), 6)   # the v3 batch is unchanged

    def test_condition_has_twelve_tokens_and_padding_hides_invalid_frames(self):
        model = self.fh_model()
        g = torch.Generator().manual_seed(1)
        current, goal = torch.randn(2, 1, 4, generator=g), torch.randn(2, 1, 4, generator=g)
        history, valid = torch.randn(2, 8, 125, generator=g), torch.ones(2, 8, dtype=torch.bool)
        frames = torch.randn(2, 3, 4, generator=g)
        frames_valid = torch.tensor([[False, True, True], [True, True, True]])
        self.assertEqual(tuple(model.condition(current, goal, history, valid, frames, frames_valid).shape), (2, 12, 16))
        x, t = torch.randn(2, 16, 125, generator=g), torch.rand(2, 16, generator=g)
        base = model(current, goal, history, valid, x, t, frames, frames_valid)
        changed = frames.clone()
        changed[0, 0] += 5.
        torch.testing.assert_close(model(current, goal, history, valid, x, t, changed, frames_valid)[0], base[0],
                                   rtol=0, atol=0)
        changed[1, 0] += 5.
        self.assertFalse(torch.allclose(model(current, goal, history, valid, x, t, changed, frames_valid)[1], base[1]))
        with self.assertRaises(ValueError):
            model.condition(current, goal, history, valid)
        with self.assertRaises(ValueError):
            self.model().condition(current, goal, history[:, :3], valid[:, :3], frames, frames_valid)
        zero = model.sample(current, goal, history, valid, init='zero', frames=frames, frames_valid=frames_valid)
        self.assertEqual(tuple(zero.shape), (2, 16, 125))

    def test_checkpoints_of_both_types_roundtrip(self):
        from assignment.training.training.distill_policy import (
            FH_MODEL_TYPE, MODEL_TYPE, FrameHistoryGoalPolicy, HistoryGoalPolicy, load_v3_policy, save_v3_policy,
        )
        for model, kind, cls in ((self.fh_model(), FH_MODEL_TYPE, FrameHistoryGoalPolicy),
                                 (self.model(), MODEL_TYPE, HistoryGoalPolicy)):
            path = self.root/f'{kind}.pt'
            save_v3_policy(path, model, dict(step=3))
            self.assertEqual(torch.load(path, weights_only=False)['model_type'], kind)
            loaded, _ = load_v3_policy(path)
            self.assertIs(type(loaded), cls)
            for name, tensor in model.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
        self.assertNotIn('frame_in.0.weight', self.model().state_dict())   # v3 weights are unchanged

    def common(self):
        return ['--cache', str(self.cache), '--latents', str(self.latents), '--encoder', str(self.encoder),
                '--device', 'cpu', '--steps', '4', '--batch', '6', '--microbatch', '4', '--warmup', '1',
                '--eval-every', '1', '--save-every', '10', '--state-every', '1', '--val-batch', '4',
                '--actor', 'v3fh', '--select', 'val_loss', *SMALL]

    def test_training_keeps_the_ema_with_the_lowest_validation_loss(self):
        from assignment.training.training.distill_policy import FH_MODEL_TYPE, load_v3_policy
        from assignment.training.training.train_distill_policy import main
        out = self.root/'fh'
        main([*self.common(), '--out', str(out)])
        info = json.loads((out/'run.json').read_text())
        self.assertEqual(info['model_type'], FH_MODEL_TYPE)
        self.assertEqual((info['data']['history_blocks'], info['data']['frame_history']), (8, 3))
        self.assertEqual(info['checkpoint_selection']['rule'], 'min_val_loss_ema')
        rows = [json.loads(line) for line in (out/'train-log.jsonl').read_text().splitlines() if 'eval' in line]
        losses = [r['eval']['val_loss'] for r in rows]
        step = rows[int(np.argmin(losses))]['step']
        model, saved = load_v3_policy(out/'best.pt')
        self.assertEqual((saved['step'], saved['selected_by']['step'], info['selected']['step']), (step, step, step))
        self.assertEqual(saved['selected_by']['val_loss'], min(losses))
        self.assertEqual(model.cfg.context, 12)
        _, final = load_v3_policy(out/'policy.pt')
        self.assertEqual(final['step'], 4)

    def test_interrupted_selection_resumes_to_the_same_best_checkpoint(self):
        from assignment.training.training import train_distill_policy as trainer
        from assignment.training.training.distill_policy import load_v3_policy
        trainer.main([*self.common(), '--out', str(self.root/'full')])
        original, calls = trainer.backward_batch, []

        class Interrupted(Exception):
            pass

        def interrupt(*args, **kwargs):
            calls.append(1)
            if len(calls) == 4:
                raise Interrupted
            return original(*args, **kwargs)
        with mock.patch.object(trainer, 'backward_batch', interrupt), self.assertRaises(Interrupted):
            trainer.main([*self.common(), '--out', str(self.root/'cut')])
        trainer.main([*self.common(), '--out', str(self.root/'cut'), '--resume'])
        full, full_info = load_v3_policy(self.root/'full'/'best.pt')
        cut, cut_info = load_v3_policy(self.root/'cut'/'best.pt')
        self.assertEqual(cut_info['selected_by'], full_info['selected_by'])
        for name, tensor in full.state_dict().items():
            torch.testing.assert_close(cut.state_dict()[name], tensor, rtol=0, atol=0)


@unittest.skipIf(torch is None, 'torch is not installed')
class FrameHistoryAgentTests(unittest.TestCase):
    """The agent keeps the last three observed latents and the last eight executed blocks for a v3-FH actor."""

    def setUp(self):
        import types
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.wm_path = Path(self.temp.name)/'wm.pt'
        self.wm_path.write_bytes(b'mocked weights')

        class Policy(torch.nn.Module):
            ACTIONS, FRAMES = 8, 3

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(latent_dim=2, action_dim=125, context=12, horizon=16)
                self.received = []

            def sample(self, current, goal, history, valid, *, init, steps, n_steps, generator, frames,
                       frames_valid):
                self.received.append(dict(history=history.clone(), valid=valid.clone(), frames=frames.clone(),
                                          frames_valid=frames_valid.clone(), n=len(current)))
                return torch.full((len(current), 16, 125), len(self.received)/100)

        class WM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(dim=2, action_dim=125, context=3, proprio_dim=0)

            def encode(self, frames):
                red = frames[:, :, 0, 0, 0].float()
                return torch.stack([red, torch.zeros_like(red)], -1)

        self.policy = Policy()
        info = dict(encoder=str(self.wm_path), z_mean=[1., 0.], z_std=[2., 1.],
                    action_mean=[0.]*125, action_std=[1.]*125)
        patches = [mock.patch('assignment.training.training.distill_policy.load_v3_policy',
                              return_value=(self.policy, info)),
                   mock.patch('assignment.training.planning.goal_actor.load_model',
                              return_value=(WM(), dict(action_mean=[0.]*25, action_std=[1.]*25)))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_frames_and_blocks_of_the_previous_decisions_oldest_first(self):
        from assignment.training.planning.goal_actor import GoalActorAgent
        agent = GoalActorAgent('fh.pt', 'cpu', mode='D1-RANDOM', world_model=self.wm_path)
        frame = lambda red: np.full((1, 1, 3), red, np.uint8)
        agent.reset(np.stack([frame(200), frame(250)]), frame(0), seed=1)
        for k in range(10):
            agent.step(frame(10*k+1))
        seen = [r['frames_valid'][0].tolist() for r in self.policy.received]
        self.assertEqual(seen[:4], [[False]*3, [False, False, True], [False, True, True], [True]*3])
        blocks = [r['valid'][0].tolist() for r in self.policy.received]
        self.assertEqual(blocks[2], [False]*6+[True]*2)
        self.assertEqual(blocks[9], [True]*8)
        # Decision 9 sees the observed latents of decisions 6, 7, 8 (red 61, 71, 81), normalized by the actor.
        torch.testing.assert_close(self.policy.received[9]['frames'][0, :, 0], torch.tensor([30., 35., 40.]))
        torch.testing.assert_close(self.policy.received[9]['frames'][0, :, 1], torch.zeros(3))
        # ... and the blocks executed at decisions 1..8 (markers .02 .. .09), oldest first.
        torch.testing.assert_close(self.policy.received[9]['history'][0, :, 0], torch.arange(2, 10)/100)
        agent.reset(np.stack([frame(200), frame(250)]), frame(0), seed=1)
        agent.step(frame(1))
        self.assertEqual(self.policy.received[-1]['frames_valid'][0].tolist(), [False]*3)
        self.assertEqual(self.policy.received[-1]['valid'][0].tolist(), [False]*8)


@unittest.skipIf(torch is None, 'torch is not installed')
class ChunkExecutionTests(unittest.TestCase):
    """<D1-RANDOM or D-32>-X<k>: the base mode's sample and pick, then k blocks of the pick before the next sample.

    -XMIN: k is the pick's nearest imagined block under the D-32 rule (D1-RANDOM-XMIN scores its one sample)."""

    def setUp(self):
        import types
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.wm_path = Path(self.temp.name)/'wm.pt'
        self.wm_path.write_bytes(b'mocked weights')

        class Policy(torch.nn.Module):
            ACTIONS, FRAMES = 3, 0

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(latent_dim=2, action_dim=125, context=4, horizon=16)
                self.received = []

            def sample(self, current, goal, history, valid, *, init, steps, n_steps, generator):
                self.received.append(dict(n=len(current), history=history.clone(), valid=valid.clone(), init=init))
                # Candidate c, block b of sample s (from 1) is c/100 + b/1000 + s/10: every executed block is unique.
                c = torch.arange(len(current)).float()[:, None, None]/100
                b = torch.arange(16).float()[None, :, None]/1000
                return (c+b+len(self.received)/10).expand(-1, -1, 125).clone()

        class WM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.cfg = types.SimpleNamespace(dim=2, action_dim=125, context=3, proprio_dim=0)
                self.action_encoder = torch.nn.Identity()
                self.rollouts = []
                self.near = []   # per rollout: the only block at which the pick reaches the goal (XMIN tests)

            def encode(self, frames):
                red = frames[:, :, 0, 0, 0].float()
                return torch.stack([red, torch.zeros_like(red)], -1)

            def rollout(self, context, actions, steps):
                self.rollouts.append((context.shape, actions.shape, steps))
                prediction = torch.full((len(context), steps, 2), 50.)
                pick = min(7, len(context)-1)
                prediction[pick, :, 1] = 0.
                if self.near:
                    # The pick is the closest candidate at every block and reaches the goal [30, 0] at one block.
                    prediction[pick, :, 0] = 40.
                    prediction[pick, self.near.pop(0)-1, 0] = 30.
                else:
                    prediction[pick, :, 0] = 30.                    # candidate 7 reaches the goal [30, 0]
                return prediction

        self.policy, self.wm = Policy(), WM()
        info = dict(encoder=str(self.wm_path), z_mean=[0., 0.], z_std=[1., 1.],
                    action_mean=[0.]*125, action_std=[1.]*125)
        patches = [mock.patch('assignment.training.training.distill_policy.load_v3_policy',
                              return_value=(self.policy, info)),
                   mock.patch('assignment.training.planning.goal_actor.load_model',
                              return_value=(self.wm, dict(action_mean=[0.]*25, action_std=[1.]*25)))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def frame(value):
        return np.full((1, 1, 3), value, np.uint8)

    def run_agent(self, mode, steps):
        # Observed frames are red 1, 2, ...: the first goal (red 30) stays active through step 14.
        from assignment.training.planning.goal_actor import GoalActorAgent
        agent = GoalActorAgent('v3.pt', 'cpu', mode=mode, world_model=self.wm_path)
        agent.reset(np.stack([self.frame(30), self.frame(60)]), self.frame(0), seed=4)
        blocks, traces = [], []
        for k in range(steps):
            blocks.append(agent.step(self.frame(k+1)))
            traces.append(agent.last_trace)
        return agent, blocks, traces

    def test_modes_inherit_the_base_sample_and_selection(self):
        from assignment.training.planning.variants import CANDIDATES, DISTILL_DIRECT_MODES, DISTILL_MODES, MODES
        for k in (2, 4, 8, 16):
            for base in ('D1-RANDOM', 'D-32'):
                mode = f'{base}-X{k}'
                self.assertIn(mode, MODES)
                self.assertEqual((CANDIDATES[mode], DISTILL_MODES[mode]), (CANDIDATES[base], DISTILL_MODES[base]))
                self.assertEqual(mode in DISTILL_DIRECT_MODES, base in DISTILL_DIRECT_MODES)
        for base in ('D1-RANDOM', 'D-32'):
            mode = f'{base}-XMIN'
            self.assertIn(mode, MODES)
            self.assertEqual((CANDIDATES[mode], DISTILL_MODES[mode]), (CANDIDATES[base], DISTILL_MODES[base]))
            self.assertNotIn(mode, DISTILL_DIRECT_MODES)                    # both roll out the WM

    def test_d32_xmin_executes_through_the_nearest_imagined_block_of_the_pick(self):
        self.wm.near = [3, 8, 1]                     # then the default: the pick is at the goal from block 1
        agent, blocks, traces = self.run_agent('D-32-XMIN', 13)
        lengths = [3, 8, 1, 1]
        self.assertEqual([t['planned'] for t in traces], sum(([True]+[False]*(k-1) for k in lengths), []))
        self.assertEqual([t['chunk_block'] for t in traces], sum((list(range(k)) for k in lengths), []))
        self.assertEqual([t['execute_blocks'] for t in traces], sum(([k]*k for k in lengths), []))
        plans = [t for t in traces if t['planned']]
        self.assertEqual([t['candidate_nearest_block'][7] for t in plans], lengths)
        self.assertEqual({t['selected_candidate'] for t in traces}, {7})
        self.assertEqual({t['selection_rule'] for t in plans}, {'active_min'})
        self.assertEqual(len(self.wm.rollouts), 4)
        self.assertEqual(len(self.policy.received), 4)
        expected = [(.07+b/1000+(s+1)/10) for s, k in enumerate(lengths) for b in range(k)]
        for block, value in zip(blocks, expected):
            np.testing.assert_allclose(block, np.full((5, 25), value), atol=1e-6)

    def test_d1_random_xmin_scores_its_single_sample_only_for_the_length(self):
        self.wm.near = [5, 2]
        agent, blocks, traces = self.run_agent('D1-RANDOM-XMIN', 8)
        self.assertEqual([t['planned'] for t in traces], [True]+[False]*4+[True, False, True])
        self.assertEqual([r['n'] for r in self.policy.received], [1, 1, 1])
        self.assertEqual({r['init'] for r in self.policy.received}, {'random'})
        self.assertEqual(self.wm.rollouts[0], (torch.Size([1, 1, 2]), torch.Size([1, 16, 125]), 16))
        self.assertEqual(agent.total_calls['predictor'], 48)
        plans = [t for t in traces if t['planned']]
        self.assertEqual([(t['candidates'], t['selected_candidate'], t['execute_blocks']) for t in plans],
                         [(1, 0, 5), (1, 0, 2), (1, 0, 1)])
        expected = [b/1000+(s+1)/10 for s, k in enumerate([5, 2, 1]) for b in range(k)]
        for block, value in zip(blocks, expected):
            np.testing.assert_allclose(block, np.full((5, 25), value), atol=1e-6)

    def test_d32_x4_executes_four_blocks_of_the_wm_pick_per_sample(self):
        agent, blocks, traces = self.run_agent('D-32-X4', 9)
        self.assertEqual(len(self.policy.received), 3)                       # samples at steps 0, 4 and 8
        self.assertEqual([t['planned'] for t in traces], [True, False, False, False]*2+[True])
        self.assertEqual([t['chunk_block'] for t in traces], [0, 1, 2, 3]*2+[0])
        self.assertEqual({t['selected_candidate'] for t in traces}, {7})
        self.assertEqual([t['selection_rule'] for t in traces[:2]], ['active_min', 'chunk'])
        self.assertEqual([t['calls']['predictor'] for t in traces[:5]], [16, 0, 0, 0, 16])
        self.assertEqual([t['candidates'] for t in traces[:2]], [32, 0])
        self.assertEqual({t['execute_blocks'] for t in traces}, {4})
        for k, block in enumerate(blocks):
            np.testing.assert_allclose(block, np.full((5, 25), .07+(k % 4)/1000+(k//4+1)/10), atol=1e-6)
        # The second sample sees the last three executed blocks (blocks 1..3 of the first pick) ...
        torch.testing.assert_close(self.policy.received[1]['history'][0, :, 0], .07+torch.tensor([1, 2, 3])/1000+.1)
        self.assertEqual(self.policy.received[1]['valid'][0].tolist(), [True]*3)
        # ... and the WM context is the last three observed frames with the two blocks executed between them.
        self.assertEqual(len(self.wm.rollouts), 3)
        self.assertEqual(self.wm.rollouts[1], (torch.Size([32, 3, 2]), torch.Size([32, 18, 125]), 16))
        self.assertEqual(agent.total_calls['policy'], 3)
        self.assertEqual(agent.total_calls['encoder'], 9)
        # The self-imitation record holds every executed block.
        np.testing.assert_allclose(np.stack(agent.trajectory_actions), np.stack(blocks).reshape(9, 125), atol=1e-6)

    def test_d1_random_x16_runs_whole_chunks_without_the_wm(self):
        agent, blocks, traces = self.run_agent('D1-RANDOM-X16', 17)
        self.assertEqual([r['n'] for r in self.policy.received], [1, 1])
        self.assertEqual({r['init'] for r in self.policy.received}, {'random'})
        self.assertEqual(self.wm.rollouts, [])
        self.assertEqual(agent.total_calls['predictor'], 0)
        self.assertEqual([t['planned'] for t in traces], [True]+[False]*15+[True])
        for k, block in enumerate(blocks):
            np.testing.assert_allclose(block, np.full((5, 25), (k % 16)/1000+(k//16+1)/10), atol=1e-6)
        agent.reset(np.stack([self.frame(30), self.frame(60)]), self.frame(0), seed=4)
        agent.step(self.frame(1))
        self.assertTrue(agent.last_trace['planned'])                          # reset drops the chunk

    def test_base_modes_still_sample_every_block(self):
        for mode, samples in (('D1-RANDOM', 3), ('D-32', 3)):
            self.policy.received.clear()
            _, blocks, traces = self.run_agent(mode, 3)
            self.assertEqual(len(self.policy.received), samples)
            self.assertEqual([(t['planned'], t['chunk_block'], t['execute_blocks']) for t in traces],
                             [(True, 0, 1)]*3)
            pick = 7 if mode == 'D-32' else 0
            for k, block in enumerate(blocks):
                np.testing.assert_allclose(block, np.full((5, 25), pick/100+(k+1)/10), atol=1e-6)


@unittest.skipIf(torch is None, 'torch is not installed')
class DEndTests(unittest.TestCase):
    def test_d32_end_picks_the_closest_final_latent_like_the_baseline(self):
        from assignment.training.planning.goal_actor import select_candidate
        distances = torch.full((32, 16), 5.)
        distances[3, 2], distances[3, -1] = 0., 9.     # closest at block 3, far at the end: the D-32 pick
        distances[5, -1] = 1.                          # closest at the end
        distances[9, -1] = 1.                          # tie, later candidate
        end, a2 = select_candidate(distances, 'D-32-END', 1.), select_candidate(distances, 'D-32', 1.)
        self.assertEqual((end.best, end.selection_rule, a2.best), (5, 'baseline_final_latent', 3))
        torch.testing.assert_close(end.terminal, distances[:, -1])
        self.assertEqual(end.trace()['selection_cost'], distances[:, -1].tolist())

    def test_evaluator_pairs_d32_end(self):
        from assignment.training.planning.evaluate_goal_actor import paired_comparisons

        def episode(scene, final):
            return dict(scene_seed=scene, sample_seed=0, peak_boxes=final, final_boxes=final, success=final == 4)
        pairs = paired_comparisons({'D1-RANDOM': [episode(1, 2), episode(2, 2)], 'D-32': [episode(1, 3), episode(2, 3)],
                                    'D-32-END': [episode(1, 4), episode(2, 4)]})
        self.assertEqual(pairs['D-32-END_minus_D-32']['metrics']['final_boxes']['difference'], 1.)
        self.assertEqual(pairs['D-32-END_minus_D1-RANDOM']['metrics']['final_boxes']['difference'], 2.)


@unittest.skipIf(torch is None, 'torch is not installed')
class SelfCacheTests(CacheFixture):

    def collection(self, root, rows):
        for scene, sample, success, final, steps in rows:
            folder = root/'unit-a'/'D1-RANDOM'/'episodes'/f'scene-{scene}.sample-{sample}'
            folder.mkdir(parents=True)
            n = steps//5
            latents = np.full((n+1, 4), scene % 7, np.float16)
            actions = np.full((n, 125), .5, np.float32)
            np.savez(folder/'trajectory.npz', latents=latents, actions=actions, executed_steps=steps, success=success,
                     final_boxes=final, peak_boxes=4, scene_seed=scene, sample_seed=sample)
            (folder/'episode.json').write_text(json.dumps(dict(scene_seed=scene, sample_seed=sample, steps=steps,
                                                               success=success, final_boxes=final)))

    def test_merged_cache_keeps_teacher_full_stacks_and_self_successes(self):
        from assignment.training.data.self_cache import build
        from assignment.training.training.distill_policy import SuccessHistoryData
        collected = self.root/'self-r1'
        self.collection(collected, [(600001, 0, True, 4, 52), (600001, 1, False, 2, 1795), (600002, 0, True, 4, 45)])
        out = self.root/'merged'
        summary = build(self.cache, self.latents, [collected], 'self-r1', out, protected=[600003])
        self.assertEqual((summary['teacher_episodes'], summary['self_episodes'], summary['self_scenes']), (3, 2, 2))
        index = json.loads((out/'index.json').read_text())
        # Teacher: low-noise full stacks of train/val only (ep0, ep2, ep5; test ep3 dropped), then self successes.
        ids = [e['episode_id'] for e in index['episodes']]
        self.assertEqual(ids[:3], ['ep0', 'ep2', 'ep5'])
        self.assertEqual(ids[3:], ['self-r1/scene-600001.sample-0', 'self-r1/scene-600002.sample-0'])
        train = SuccessHistoryData(out, out, 'train')
        val = SuccessHistoryData(out, out, 'val')
        self.assertEqual([e['episode_id'] for e in val.episodes], ['ep2'])
        self.assertEqual(len(train.episodes), 4)
        mine = index['episodes'][3]
        self.assertEqual((mine['length'], mine['control_steps'], mine['split'], mine['sigma']), (11, 52, 'train', 0.))
        z = np.memmap(out/'latents.f16', np.float16, 'r', shape=(index['frames'], 4))
        a = np.memmap(out/'actions.f32', np.float32, 'r', shape=(index['frames'], 125))
        s = mine['start']
        np.testing.assert_array_equal(z[s:s+11], 600001 % 7)
        np.testing.assert_array_equal(a[s:s+10], .5)
        np.testing.assert_array_equal(a[s+10], 0)
        teacher = index['episodes'][0]
        np.testing.assert_array_equal(z[teacher['start']:teacher['start']+20], self.raw_z[:20])
        self.assertEqual(json.loads((out/'latents.json').read_text())['mean'], [1.]*4)

    def test_merge_of_two_rounds_tags_each_episode_with_its_round(self):
        from assignment.training.data.self_cache import build
        first, second = self.root/'self-r1', self.root/'self-r2'
        self.collection(first, [(600001, 0, True, 4, 52)])
        self.collection(second, [(600001, 4, True, 4, 47), (600002, 4, True, 4, 45), (600004, 5, False, 3, 1795)])
        out = self.root/'merged'
        summary = build(self.cache, self.latents, [first, second], 'cache-r2', out, protected=[600003])
        self.assertEqual((summary['self_episodes'], summary['self_scenes']), (3, 2))
        self.assertEqual(summary['self_by_source'], {'self-r1': dict(episodes=1, scenes=1),
                                                     'self-r2': dict(episodes=2, scenes=2)})
        index = json.loads((out/'index.json').read_text())
        mine = [(e['episode_id'], e['source']) for e in index['episodes'][3:]]
        self.assertEqual(mine, [('self-r1/scene-600001.sample-0', 'self-r1'),
                                ('self-r2/scene-600001.sample-4', 'self-r2'),
                                ('self-r2/scene-600002.sample-4', 'self-r2')])
        self.assertEqual(index['sources']['self']['label'], 'cache-r2')
        with self.assertRaisesRegex(ValueError, 'distinct'):
            build(self.cache, self.latents, [first, first], 'x', self.root/'again')

    def test_protected_scene_in_a_collection_is_refused(self):
        from assignment.training.data.self_cache import build
        collected = self.root/'round'
        self.collection(collected, [(600003, 0, False, 1, 1795)])
        with self.assertRaisesRegex(ValueError, 'Protected'):
            build(self.cache, self.latents, [collected], 'self-r1', self.root/'merged', protected=[600003])

    def test_finetune_starts_from_the_parent_and_records_it(self):
        from assignment.training.training.distill_policy import load_v3_policy
        from assignment.training.training.train_distill_policy import main, sha256
        common = ['--cache', str(self.cache), '--latents', str(self.latents), '--encoder', str(self.encoder),
                  '--device', 'cpu', '--batch', '6', '--microbatch', '3', '--warmup', '1', '--eval-every', '10',
                  '--save-every', '10', '--val-batch', '4', *SMALL]
        main([*common, '--out', str(self.root/'parent'), '--steps', '2'])
        parent = self.root/'parent'/'policy.pt'
        main([*common, '--out', str(self.root/'child'), '--steps', '1', '--init-policy', str(parent),
              '--expected-init-sha256', sha256(parent)])
        _, info = load_v3_policy(self.root/'child'/'policy.pt')
        self.assertEqual(info['init_policy']['sha256'], sha256(parent))
        self.assertEqual((info['training_phase'], info['prior_optimizer_steps'], info['cumulative_step']), (2, 2, 3))
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            main([*common, '--out', str(self.root/'bad'), '--steps', '1', '--init-policy', str(parent),
                  '--expected-init-sha256', '0'*64])


if __name__ == '__main__':
    unittest.main()
