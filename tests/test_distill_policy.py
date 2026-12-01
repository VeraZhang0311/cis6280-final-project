"""v3 contracts: full-stack filter, history alignment, both sampling inits, checkpoints and the trainer."""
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


@unittest.skipIf(torch is None, 'torch is not installed')
class DistillPolicyTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
