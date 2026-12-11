"""AdaLN subgoal-conditioned actor: exact parent at init, goal reaches every AdaLN, typed checkpoints."""
from unittest import mock
import unittest

from tests.test_goal_policy import GoalPolicyTests, torch


@unittest.skipIf(torch is None, 'torch is not installed')
class GoalAdaLNPolicyTests(unittest.TestCase):
    setUp = GoalPolicyTests.setUp
    write_index = GoalPolicyTests.write_index

    def test_zero_init_is_exactly_official(self):
        from assignment.training.training.goal_policy import GoalAdaLNPolicy
        model, _ = GoalAdaLNPolicy.from_official(self.official)
        current = torch.randn(2, 1, 4)
        x, t = torch.randn(2, 16, 125), torch.rand(2, 16)
        expected = self.original(current, x, t)
        for goal in (torch.randn_like(current), torch.randn_like(current)*10):
            self.assertTrue(torch.equal(model(current, goal, x, t), expected))
            generated = model.sample(current, goal, n_steps=3, generator=torch.Generator().manual_seed(3))
            reference = self.original.sample(current, n_steps=3, generator=torch.Generator().manual_seed(3))
            self.assertTrue(torch.equal(generated, reference))

    def test_goal_condition_uses_current_goal_and_difference_in_adaln(self):
        from assignment.training.training.goal_policy import GoalAdaLNPolicy
        model, _ = GoalAdaLNPolicy.from_official(self.official)
        with torch.no_grad():
            model.goal_cond[-1].weight.normal_(0, .3)
        self.assertEqual(model.goal_cond[0].in_features, 12)
        current, goal = torch.randn(2, 1, 4), torch.randn(2, 1, 4)
        x, t = torch.randn(2, 16, 125), torch.rand(2, 16)
        # Same embedding is what reaches every block's AdaLN: check it against a manual cond offset.
        offset = model.goal_cond(torch.cat((current, goal, goal-current), -1))
        self.assertTrue(torch.allclose(model.goal_embedding(current, goal), offset))
        manual = model._velocity(model.obs_in(current), x, t, cond_offset=offset)
        self.assertTrue(torch.equal(model(current, goal, x, t), manual))
        self.assertFalse(torch.allclose(model(current, goal, x, t), model(current, goal+1, x, t)))
        # The observation token is unchanged: only the AdaLN path depends on the goal.
        captured = []
        hook = model.obs_in.register_forward_hook(lambda m, i, o: captured.append(o))
        model(current, goal, x, t)
        model(current, goal+1, x, t)
        hook.remove()
        self.assertTrue(torch.equal(captured[0], captured[1]))

    def test_checkpoint_roundtrip_and_type_dispatch(self):
        from assignment.training.training.goal_policy import (
            ADALN_MODEL_TYPE, GoalAdaLNPolicy, GoalDFPolicy, load_goal_policy, save_goal_policy,
        )
        model, _ = GoalAdaLNPolicy.from_official(self.official, adapter_hidden=10)
        with torch.no_grad():
            model.goal_cond[-1].weight.normal_()
        path = self.root/'adaln.pt'
        save_goal_policy(path, model, {'k': 1})
        loaded, info = load_goal_policy(path)
        self.assertIsInstance(loaded, GoalAdaLNPolicy)
        self.assertEqual(loaded.MODEL_TYPE, ADALN_MODEL_TYPE)
        self.assertEqual(info, {'k': 1})
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)
        adapter, _ = GoalDFPolicy.from_official(self.official)
        save_goal_policy(self.root/'adapter.pt', adapter, {})
        self.assertIsInstance(load_goal_policy(self.root/'adapter.pt')[0], GoalDFPolicy)

    def test_cpu_training_and_warm_start_keep_architecture(self):
        from assignment.training.training.goal_policy import GoalAdaLNPolicy, load_goal_policy
        from assignment.training.training.train_goal_policy import main
        common = ['--cache', str(self.cache), '--latents', str(self.latents), '--encoder', str(self.encoder),
                  '--device', 'cpu', '--steps', '2', '--warmup', '1', '--batch', '3', '--microbatch', '2',
                  '--val-batch', '3', '--eval-every', '1', '--save-every', '1']
        first = self.root/'adaln'
        with mock.patch('assignment.training.training.jepa.load_model', side_effect=AssertionError('WM loaded')):
            main(['--init-policy', str(self.official), '--architecture', 'adaln', '--out', str(first), *common])
        model, info = load_goal_policy(first/'policy.pt')
        self.assertIsInstance(model, GoalAdaLNPolicy)
        self.assertEqual(info['model_type'], 'goal-adaln-policy-v1')
        self.assertGreater(float(model.goal_cond[-1].weight.abs().sum()), 0)
        second = self.root/'adaln-tail'
        main(['--init-goal-policy', str(first/'policy.pt'), '--include-tail', '--out', str(second), *common])
        model, info = load_goal_policy(second/'policy.pt')
        self.assertIsInstance(model, GoalAdaLNPolicy)
        self.assertEqual(info['cumulative_step'], 4)
        self.assertEqual(info['init_policy']['model_type'], 'goal-adaln-policy-v1')
        with self.assertRaisesRegex(ValueError, 'architecture'):
            main(['--init-goal-policy', str(first/'policy.pt'), '--architecture', 'adaln',
                  '--out', str(self.root/'bad'), *common])

    def test_planner_modes_are_locked_to_architecture(self):
        from assignment.training.planning.goal_actor import CANDIDATES, select_candidate
        self.assertEqual((CANDIDATES['G-16'], CANDIDATES['G-32']), (16, 32))
        distances = torch.rand(32, 16)
        g = select_candidate(distances, 'G-32', torch.tensor(1.))
        a = select_candidate(distances, 'A4-32', torch.tensor(1.))
        self.assertEqual(g.best, a.best)


if __name__ == '__main__':
    unittest.main()
