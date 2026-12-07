"""planning/early_stop.StopAgent and its wiring in the Stage 5 evaluator."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from assignment.training.planning import evaluate
from assignment.training.planning.early_stop import STRIDE, StopAgent, head

D = 4


class Encoder(torch.nn.Module):
    def encode(self, frames):
        return torch.zeros(frames.shape[0], 1, D)


class Inner:
    def __init__(self):
        self.calls, self.resets, self.index = 0, [], 3
        self.last_trace = dict(execute_blocks=1, chunk_block=0, planned=True)

    def reset(self, *args):
        self.resets.append(args)

    def step(self, frame):
        self.calls += 1
        return np.ones((STRIDE, 25), np.float32)


def constant(module, value):
    """Make a head return `value` (a float, or a vector of logits) for any input."""
    with torch.no_grad():
        for p in module.parameters():
            p.zero_()
        module[-1].bias.copy_(torch.as_tensor(value, dtype=torch.float32))
    return module


def scorer(path, score, tau=.2, m=2, count=None, tau_by_count=None):
    model = constant(head(2*D+1, 1), [score])
    ck = dict(state_dict=model.state_dict(), din=2*D+1, mu=torch.zeros(D), sd=torch.ones(D), kind='gain', tau=tau,
              m=m, horizon=1795, encoder='unused')
    if tau_by_count is not None:
        logits = [0.]*5
        logits[count] = 10.
        ck.update(count_probe=constant(head(D, 5), logits).state_dict(), tau_by_count=tau_by_count)
    torch.save(ck, path)
    return path


class StopAgentTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.frame = np.zeros((8, 16, 3), np.uint8)

    def tearDown(self):
        self.dir.cleanup()

    def agent(self, **kwargs):
        inner = Inner()
        path = scorer(Path(self.dir.name)/'scorer.pt', **kwargs)
        return inner, StopAgent(inner, path, device='cpu', encoder=Encoder())

    def test_latches_after_m_steps_above_threshold_and_sends_zeros(self):
        inner, agent = self.agent(score=.5, m=2)
        agent.reset('goals', 'init', 7)
        self.assertEqual(inner.resets, [('goals', 'init', 7)])
        self.assertTrue((agent.step(self.frame) == 1).all())
        self.assertIsNone(agent.stop_record)
        block = agent.step(self.frame)
        self.assertTrue((block == 0).all() and block.shape == (STRIDE, 25))
        self.assertEqual(agent.stop_record['decision'], 1)
        self.assertEqual(agent.stop_record['step'], STRIDE)
        for _ in range(3):
            self.assertTrue((agent.step(self.frame) == 0).all())
        self.assertEqual(inner.calls, 1)
        self.assertTrue(agent.last_trace['stopped'])
        self.assertEqual(agent.index, 3)

    def test_below_threshold_never_stops_and_reset_clears_the_latch(self):
        inner, agent = self.agent(score=.1)
        agent.reset(1)
        for _ in range(5):
            agent.step(self.frame)
        self.assertIsNone(agent.stop_record)
        self.assertEqual(inner.calls, 5)
        inner, agent = self.agent(score=.5, m=1)
        agent.reset(1)
        agent.step(self.frame)
        self.assertIsNotNone(agent.stop_record)
        agent.reset(2)
        self.assertIsNone(agent.stop_record)
        self.assertFalse(agent.stopped)

    def test_count_rule_uses_the_threshold_of_the_read_count(self):
        groups = {'1': .2, '2': None, '3': .3}
        _, agent = self.agent(score=.5, m=1, count=2, tau_by_count=groups)
        agent.reset(1)
        for _ in range(4):
            agent.step(self.frame)
        self.assertIsNone(agent.stop_record)  # never stops at two boxes
        _, agent = self.agent(score=.5, m=1, count=4, tau_by_count=groups)
        agent.reset(1)
        agent.step(self.frame)
        self.assertEqual(agent.stop_record['read_count'], 4)
        self.assertEqual(agent.stop_record['tau'], .3)
        _, agent = self.agent(score=.25, m=1, count=0, tau_by_count=groups)
        agent.reset(1)
        agent.step(self.frame)
        self.assertEqual(agent.stop_record['tau'], .2)


class EvaluateEarlyStopTests(unittest.TestCase):
    def setUp(self):
        evaluate._worker.clear()

    def test_make_agent_wraps_without_passing_the_key_on(self):
        with mock.patch('assignment.training.planning.goal_actor.GoalActorAgent') as agent, \
                mock.patch('assignment.training.planning.early_stop.StopAgent') as stop:
            built = evaluate.make_agent('D1-RANDOM', 'actor.pt', 'wm.pt', {'early_stop': 's/scorer.pt'})
        agent.assert_called_once_with('actor.pt', 'cuda', mode='D1-RANDOM', world_model='wm.pt')
        stop.assert_called_once_with(agent.return_value, 's/scorer.pt', 'cuda')
        self.assertIs(built, stop.return_value)

    def test_tag_names_the_scorer_without_its_path(self):
        self.assertEqual(evaluate.tag({}), 'default')
        self.assertEqual(evaluate.tag({'early_stop': '/a/b/screen/scorer.pt'}), 'default.stop-screen-scorer')
        self.assertEqual(evaluate.tag({'generate': 16, 'early_stop': 'x/screen-count/scorer.pt'}),
                         'generate16.stop-screen-count-scorer')


if __name__ == '__main__':
    unittest.main()
