"""The Stage 5 evaluator (planning/evaluate.py) builds GoalActorAgent for the v3 D modes, chunk modes included."""
import unittest
from unittest import mock

from assignment.training.planning import evaluate
from assignment.training.planning.variants import BRANCH_MODES, DISTILL_MODES, MODES


class EvaluateKindTests(unittest.TestCase):
    def setUp(self):
        evaluate._worker.clear()

    def test_d_modes_are_goal_actor_kinds_and_branch_modes_are_not(self):
        for kind in ('D1-RANDOM', 'D-32', 'D-32-END', 'D-32-X4', 'D-32-XMIN', 'D1-RANDOM-XMIN'):
            self.assertIn(kind, evaluate.GOAL_ACTOR_KINDS)
            self.assertIn(kind, evaluate.GOAL_KINDS)
        for kind in ('A1', 'A2', 'A3', 'A4-16', 'A4-32', 'A5-16', 'A5-32'):
            self.assertIn(kind, evaluate.GOAL_ACTOR_KINDS)
        for kind in BRANCH_MODES:
            self.assertNotIn(kind, evaluate.GOAL_KINDS)
        self.assertTrue(set(evaluate.GOAL_ACTOR_KINDS) <= set(MODES))
        self.assertEqual({k for k in evaluate.GOAL_ACTOR_KINDS if k in DISTILL_MODES},
                         set(DISTILL_MODES)-set(BRANCH_MODES))
        self.assertNotIn('df', evaluate.GOAL_KINDS)

    def test_make_agent_passes_the_mode_and_world_model(self):
        with mock.patch('assignment.training.planning.goal_actor.GoalActorAgent') as agent:
            built = evaluate.make_agent('D-32-X4', 'actor.pt', 'wm.pt', {})
            again = evaluate.make_agent('D-32-X4', 'actor.pt', 'wm.pt', {})
        agent.assert_called_once_with('actor.pt', 'cuda', mode='D-32-X4', world_model='wm.pt')
        self.assertIs(built, again)

    def test_make_agent_rebuilds_for_another_mode(self):
        with mock.patch('assignment.training.planning.goal_actor.GoalActorAgent') as agent:
            evaluate.make_agent('D-32-X4', 'actor.pt', 'wm.pt', {})
            evaluate.make_agent('D-32-XMIN', 'actor.pt', 'wm.pt', {})
        self.assertEqual([c.kwargs['mode'] for c in agent.call_args_list], ['D-32-X4', 'D-32-XMIN'])

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate.make_agent('D-32-X3', 'actor.pt', 'wm.pt', {})


if __name__ == '__main__':
    unittest.main()
