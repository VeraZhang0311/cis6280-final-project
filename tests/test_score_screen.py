"""Offline score screen: score definitions, outcome metrics and the A4-32 parity check."""
import tempfile
import unittest
from pathlib import Path

import importlib.util

import numpy as np

_spec = importlib.util.spec_from_file_location(
    'screen_scores', Path(__file__).resolve().parents[1]/'notes/v2/score-screen/screen_scores.py')
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)


class ScoreTests(unittest.TestCase):
    def test_fill_forward_holds_the_last_real_block(self):
        distances = np.array([[1., 2., np.nan, np.nan], [4., 3., 2., 1.]])
        available = ~np.isnan(distances)
        np.testing.assert_array_equal(ss.fill_forward(distances, available), [[1, 2, 2, 2], [4, 3, 2, 1]])

    def test_stay_penalizes_reaching_then_leaving(self):
        # threshold .25 -> gap 1, so normalized distances equal the raw ones
        reach_leave = [1., .2, 5., 5.]      # touches the goal, then moves far away
        reach_stay = [3., 1., .6, .5]       # arrives later and stays
        scores = ss.base_scores(np.array([reach_leave, reach_stay]), .25)
        self.assertEqual(ss.pick(scores['min'], np.ones(2, bool)), 0)
        self.assertEqual(ss.pick(scores['stay'], np.ones(2, bool)), 1)
        np.testing.assert_allclose(scores['stay'], [5., .5])
        np.testing.assert_allclose(scores['min+1leave'], [.2+4.8, .5+0.])
        np.testing.assert_allclose(scores['min+0.5end'], [.2+2.5, .5+.25])
        self.assertIn('min+0.25late4', scores)

    def test_pick_ignores_non_executable_and_keeps_the_earliest_tie(self):
        self.assertEqual(ss.pick(np.array([1., 0., 0.]), np.array([True, False, True])), 2)
        self.assertEqual(ss.pick(np.array([1., 1., 2.]), np.ones(3, bool)), 0)


def row(scene, picks, utility, end_count, success, count_before=1, split='heldout', executable=None):
    n = len(utility)
    return dict(scene=scene, sample=0, split=split, decision=0, count_before=count_before,
                utility=np.array(utility), end_count=np.array(end_count), success=np.array(success),
                executable=np.ones(n, bool) if executable is None else np.array(executable),
                wm_pick=picks['wm']['min'], task_pick=int(np.argmax(utility)), picks=picks)


class MetricTests(unittest.TestCase):
    def test_regret_best_rate_drop_and_missed_success(self):
        picks = {'true': {'min': 0, 'stay': 2}, 'wm': {'min': 1, 'stay': 2}}
        rows = [row(1, picks, [1, 2, 12], [1, 2, 4], [False, False, True]),
                row(2, picks, [2, 2, 2], [2, 2, 2], [False]*3, count_before=2)]
        m = ss.metrics(rows, 'true', 'min')
        self.assertEqual((m['decisions'], m['informative']), (2, 1))
        self.assertAlmostEqual(m['mean_regret'], 11/2)
        self.assertEqual(m['best_rate_informative'], 0.)
        self.assertEqual(m['drop_rate'], 0.)
        self.assertEqual(m['success_misses'], 1)
        self.assertEqual(ss.metrics(rows, 'true', 'stay')['mean_regret'], 0.)
        self.assertEqual(ss.metrics(rows, 'wm', 'min')['drop_rate'], 0.)
        dropped = [row(1, picks, [0, 1, 1], [0, 1, 1], [False]*3)]
        self.assertEqual(ss.metrics(dropped, 'true', 'min')['drop_rate'], 1.)
        self.assertIsNone(ss.metrics([], 'true', 'min'))

    def test_bootstrap_is_paired_on_the_same_decisions(self):
        picks = {'true': {'min': 0, 'stay': 1}, 'wm': {'min': 0, 'stay': 1}}
        rows = [row(s, picks, [0, 1], [0, 1], [False]*2) for s in (1, 2, 3)]
        result = ss.paired_scene_bootstrap(rows, 'true', 'stay', 'min')
        self.assertEqual(result['difference'], -1.)
        self.assertEqual(result['ci95'], [-1., -1.])
        self.assertIsNone(ss.paired_scene_bootstrap(rows[:1], 'true', 'stay', 'min'))


def probe_row(rng, split, scene, count_before=1, n=4, dim=3, final_goal=False):
    """Real latent dim 0 > 0 marks a dropped tower; imagined latents are noisy copies."""
    real = rng.normal(size=(n, len(ss.PROBE_BLOCKS), dim)).astype(np.float16)
    label = real[..., 0] > 0
    available = np.ones((n, len(ss.PROBE_BLOCKS)), bool)
    end_count = np.where(label.any(1), count_before-1, count_before)
    return dict(scene=scene, sample=0, split=split, decision=0, count_before=count_before,
                utility=end_count.astype(int), end_count=end_count.astype(int), success=np.zeros(n, bool),
                executable=np.ones(n, bool), wm_pick=0, task_pick=0,
                picks={'true': {'min': 0}, 'wm': {'min': 0}},
                nmin={'true': np.zeros(n), 'wm': np.zeros(n)},
                probe=dict(real=real, imagined=(real+rng.normal(scale=.1, size=real.shape)).astype(np.float16),
                           available=available, label=label, goal=np.zeros(dim, np.float16),
                           current=np.zeros(dim, np.float16), final_goal=final_goal))


class ProbeTests(unittest.TestCase):
    def test_auc_matches_hand_computed_values(self):
        self.assertAlmostEqual(ss.auc([.1, .4, .35, .8], [0, 0, 1, 1]), .75)
        self.assertEqual(ss.auc([1., 1.], [0, 1]), .5)
        self.assertIsNone(ss.auc([1., 2.], [1, 1]))

    def test_examples_skip_unavailable_non_executable_and_empty_towers(self):
        rng = np.random.default_rng(0)
        row = probe_row(rng, 'fit', 1)
        row['probe']['available'][0, 2:] = False
        row['executable'][1] = False
        x, y = ss.probe_examples([row, probe_row(rng, 'fit', 2, count_before=0)])
        self.assertEqual(x.shape, (4*4-2-4, 6))
        self.assertEqual(len(y), len(x))

    def test_candidate_risk_holds_the_last_reached_block(self):
        rng = np.random.default_rng(1)
        row = probe_row(rng, 'fit', 1)
        row['probe']['real'][0, :, 0] = [0, 0, 5, 5]
        row['probe']['imagined'][0, :, 0] = [0, 0, 5, 5]
        row['probe']['available'][0, 2:] = False      # the high-risk blocks were never reached
        risk = ss.candidate_risk(row, lambda f: f[:, 0], 'real')
        self.assertEqual(risk[0], 0.)
        self.assertEqual(ss.candidate_risk(row, lambda f: f[:, 0], 'imagined')[0] > 4, True)

    @unittest.skipIf(importlib.util.find_spec('torch') is None, 'torch is not installed')
    def test_probe_learns_a_visible_drop_and_adds_risk_scores(self):
        rng = np.random.default_rng(2)
        rows = [probe_row(rng, 'fit', s, n=32) for s in range(40)]+[probe_row(rng, 'heldout', s, n=32) for s in range(40, 60)]
        result = ss.probe_stage(rows)
        self.assertTrue(result['trained'])
        self.assertGreater(result['heldout_block_auc_real'], .95)
        self.assertGreater(result['heldout_block_auc_imagined'], .8)
        self.assertGreater(result['heldout_candidate_drop_auc_real'], .9)
        self.assertIn('min+1risk', rows[0]['picks']['wm'])
        chosen = [r['end_count'][r['picks']['true']['risk']] for r in rows]
        self.assertGreater(np.mean(chosen), np.mean([r['end_count'][0] for r in rows]))
        self.assertFalse(ss.probe_stage([probe_row(rng, 'fit', 1, count_before=0)])['trained'])

    def test_min_count_zero_keeps_empty_towers_as_negatives(self):
        rng = np.random.default_rng(3)
        rows = [probe_row(rng, 'fit', 1), probe_row(rng, 'fit', 2, count_before=0)]
        rows[1]['probe']['label'][:] = False          # nothing can drop from an empty table
        x1, y1 = ss.probe_examples(rows)
        x0, y0 = ss.probe_examples(rows, 'imagined', min_count=0)
        self.assertEqual((len(y1), len(y0)), (16, 32))
        self.assertFalse(y0[16:].any())
        np.testing.assert_array_equal(x0[:16], ss.probe_features(rows[0]['probe']['imagined'].reshape(-1, 3),
                                                                 rows[0]['probe']['goal'], rows[0]['probe']['current']))

    def test_final_gate_adds_risk_only_under_the_final_goal(self):
        rng = np.random.default_rng(4)
        rows = []
        for final in (False, True):
            r = probe_row(rng, 'heldout', 1, n=3, final_goal=final)
            r['nmin'] = {'true': np.array([0., .5, 1.]), 'wm': np.array([0., .5, 1.])}
            r['probe']['imagined'][:, :, 0] = np.array([[9.], [0.], [0.]], np.float16)   # candidate 0 is flagged
            r['probe']['real'][:] = r['probe']['imagined']
            rows.append(r)
        ss.add_probe_scores(rows, lambda f: (f[:, 0] > 1).astype(np.float64))
        for r, final in zip(rows, (False, True)):
            r['picks']['wm']['min'] = 0
            self.assertEqual(r['picks']['wm']['min+1risk'], 1)
            self.assertEqual(r['picks']['wm']['final+1risk'], 1 if final else 0)
            self.assertEqual(r['picks']['wm']['final+0.25risk'], 0)   # 0 + .25 < .5 even under the gate
        profile = ss.risk_profile(rows)
        self.assertEqual(profile['1']['decisions'], 2)
        self.assertEqual(profile['1']['final_goal_share'], .5)
        self.assertEqual(profile['1']['min_pick_risk'], 1.)
        self.assertEqual(profile['1']['override']['min+1risk'], 1.)
        self.assertEqual(profile['1']['override']['final+1risk'], .5)

    @unittest.skipIf(importlib.util.find_spec('torch') is None, 'torch is not installed')
    def test_probe_stage_can_train_on_imagined_latents_with_empty_towers(self):
        rng = np.random.default_rng(5)
        rows = [probe_row(rng, 'fit', s, n=32, count_before=s % 3) for s in range(60)]
        rows += [probe_row(rng, 'heldout', s, n=32, count_before=1+s % 2, final_goal=s % 2 == 0) for s in range(60, 80)]
        for r in rows:
            if r['count_before'] == 0:
                r['probe']['label'][:] = False
        result = ss.probe_stage(rows, train_source='imagined', min_count=0)
        self.assertEqual((result['train_source'], result['min_count']), ('imagined', 0))
        self.assertEqual(result['fit_blocks'], 60*32*4)
        self.assertGreater(result['heldout_block_auc_imagined'], .8)
        self.assertEqual(set(result['heldout_risk_profile']), {'1', '2'})
        self.assertIn('final+16risk', rows[0]['picks']['wm'])
        self.assertEqual(result['logit_shift'], 0.)

    @unittest.skipIf(importlib.util.find_spec('torch') is None, 'torch is not installed')
    def test_calibration_shifts_the_logit_by_the_class_weight(self):
        rng = np.random.default_rng(6)
        rows = [probe_row(rng, 'fit', s, n=32) for s in range(40)]+[probe_row(rng, 'heldout', s, n=32) for s in range(40, 50)]
        raw = ss.probe_stage([dict(r, picks={'true': {'min': 0}, 'wm': {'min': 0}}, probe=dict(r['probe']))
                              for r in rows])
        cal = ss.probe_stage(rows, calibrate=True)
        rate = cal['fit_positive_rate']
        self.assertAlmostEqual(cal['logit_shift'], np.log((1-rate)/rate), places=5)
        for key in ('heldout_block_auc_real', 'heldout_candidate_drop_auc_imagined'):
            self.assertAlmostEqual(cal[key], raw[key], delta=.01)   # a monotone shift keeps the ranking (up to float ties)
        self.assertLess(cal['heldout_risk_profile']['1']['min_pick_risk'], raw['heldout_risk_profile']['1']['min_pick_risk'])


class FileTests(unittest.TestCase):
    def write(self, folder, wm_pick):
        n, blocks = 3, 16
        true = np.full((2, n, blocks), 4., np.float32)
        true[:, 1, 3] = .1                       # candidate 1 touches the goal ...
        true[:, 1, 4:] = 9.                      # ... then leaves
        true[:, 2, 8:] = .5                      # candidate 2 arrives and stays
        available = np.ones((2, n, blocks), bool)
        available[:, 2, 12:] = False             # stopped early (success): held forward
        true[~available] = np.nan
        wm = np.full((2, n, blocks), 4., np.float32)
        wm[:, 0, 0] = 1.                         # the WM prefers candidate 0
        np.savez(folder/'branches.npz', decision=np.array([0, 3], np.int32), active_index=np.zeros(2, np.int16),
                 goal_threshold=np.full(2, .25, np.float32), count_before=np.array([1, 3], np.int8),
                 wm_pick=np.full(2, wm_pick, np.int16), latent_pick=np.ones(2, np.int16), task_pick=np.full(2, 2, np.int16),
                 executable=np.ones((2, n), bool), success=np.array([[False, False, True]]*2),
                 end_count=np.array([[1, 0, 4]]*2, np.int8), min_count=np.array([[1, 0, 1]]*2, np.int8),
                 available=available, block_count=np.ones((2, n, blocks), np.int8),
                 true_distance=true, wm_distance=wm)

    def test_decision_rows_scores_true_and_wm_distances(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.write(folder, wm_pick=0)
            rows = ss.decision_rows(folder/'branches.npz', 7, 0, 'fit', variants=False)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['picks']['true']['min'], 1)       # touches .1 then leaves
        self.assertEqual(rows[0]['picks']['true']['stay'], 2)      # .5 held to the end
        self.assertEqual(rows[0]['picks']['wm']['min'], 0)
        self.assertEqual(ss.sanity(rows)['wm_min_reproduces_a4_32_pick'], True)
        self.assertEqual(ss.metrics(rows, 'true', 'min')['drop_rate'], 1.)
        self.assertEqual(ss.metrics(rows, 'true', 'stay')['mean_regret'], 0.)
        result = ss.screen(rows+[dict(r, split='heldout', scene=8) for r in rows])
        self.assertEqual(result['heldout']['true']['stay']['count3+']['decisions'], 1)
        self.assertIn('end', result['chosen_on_fit'])
        text = ss.report(result, ss.sanity(rows), [dict(scene=7)])
        self.assertIn('`stay`', text)

    def test_sanity_flags_a_different_logged_pick(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.write(folder, wm_pick=2)
            rows = ss.decision_rows(folder/'branches.npz', 7, 0, 'fit', variants=False)
        check = ss.sanity(rows)
        self.assertFalse(check['wm_min_reproduces_a4_32_pick'])
        self.assertEqual(len(check['mismatches']), 2)


if __name__ == '__main__':
    unittest.main()
