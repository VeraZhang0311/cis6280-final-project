"""report/run_benchmark.py builds the official Stage 5 commands; report/make_tables.py computes the report tables."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from assignment.training.planning import evaluate

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'report'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_benchmark, make_tables = load('run_benchmark'), load('make_tables')
SPEC = run_benchmark.load_spec()


def option(args, name):
    return args[args.index(name)+1] if name in args else None


class RunSpecTests(unittest.TestCase):
    def test_benchmark_is_the_official_one(self):
        b = SPEC['benchmark']
        self.assertEqual((b['scenes'], b['sample_seeds'], b['target_count'], b['horizon']), (300, [0, 2, 3], 4, 1795))

    def test_runs_are_evaluator_kinds_with_known_models_and_every_run_is_in_a_job(self):
        jobs = [run for runs in SPEC['jobs'].values() for run in runs]
        self.assertEqual(sorted(jobs), sorted(SPEC['runs']))
        for run, r in SPEC['runs'].items():
            self.assertIn(r['kind'], ('df', *evaluate.GOAL_KINDS), run)
            self.assertIn(r['policy'], SPEC['models'])
            self.assertIn(r['wm'], SPEC['models'])
        for m in SPEC['models'].values():
            self.assertEqual(len(m['sha256']), 64)

    def test_run_ids(self):
        self.assertEqual(run_benchmark.run_ids(SPEC, ['main'], 'official'), ['main', 'baseline-planner', 'baseline-policy'])
        with self.assertRaises(ValueError):
            run_benchmark.run_ids(SPEC, ['nope'])
        with self.assertRaises(ValueError):
            run_benchmark.run_ids(SPEC)


class CommandTests(unittest.TestCase):
    def test_course_baselines_match_the_stage5_commands(self):
        planner = run_benchmark.evaluate_args(SPEC, 'baseline-planner', Path('out'), 300, 1795, 2, 16)
        self.assertEqual(option(planner, '--kind'), 'goal')
        self.assertEqual(json.loads(option(planner, '--configs')), dict(candidates=16, generate=16, execute=1, tau=.25))
        self.assertEqual(option(planner, '--goals'), SPEC['benchmark']['goals']['path'])
        policy = run_benchmark.evaluate_args(SPEC, 'baseline-policy', Path('out'), 300, 1795, 0, 16)
        self.assertEqual(option(policy, '--kind'), 'df')
        self.assertIsNone(option(policy, '--goals'))
        self.assertEqual(json.loads(option(policy, '--configs')), dict(generate=16, execute=1))
        for args in (planner, policy):
            self.assertEqual(args[0], SPEC['models']['course-policy']['path'])
            self.assertEqual(option(args, '--world-model'), SPEC['models']['course-wm']['path'])

    def test_main_run(self):
        args = run_benchmark.evaluate_args(SPEC, 'main', Path('out/main'), 300, 1795, 3, 16)
        self.assertEqual(args[0], SPEC['models']['joint-actor']['path'])
        self.assertEqual(option(args, '--world-model'), SPEC['models']['joint-wm']['path'])
        self.assertEqual(option(args, '--kind'), 'D-32-X4')
        self.assertIsNone(option(args, '--configs'))
        self.assertEqual([option(args, k) for k in ('--scenes', '--target-count', '--horizon', '--sample-seeds')],
                         ['300', '4', '1795', '3'])
        self.assertEqual(option(args, '--out-dir'), str(Path('out/main')))

    def test_report_done_matches_evaluator_names(self):
        with tempfile.TemporaryDirectory() as d:
            stem = 'final.actor.D-32-X4.default.val-t4.wm-final-wm.scripted-val300-every80.seed100000-n300-h1795'
            Path(d, stem+'.json').write_text('{}')
            Path(d, stem+'.sample3.json').write_text('{}')
            Path(d, stem.replace('n300', 'n1').replace('h1795', 'h100')+'.sample2.json').write_text('{}')
            self.assertTrue(run_benchmark.report_done(d, 300, 1795, 0))
            self.assertTrue(run_benchmark.report_done(d, 300, 1795, 3))
            self.assertFalse(run_benchmark.report_done(d, 300, 1795, 2))


def episode(scene, peak, final, success, agent_s=10.):
    return dict(scene_seed=scene, max_placed=peak, final_count=final, success=success, agent_s=agent_s, seconds=20.)


class TableTests(unittest.TestCase):
    def write(self, directory, run, seed, episodes):
        path = Path(directory, run)
        path.mkdir(parents=True, exist_ok=True)
        suffix = f'.sample{seed}' if seed else ''
        (path/f'x.seed100000-n2-h1795{suffix}.json').write_text(json.dumps(dict(
            code='abc', kind='k', policy='p', world_model='w', config={}, sample_seed=seed, wall_s=1.,
            summary=dict(mean_max_placed=sum(e['max_placed'] for e in episodes)/len(episodes)), episodes=episodes)))

    def test_tables_pair_by_scene_and_seed(self):
        with tempfile.TemporaryDirectory() as d:
            for seed in (0, 2):
                self.write(d, 'main', seed, [episode(1, 4, 3, True, 30.), episode(2, 3, 2, False, 30.)])
                self.write(d, 'baseline-planner', seed, [episode(1, 2, 1, False, 60.), episode(2, 1, 0, False, 60.)])
            result = make_tables.build(d, SPEC)
        self.assertEqual(set(result['runs']), {'main', 'baseline-planner'})
        main = result['runs']['main']
        self.assertEqual((main['episodes'], main['scenes'], main['mean_boxes'], main['final'], main['success']),
                         (4, 2, 3.5, 2.5, .5))
        self.assertEqual(main['reached']['placed>=4'], .5)
        diff = result['tables']['official']['diffs'][0]
        self.assertEqual((diff['a'], diff['b'], diff['pairs'], diff['mean_boxes']), ('main', 'baseline-planner', 4, 2.))
        self.assertEqual(diff['mean_boxes_ci'], [2., 2.])
        self.assertAlmostEqual(result['compute']['ratio'], .5)
        self.assertEqual(result['performance_points'], 20)
        self.assertIn('Official results', make_tables.markdown(result))

    def test_performance_points(self):
        self.assertEqual(make_tables.performance_points(1.41), 10)
        self.assertEqual(make_tables.performance_points(1.0), 6)
        self.assertEqual(make_tables.performance_points(3.05), 20)
        self.assertEqual(make_tables.performance_points(0.), 0)


if __name__ == '__main__':
    unittest.main()
