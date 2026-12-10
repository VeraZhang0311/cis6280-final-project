"""Run report runs (report/runs.json) with the official evaluator, one report per sample seed.

For each run: check the sha256 of its policy, world model and goals; run a 100-step smoke on one scene; then run
planning/evaluate.py on the 300 val scenes once per sample seed (0, 2, 3), skipping seeds whose report already exists,
so a requeued job resumes. The evaluator, scenes, seeds, horizon, target count and metric are the official ones; each
call is exactly the Stage 5 command with `--sample-seeds <s>`.

  python report/run_benchmark.py --runs main baseline-planner --out outputs/report/val300
  python report/run_benchmark.py --job official --out outputs/report/val300 --dry-run

Reports go to <out>/<run>/; smoke reports to <out>-smoke/<run>/. <out>/<run>/commands.jsonl records every command with
the job id, node, GPU and the commit of this checkout.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT/'report'/'runs.json'


def load_spec(path=SPEC):
    return json.loads(Path(path).read_text())


def run_ids(spec, runs=None, job=None):
    ids = list(runs or [])+list(spec['jobs'][job] if job else [])
    unknown = [r for r in ids if r not in spec['runs']]
    if not ids or unknown:
        raise ValueError(f'unknown or no runs: {unknown or ids}')
    return list(dict.fromkeys(ids))


def evaluate_args(spec, run, out_dir, scenes, horizon, seed, workers):
    """Arguments of planning/evaluate.py for one run and one sample seed."""
    r, models, bench = spec['runs'][run], spec['models'], spec['benchmark']
    args = [models[r['policy']]['path'], '--world-model', models[r['wm']]['path'], '--kind', r['kind']]
    if r['kind'] != 'df':
        args += ['--goals', bench['goals']['path']]
    if r.get('configs'):
        args += ['--configs', json.dumps(r['configs'], separators=(',', ':'))]
    return args+['--scenes', str(scenes), '--target-count', str(bench['target_count']), '--horizon', str(horizon),
                 '--sample-seeds', str(seed), '--gpus', '0', '--workers', str(workers), '--out-dir', str(out_dir)]


def report_done(out_dir, scenes, horizon, seed):
    """Whether evaluate.py already wrote the report of this sample seed (one run per directory)."""
    suffix = f'-n{scenes}-h{horizon}' + (f'.sample{seed}' if seed else '')
    return any(f.name.endswith(suffix+'.json') for f in Path(out_dir).glob('*.json'))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_inputs(spec, run):
    r = spec['runs'][run]
    files = [spec['models'][r['policy']], spec['models'][r['wm']]]
    if r['kind'] != 'df':
        files.append(spec['benchmark']['goals'])
    for item in files:
        actual = sha256(item['path'])
        if actual != item['sha256']:
            raise SystemExit(f"sha256 of {item['path']} is {actual}, expected {item['sha256']}")


def environment():
    def out(cmd):
        try:
            return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return dict(job=os.environ.get('SLURM_JOB_ID'), node=os.environ.get('SLURMD_NODENAME') or socket.gethostname(),
                gpu=out(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader']), commit=out(['git', 'rev-parse', 'HEAD']),
                restart=os.environ.get('SLURM_RESTART_COUNT', '0'))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='*', default=[])
    p.add_argument('--job', help='a job name of runs.json; its runs are added to --runs')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--spec', type=Path, default=SPEC)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--no-smoke', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='print the commands only')
    args = p.parse_args()
    spec = load_spec(args.spec)
    bench = spec['benchmark']
    runs = run_ids(spec, args.runs, args.job)
    env = environment()
    print(json.dumps(dict(runs=runs, **env)), flush=True)
    todo = {run: [s for s in bench['sample_seeds'] if not report_done(args.out/run, bench['scenes'], bench['horizon'], s)]
            for run in runs}
    for run in runs:
        if not args.dry_run:
            check_inputs(spec, run)
        if todo[run] and not args.no_smoke:
            smoke = evaluate_args(spec, run, Path(f'{args.out}-smoke')/run, 1, 100, 0, 1)
            print(' '.join(['$', 'python -m assignment.training.planning.evaluate', *smoke]), flush=True)
            if not args.dry_run:
                subprocess.run([args.python, '-u', '-m', 'assignment.training.planning.evaluate', *smoke], cwd=ROOT,
                               check=True)
    for run in runs:
        for seed in todo[run]:
            cmd = evaluate_args(spec, run, args.out/run, bench['scenes'], bench['horizon'], seed, bench['workers'])
            print(' '.join(['$', 'python -m assignment.training.planning.evaluate', *cmd]), flush=True)
            if args.dry_run:
                continue
            (args.out/run).mkdir(parents=True, exist_ok=True)
            with open(args.out/run/'commands.jsonl', 'a') as f:
                f.write(json.dumps(dict(run=run, sample_seed=seed, argv=cmd, **env))+'\n')
            subprocess.run([args.python, '-u', '-m', 'assignment.training.planning.evaluate', *cmd], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
