#!/bin/bash
#SBATCH --job-name=6280-report
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
# Report runs (report/runs.json) on the Stage 5 benchmark: planning/evaluate.py on the 300 val scenes, sample seeds
# 0 2 3, through report/run_benchmark.py (sha256 checks, a 100-step smoke per run, then one report per sample seed;
# seeds already written are skipped, so a requeue resumes). JOB is a job of runs.json; its runs share one GPU and node,
# so agent_s is comparable within a job (the "official" job holds the submitted config and both course baselines).
# Any 48 GB GPU works; run_benchmark.py records the GPU and node of every run in <OUT>/<run>/commands.jsonl.
#   sbatch --account=liu-account --partition=batch --qos=normal --gres=gpu:1 --constraint='l40|l40s|a40|a6000' \
#     --cpus-per-task=16 --requeue --open-mode=append -o logs/report-<job>-%j.log \
#     --export=ALL,TASK_ROOT=<git checkout>,JOB=official,OUT=outputs/report/val300 scripts/evaluate_report.sbatch
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to a git checkout of this repository}"
: "${JOB:?Set JOB to a job of report/runs.json}"
: "${OUT:?Set OUT to the report directory}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

printf 'SLURM_JOB_ID=%s PARTITION=%s NODE=%s RESTART_COUNT=%s JOB=%s COMMIT=%s\n' "${SLURM_JOB_ID:-none}" \
    "${SLURM_JOB_PARTITION:-none}" "${SLURMD_NODENAME:-none}" "${SLURM_RESTART_COUNT:-0}" "$JOB" \
    "$(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv
exec "$TASK_PYTHON" -u report/run_benchmark.py --job "$JOB" --out "$OUT" --python "$TASK_PYTHON"
