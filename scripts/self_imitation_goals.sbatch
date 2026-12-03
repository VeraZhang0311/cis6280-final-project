#!/bin/bash
#SBATCH --job-name=6280-v3-goals
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
# Reference goals (scripted nominal + recovery, subgoal every 80 steps) for the v3 self-imitation candidates.
#   sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 --cpus-per-task=16 \
#     --open-mode=append --export=ALL,TASK_ROOT=<workspace> scripts/self_imitation_goals.sbatch
# Reads $CANDIDATES/chunk-*.json and writes $GOALS/chunk-*/goals.npz; finished chunks are skipped on requeue.
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the v3 workspace}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
CANDIDATES=${CANDIDATES:-dataset/v3-self-imitation/candidates}
GOALS=${GOALS:-dataset/v3-self-imitation/goals}
WORKERS=${WORKERS:-16}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf 'SLURM_JOB_ID=%s NODE=%s RESTART_COUNT=%s\n' "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}" "${SLURM_RESTART_COUNT:-0}"
for chunk in "$CANDIDATES"/chunk-*.json; do
    name=$(basename "$chunk" .json)
    if [[ -f "$GOALS/$name/goals.npz" && -f "$GOALS/$name/goals.json" ]]; then
        echo "skip $name (done)"
        continue
    fi
    rm -rf "$GOALS/$name"
    "$TASK_PYTHON" -u -m assignment.training.planning.goals --out "$GOALS/$name" --split val \
        --scene-file "$chunk" --stages 4 --horizon 1795 --resolution 128 --every 80 --gpus 0 --workers "$WORKERS"
done
echo "goals done"
