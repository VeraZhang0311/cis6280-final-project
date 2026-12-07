#!/bin/bash
#SBATCH --job-name=6280-official
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
# Stage 5 benchmark (assignment/training/README.md): planning/evaluate.py on the 300 val scenes with sample seeds
# 0 2 3, target count 4, horizon 1795. Only the agent is ours: --kind is a GoalActorAgent mode (e.g. D-32-X4,
# D-32-XMIN) with an actor/WM pair. The job first runs a 100-step smoke on one scene, then the benchmark.
#   sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 --cpus-per-task=20 \
#     --open-mode=append -o logs/official-<kind>-%j.log \
#     --export=ALL,TASK_ROOT=<workspace>,KIND=D-32-X4,POLICY=<actor.pt>,WM=<wm.pt>,GOALS=<goals.npz>,OUT=<dir> \
#     scripts/evaluate_official.sbatch
# POLICY_SHA256 / WM_SHA256 / GOALS_SHA256, when set, must match the files.
# EARLY_STOP=<scorer.pt> (optional, with EARLY_STOP_SHA256) wraps the agent in planning/early_stop.StopAgent.
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the workspace}"
: "${KIND:?Set KIND to a GoalActorAgent mode}"
: "${POLICY:?Set POLICY to the actor checkpoint}"
: "${WM:?Set WM to the world-model checkpoint}"
: "${GOALS:?Set GOALS to the 300-scene goals.npz}"
: "${OUT:?Set OUT to the report directory}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
WORKERS=${WORKERS:-16}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

printf 'SLURM_JOB_ID=%s NODE=%s RESTART_COUNT=%s KIND=%s\n' "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}" \
    "${SLURM_RESTART_COUNT:-0}" "$KIND"
nvidia-smi --query-gpu=name,memory.total --format=csv
pairs=("POLICY:${POLICY_SHA256:-}" "WM:${WM_SHA256:-}" "GOALS:${GOALS_SHA256:-}")
[[ -n "${EARLY_STOP:-}" ]] && pairs+=("EARLY_STOP:${EARLY_STOP_SHA256:-}")
for pair in "${pairs[@]}"; do
    name=${pair%%:*}; expected=${pair#*:}; file=${!name}
    actual=$(sha256sum "$file" | cut -d' ' -f1)
    echo "$name $file $actual"
    if [[ -n "$expected" && "$actual" != "$expected" ]]; then echo "$name sha256 $actual != $expected" >&2; exit 1; fi
done

common=("$POLICY" --world-model "$WM" --kind "$KIND" --goals "$GOALS" --gpus 0)
[[ -n "${EARLY_STOP:-}" ]] && common+=(--configs "{\"early_stop\": \"$EARLY_STOP\"}")
"$TASK_PYTHON" -u -m assignment.training.planning.evaluate "${common[@]}" \
    --scenes 1 --target-count 4 --horizon 100 --sample-seeds 0 --workers 1 --out-dir "$OUT-smoke"
exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate "${common[@]}" \
    --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 --workers "$WORKERS" --out-dir "$OUT"
