#!/bin/bash
#SBATCH --job-name=6280-oracle
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
# Submit with the plan's worker count plus a few CPUs for the main process, e.g.:
#   sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 \
#     --cpus-per-task=20 --export=ALL,TASK_ROOT=<isolated workspace> scripts/evaluate_oracle.sbatch
# Requeue/resume reuses only atomically completed episodes (episode.json written last).
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the isolated oracle workspace}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
PLAN=${PLAN:-notes/v2/oracle/plan.json}
OUT=${OUT:-outputs/planning/v2/oracle}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

resume_args=()
if [[ -f "$OUT/run.json" ]]; then
    resume_args=(--resume)
fi
read_plan() { "$TASK_PYTHON" -c "import json, sys; v = json.load(open('$PLAN'))[sys.argv[1]]; print('\n'.join(map(str, v)) if isinstance(v, list) else v)" "$1"; }
mapfile -t groups < <(read_plan groups)
mapfile -t samples < <(read_plan sample_seeds)
workers=$(read_plan workers)
videos=$(read_plan videos)
horizon=$(read_plan horizon)
nvidia-smi --query-gpu=name,memory.total --format=csv
exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor \
    --policy /mnt/projects/ll/tianzizh/cis6280-v2-a4-eval120k-20261104/checkpoints/goal-actor-a4-120k-ema.pt \
    --a4-cumulative-step 120000 \
    --world-model /mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt \
    --goals /mnt/projects/ll/tianzizh/cis6280-final-project/dataset/goals/scripted-val100-every80/goals.npz \
    --scene-file "$PLAN" --sample-seeds "${samples[@]}" --groups "${groups[@]}" \
    --experiment-plan "$PLAN" \
    --horizon "$horizon" --workers "$workers" --gpus 0 --videos "$videos" --out "$OUT" \
    "${resume_args[@]}"
