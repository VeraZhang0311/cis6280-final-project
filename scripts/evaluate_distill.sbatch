#!/bin/bash
#SBATCH --job-name=6280-v3-eval
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
# Closed-loop D1-RANDOM vs D1-ZERO for a v3 distilled actor on the plan's development scenes.
#   sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 --cpus-per-task=20 \
#     --open-mode=append --export=ALL,TASK_ROOT=<workspace>,POLICY=<v3 policy.pt> scripts/evaluate_distill.sbatch
# SMOKE=1: first plan scene, sample seed 0, 100 control steps, one worker (DEVICE=cpu allowed).
# Requeue/resume reuses only atomically completed episodes (episode.json written last).
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the v3 workspace}"
: "${POLICY:?Set POLICY to the v3 actor checkpoint}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
PLAN=${PLAN:-notes/v3/distill/eval-plan.json}
DEVICE=${DEVICE:-cuda}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

read_plan() { "$TASK_PYTHON" -c "import json, sys; v = json.load(open('$PLAN'))
for key in sys.argv[1].split('.'): v = v[key]
print('\n'.join(map(str, v)) if isinstance(v, list) else v)" "$1"; }
common=(--policy "$POLICY" --world-model "$(read_plan models.world_model.path)"
        --goals "$(read_plan models.goals.path)" --device "$DEVICE" --gpus 0)
if [[ "$DEVICE" == cuda ]]; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
if [[ "${SMOKE:-0}" == 1 ]]; then
    OUT=${OUT:-outputs/planning/v3/distill-smoke}
    scene=$(read_plan scene_seeds | head -1)
    exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor "${common[@]}" \
        --scenes "$scene" --sample-seeds 0 --groups D1-RANDOM D1-ZERO \
        --horizon 100 --workers 1 --videos 1 --out "$OUT"
fi
OUT=${OUT:-outputs/planning/v3/distill}
resume_args=()
if [[ -f "$OUT/run.json" ]]; then
    resume_args=(--resume)
fi
mapfile -t groups < <(read_plan groups)
mapfile -t samples < <(read_plan sample_seeds)
exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor "${common[@]}" \
    --scene-file "$PLAN" --sample-seeds "${samples[@]}" --groups "${groups[@]}" \
    --horizon "$(read_plan horizon)" --workers "$(read_plan workers)" --videos "$(read_plan videos)" \
    --out "$OUT" "${resume_args[@]}"
