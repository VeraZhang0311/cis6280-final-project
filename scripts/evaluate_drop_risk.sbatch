#!/bin/bash
#SBATCH --job-name=6280-drop-risk
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
# Closed-loop A4-32 vs drop-risk planner modes on the development scenes. PLAN (default
# notes/v2/drop-risk/plan.json) fixes models, groups and seeds; a plan with models.risk_probe_v2 also
# passes --risk-probe-v2. OUT overrides the output folder.
#   sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 \
#     --cpus-per-task=20 --open-mode=append --export=ALL,TASK_ROOT=<isolated workspace> scripts/evaluate_drop_risk.sbatch
# SMOKE=1: first plan scene, sample seed 0, 100 control steps, one worker, groups SMOKE_GROUPS
# (default: A4-32 A4-32-RISK4).
# Requeue/resume reuses only atomically completed episodes (episode.json written last).
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the isolated workspace}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
PLAN=${PLAN:-notes/v2/drop-risk/plan.json}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

read_plan() { "$TASK_PYTHON" -c "import json, sys; v = json.load(open('$PLAN'))
for key in sys.argv[1].split('.'): v = v[key]
print('\n'.join(map(str, v)) if isinstance(v, list) else v)" "$1"; }
common=(--policy "$(read_plan models.goal_actor.path)" --a4-cumulative-step 120000
        --world-model "$(read_plan models.world_model.path)" --goals "$(read_plan models.goals.path)"
        --risk-probe "$(read_plan models.risk_probe.path)" --gpus 0)
probe2=$("$TASK_PYTHON" -c "import json; print(json.load(open('$PLAN'))['models'].get('risk_probe_v2', {}).get('path', ''))")
if [[ -n "$probe2" ]]; then
    common+=(--risk-probe-v2 "$probe2")
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
if [[ "${SMOKE:-0}" == 1 ]]; then
    OUT=${OUT:-outputs/planning/v2/drop-risk-smoke}
    scene=$(read_plan scene_seeds | head -1)
    exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor "${common[@]}" \
        --scenes "$scene" --sample-seeds 0 --groups ${SMOKE_GROUPS:-A4-32 A4-32-RISK4} \
        --horizon 100 --workers 1 --videos 1 --out "$OUT"
fi
OUT=${OUT:-outputs/planning/v2/drop-risk}
resume_args=()
if [[ -f "$OUT/run.json" ]]; then
    resume_args=(--resume)
fi
mapfile -t groups < <(read_plan groups)
mapfile -t samples < <(read_plan sample_seeds)
exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor "${common[@]}" \
    --scene-file "$PLAN" --sample-seeds "${samples[@]}" --groups "${groups[@]}" --experiment-plan "$PLAN" \
    --horizon "$(read_plan horizon)" --workers "$(read_plan workers)" --videos "$(read_plan videos)" \
    --out "$OUT" "${resume_args[@]}"
