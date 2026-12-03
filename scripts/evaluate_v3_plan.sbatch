#!/bin/bash
#SBATCH --job-name=6280-v3-plan
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
# Closed-loop evaluation of v3 D groups from a frozen plan (notes/v3/d32/*.json): the plan names the actor,
# WM, goals, split, scenes, sample seeds, groups and output, and is checked with --experiment-plan.
#   sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 --cpus-per-task=20 \
#     --open-mode=append --export=ALL,TASK_ROOT=<workspace>,PLAN=notes/v3/d32/eval-plan.json scripts/evaluate_v3_plan.sbatch
# SMOKE=1: first plan scene, first sample seed, 100 control steps, one worker, output <output>-smoke, no plan
# check; SMOKE_GROUPS overrides the groups (e.g. "D-32 D-32-BRANCH-LOG" to check that the branch log
# reproduces D-32). DEVICE=cpu is allowed for smokes.
# Requeue/resume reuses only atomically completed episodes (episode.json written last).
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the v3 workspace}"
: "${PLAN:?Set PLAN to a frozen v3 plan}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
DEVICE=${DEVICE:-cuda}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

read_plan() { "$TASK_PYTHON" -c "import json, sys; v = json.load(open(sys.argv[1]))
for key in sys.argv[2].split('.'): v = v[key]
print('\n'.join(map(str, v)) if isinstance(v, list) else v)" "$PLAN" "$1"; }
actor=$(read_plan models.goal_actor.path)
expected=$(read_plan models.goal_actor.sha256)
actual=$(sha256sum "$actor" | cut -d' ' -f1)
if [[ "$actual" != "$expected" ]]; then echo "actor sha256 $actual != plan $expected" >&2; exit 1; fi
common=(--policy "$actor" --world-model "$(read_plan models.world_model.path)"
        --goals "$(read_plan models.goals.path)" --split "$(read_plan split)" --device "$DEVICE" --gpus 0)
OUT=$(read_plan output)
mapfile -t groups < <(read_plan groups)
mapfile -t samples < <(read_plan sample_seeds)
printf 'SLURM_JOB_ID=%s NODE=%s RESTART_COUNT=%s PLAN=%s\n' "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}" \
    "${SLURM_RESTART_COUNT:-0}" "$PLAN"
if [[ "$DEVICE" == cuda ]]; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
if [[ "${SMOKE:-0}" == 1 ]]; then
    read -r -a smoke_groups <<< "${SMOKE_GROUPS:-${groups[*]}}"
    scene=$(read_plan scene_seeds | head -1)
    exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor "${common[@]}" \
        --scenes "$scene" --sample-seeds "${samples[0]}" --groups "${smoke_groups[@]}" \
        --horizon 100 --workers 1 --videos 1 --out "$OUT-smoke"
fi
resume_args=()
if [[ -f "$OUT/run.json" ]]; then
    resume_args=(--resume)
fi
exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor "${common[@]}" \
    --scene-file "$PLAN" --sample-seeds "${samples[@]}" --groups "${groups[@]}" --experiment-plan "$PLAN" \
    --horizon "$(read_plan horizon)" --workers "$(read_plan workers)" --videos "$(read_plan videos)" \
    --out "$OUT" "${resume_args[@]}"
