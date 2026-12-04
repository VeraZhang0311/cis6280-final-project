#!/bin/bash
#SBATCH --job-name=6280-v3-joint
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
# Joint finetuning of the smwm-c3 encoder and world model with the v3-FH actor on the v3 teacher data.
# INTENT=1 adds the goal-intent loss (weight 1); INTENT=0 is the control arm. BETA is the beta-NLL exponent of
# the intent objective in both arms (default 1; the control's intent head trains on detached latents). Submit with
# --account/--partition/--qos/--gres; override STEPS/RUN_NAME/EXTRA for a smoke run.
set -euo pipefail

TASK_ROOT=${TASK_ROOT:?set TASK_ROOT to the v3 workspace}
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
INTENT=${INTENT:?set INTENT to the intent loss weight (0 = control)}
RUN_NAME=${RUN_NAME:-joint-intent$INTENT-s0}
STEPS=${STEPS:-20000}
BETA=${BETA:-1}
DERIVED=/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/dataset/derived
WM=/mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt
ACTOR=checkpoints/v3fh-s0/best.pt
ACTOR_SHA=7f5796627447e33aa32c55effd23361649efcb1d54836d51f1c008c350a509b5
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/runtime-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

resume_args=()
if [[ -f "checkpoints/$RUN_NAME/train-state.pt" ]]; then
    resume_args=(--resume)
fi
printf 'SLURM_JOB_ID=%s PARTITION=%s NODE=%s RESTART_COUNT=%s\n' \
    "${SLURM_JOB_ID:-none}" "${SLURM_JOB_PARTITION:-none}" "${SLURMD_NODENAME:-none}" "${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv
# shellcheck disable=SC2086
exec "$TASK_PYTHON" -u -m assignment.training.training.joint_finetune \
    --cache "$DERIVED/jepa-cache-4cube-20k" --latents "$DERIVED/latents-smwm-c3" --frames dataset/v3-frames \
    --wm "$WM" --actor "$ACTOR" --expected-actor-sha256 "$ACTOR_SHA" --out "checkpoints/$RUN_NAME" \
    --intent-weight "$INTENT" --intent-beta "$BETA" --steps "$STEPS" --batch 256 --microbatch 64 --workers 12 --seed 0 \
    ${EXTRA:-} "${resume_args[@]}"
