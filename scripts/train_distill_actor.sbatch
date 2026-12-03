#!/bin/bash
#SBATCH --job-name=6280-v3-distill
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
# v3 teacher-student step 1: history goal actor from scratch on full-stack teacher episodes.
# Submit with --account/--partition/--qos/--gres; override STEPS/RUN_NAME/EXTRA for a smoke run.
# ACTOR=v3fh trains the frame-history actor; SELECT=val_loss also keeps best.pt (lowest validation FM loss).
set -euo pipefail

TASK_ROOT=${TASK_ROOT:?set TASK_ROOT to the v3 workspace}
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
RUN_NAME=${RUN_NAME:-v3-distill-s0}
STEPS=${STEPS:-60000}
ACTOR=${ACTOR:-v3}
SELECT=${SELECT:-final}
DERIVED=/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/dataset/derived
ENCODER=/mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/runtime-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export WANDB_CONSOLE=off
export WANDB_DISABLE_CODE=true

resume_args=()
if [[ -f "checkpoints/$RUN_NAME/train-state.pt" ]]; then
    resume_args=(--resume)
fi
wandb_args=()
if [[ -n "${WANDB_PROJECT:-}" ]]; then
    wandb_args=(--wandb-project "$WANDB_PROJECT" --wandb-run-name "$RUN_NAME" --wandb-run-id "$RUN_NAME")
    if [[ -n "${WANDB_ENTITY:-}" ]]; then wandb_args+=(--wandb-entity "$WANDB_ENTITY"); fi
fi
printf 'SLURM_JOB_ID=%s PARTITION=%s NODE=%s RESTART_COUNT=%s\n' \
    "${SLURM_JOB_ID:-none}" "${SLURM_JOB_PARTITION:-none}" "${SLURMD_NODENAME:-none}" "${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv
# shellcheck disable=SC2086
exec "$TASK_PYTHON" -u -m assignment.training.training.train_distill_policy \
    --cache "$DERIVED/jepa-cache-4cube-20k" --latents "$DERIVED/latents-smwm-c3" --encoder "$ENCODER" \
    --out "checkpoints/$RUN_NAME" --steps "$STEPS" --batch 1024 --microbatch 256 --lr 3e-4 --warmup 2000 \
    --ema 0.999 --seed 0 --eval-every 2000 --save-every 5000 --state-every 1000 --val-batch 1024 \
    --actor "$ACTOR" --select "$SELECT" ${EXTRA:-} "${wandb_args[@]}" "${resume_args[@]}"
