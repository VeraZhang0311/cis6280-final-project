#!/bin/bash
#SBATCH --job-name=6280-oracle-smoke
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
# Submit with: sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 \
#   --export=ALL,TASK_ROOT=<isolated workspace> scripts/smoke_oracle.sbatch
# One scene, 100 control steps (20 decisions; the first 5 use full 16-block branches),
# so the per-decision oracle cost can be measured before sizing the full screen.
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the isolated oracle workspace}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv
exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor \
    --policy /mnt/projects/ll/tianzizh/cis6280-v2-a4-eval120k-20261104/checkpoints/goal-actor-a4-120k-ema.pt \
    --a4-cumulative-step 120000 \
    --world-model /mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt \
    --goals /mnt/projects/ll/tianzizh/cis6280-final-project/dataset/goals/scripted-val100-every80/goals.npz \
    --scenes 100038 --sample-seeds 0 --groups A4-32 A4-32-ORACLE-LATENT A4-32-ORACLE-TASK \
    --horizon 100 --workers 1 --gpus 0 --videos 1 --out outputs/planning/v2/oracle-smoke
