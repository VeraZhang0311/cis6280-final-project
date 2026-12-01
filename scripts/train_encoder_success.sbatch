#!/bin/bash
#SBATCH --job-name=6280-encoder-success
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
set -euo pipefail

: "${TASK_ROOT:?Set TASK_ROOT to the repository checkout}"
: "${TASK_PYTHON:?Set TASK_PYTHON to the project Python interpreter}"
: "${CACHE:?Set CACHE to derived/jepa-cache-4cube-20k}"
: "${RELEASED_ENCODER:?Set RELEASED_ENCODER to the released SMWM-C3 checkpoint}"
: "${OUT:?Set OUT to a new experiment output directory}"

cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

"$TASK_PYTHON" -u scripts/audit_encoder_cohorts.py \
  --cache "$CACHE" --out "$OUT/cohort-audit.json"

exec "$TASK_PYTHON" -u -m assignment.training.training.train_jepa \
  --cache "$CACHE" --out "$OUT/encoder-e1" \
  --init-model "$RELEASED_ENCODER" --train-episode-filter full_stack \
  --method smwm --context 3 --batch 256 --lr 3e-5 --weight-decay 1e-3 \
  --steps 25000 --warmup 1000 --workers 8 --eval-every 1000 --save-every 5000 \
  --eval-windows 256 --eval-context 80 --eval-horizon 16 --seed 0
