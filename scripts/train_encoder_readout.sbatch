#!/bin/bash
#SBATCH --job-name=6280-encoder-readout
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=05:00:00
set -euo pipefail

: "${TASK_ROOT:?Set TASK_ROOT to the repository checkout}"
: "${TASK_PYTHON:?Set TASK_PYTHON to the project Python interpreter}"
: "${CACHE:?Set CACHE to derived/jepa-cache-4cube-20k}"
: "${LATENTS:?Set LATENTS to the E0 or E1 latent cache}"
: "${ENCODER:?Set ENCODER to the matching E0 or E1 checkpoint}"
: "${REFERENCE_POLICY:?Set REFERENCE_POLICY to the official policy checkpoint used for architecture only}"
: "${OUT:?Set OUT to a new actor output directory}"
: "${CELL:?Set CELL to E0-D0, E0-D1, E1-D0, or E1-D1}"

case "$CELL" in
  E0-D0|E1-D0) FILTER=all ;;
  E0-D1|E1-D1) FILTER=full_stack ;;
  *) echo "Unknown CELL: $CELL" >&2; exit 2 ;;
esac

cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

exec "$TASK_PYTHON" -u -m assignment.training.training.train_goal_policy \
  --cache "$CACHE" --latents "$LATENTS" --encoder "$ENCODER" \
  --random-init-from-policy "$REFERENCE_POLICY" --train-episode-filter "$FILTER" \
  --include-tail --out "$OUT" --log-dir "$OUT" --steps 50000 \
  --batch 256 --microbatch 64 --lr 1e-4 --weight-decay 1e-2 --warmup 1000 \
  --ema 0.999 --seed 0 --eval-every 1000 --save-every 5000 --state-every 1000
