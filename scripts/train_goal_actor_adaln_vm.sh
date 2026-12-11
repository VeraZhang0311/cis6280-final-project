#!/usr/bin/env bash
# Train the AdaLN subgoal-conditioned actor on a single-GPU VM (no Slurm), with the A4 recipe:
#   stage 1: 50k steps from the official actor, LR 3e-5        (A4 stage 1)
#   stage 2: 50k steps, LR 1e-4, parent RNG continued          (A4 stage 2)
#   stage 3: tail coverage, 50k-step schedule, LR 1e-4         (A4 tail; A4 used its step-020000 EMA)
# Each stage is skipped once its policy.pt exists and resumed from train-state.pt after an interruption,
# so rerunning this script after a VM stop continues where it left off. Run it inside tmux.
#
#   bash scripts/train_goal_actor_adaln_vm.sh
#   WANDB_PROJECT=6280_actor bash scripts/train_goal_actor_adaln_vm.sh   # optional online logging
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-.venv/bin/python}
DATA=${DATA:-$HOME/cis6280-data}
RUN=${RUN:-goal-actor-adaln-s0}
OUT=${OUT:-$HOME/cis6280-runs/$RUN}
TAIL_STEPS=${TAIL_STEPS:-50000}
DERIVED=$DATA/dataset/derived
ENCODER=$DATA/checkpoints/jepa/smwm-c3/model.pt
OFFICIAL=$DATA/checkpoints/policy/df-smwm-c1-sigma04/policy.pt
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1 WANDB_CONSOLE=off WANDB_DISABLE_CODE=true

if [[ ! -f $DERIVED/latents-smwm-c3/latents.f16 || ! -f $ENCODER || ! -f $OFFICIAL ]]; then
    HF=$(dirname "$PYTHON")/hf
    "$HF" download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir "$DATA/dataset" \
        --include "derived/jepa-cache-4cube-20k/*" "derived/latents-smwm-c3/*"
    "$HF" download YongYong/cis6280-stack-world-models-v2 \
        jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir "$DATA/checkpoints"
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

stage() {  # stage <name> <args...>
    local name=$1; shift
    local dir=$OUT/$name
    if [[ -f $dir/policy.pt ]]; then echo "== $name done: $dir/policy.pt"; return; fi
    local extra=()
    [[ -f $dir/train-state.pt ]] && extra+=(--resume)
    [[ -n ${WANDB_PROJECT:-} ]] && extra+=(--wandb-project "$WANDB_PROJECT" --wandb-run-name "$RUN-$name"
                                          --wandb-run-id "$RUN-$name")
    echo "== $name ${extra[*]}"
    "$PYTHON" -u -m assignment.training.training.train_goal_policy \
        --cache "$DERIVED/jepa-cache-4cube-20k" --latents "$DERIVED/latents-smwm-c3" --encoder "$ENCODER" \
        --out "$dir" --batch 256 --microbatch 64 --warmup 1000 --ema 0.999 --seed 0 \
        --eval-every 1000 --save-every 5000 --state-every 1000 "$@" "${extra[@]}" 2>&1 | tee -a "$OUT/$name.log"
}

mkdir -p "$OUT"
stage stage1 --init-policy "$OFFICIAL" --architecture adaln --steps 50000 --lr 3e-5
stage stage2 --init-goal-policy "$OUT/stage1/policy.pt" --init-training-state "$OUT/stage1/train-state.pt" \
    --steps 50000 --lr 1e-4
stage tail --init-goal-policy "$OUT/stage2/policy.pt" --include-tail --expected-prior-steps 100000 \
    --steps "$TAIL_STEPS" --lr 1e-4
echo "Cumulative-120k checkpoint (matches A4-32): $OUT/tail/step-020000.pt"
