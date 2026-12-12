#!/bin/bash
#SBATCH --job-name=6280-adaln-actor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
# Slurm version of scripts/train_goal_actor_adaln_vm.sh on GRASP: the AdaLN subgoal-conditioned actor with the A4
# recipe (stage 1: 50k steps from the official actor, LR 3e-5; stage 2: 50k steps, LR 1e-4, parent RNG continued;
# tail: include-tail, 50k-step schedule, LR 1e-4). Like A4, the evaluated checkpoint is the tail's step-020000 EMA
# (cumulative 120k), so the tail stops once that file is written and the next log line confirms it is complete.
# Each stage is skipped once its policy.pt (tail: step-020000.pt) exists and resumes from train-state.pt after a
# requeue.
#   sbatch --account=liu-account --partition=batch --qos=normal --gres=gpu:1 --constraint='l40|l40s|a40|a6000' \
#     --open-mode=append -o logs/train-adaln-%j.log --export=ALL,TASK_ROOT=$PWD scripts/train_goal_actor_adaln.sbatch
set -euo pipefail

TASK_ROOT=${TASK_ROOT:?set TASK_ROOT to the workspace}
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
DERIVED=/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/dataset/derived
ENCODER=/mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt
OFFICIAL=/mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/policy/df-smwm-c1-sigma04/policy.pt
RUN=${RUN:-goal-actor-adaln-s0}
OUT=$TASK_ROOT/checkpoints/$RUN
KEEP_STEP=${KEEP_STEP:-20000}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/runtime-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export WANDB_CONSOLE=off WANDB_DISABLE_CODE=true WANDB_MODE=disabled
printf 'SLURM_JOB_ID=%s PARTITION=%s NODE=%s RESTART_COUNT=%s COMMIT=%s\n' "${SLURM_JOB_ID:-none}" \
    "${SLURM_JOB_PARTITION:-none}" "${SLURMD_NODENAME:-none}" "${SLURM_RESTART_COUNT:-0}" "$(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p "$OUT"

run_stage() {  # run_stage <name> <args...>: trainer command of one stage, resuming if a train-state exists
    local name=$1; shift
    local dir=$OUT/$name extra=()
    [[ -f $dir/train-state.pt ]] && extra+=(--resume)
    echo "== $name ${extra[*]:-}"
    "$TASK_PYTHON" -u -m assignment.training.training.train_goal_policy \
        --cache "$DERIVED/jepa-cache-4cube-20k" --latents "$DERIVED/latents-smwm-c3" --encoder "$ENCODER" \
        --out "$dir" --batch 256 --microbatch 64 --warmup 1000 --ema 0.999 --seed 0 \
        --eval-every 1000 --save-every 5000 --state-every 1000 "$@" "${extra[@]}"
}

if [[ ! -f $OUT/stage1/policy.pt ]]; then
    run_stage stage1 --init-policy "$OFFICIAL" --architecture adaln --steps 50000 --lr 3e-5 >> "$OUT/stage1.log" 2>&1
fi
echo "== stage1 done: $(sha256sum "$OUT/stage1/policy.pt")"
if [[ ! -f $OUT/stage2/policy.pt ]]; then
    run_stage stage2 --init-goal-policy "$OUT/stage1/policy.pt" --init-training-state "$OUT/stage1/train-state.pt" \
        --steps 50000 --lr 1e-4 >> "$OUT/stage2.log" 2>&1
fi
echo "== stage2 done: $(sha256sum "$OUT/stage2/policy.pt")"

keep=$(printf '%s/tail/step-%06d.pt' "$OUT" "$KEEP_STEP")
next=$((KEEP_STEP + 1000))
if [[ ! -f $keep ]] || ! grep -q "\"step\": $next," "$OUT/tail.log" 2>/dev/null; then
    run_stage tail --init-goal-policy "$OUT/stage2/policy.pt" --include-tail --expected-prior-steps 100000 \
        --steps 50000 --lr 1e-4 >> "$OUT/tail.log" 2>&1 &
    trainer=$!
    # step-NNNNNN.pt is written with a plain torch.save; the eval line of the next 1000 steps proves it is complete.
    until [[ -f $keep ]] && grep -q "\"step\": $next," "$OUT/tail.log"; do
        if ! kill -0 "$trainer" 2>/dev/null; then wait "$trainer"; break; fi
        sleep 30
    done
    kill "$trainer" 2>/dev/null || true
    wait "$trainer" 2>/dev/null || true
fi
[[ -f $keep ]] || { echo "missing $keep" >&2; exit 1; }
echo "== tail kept: $(sha256sum "$keep")"
