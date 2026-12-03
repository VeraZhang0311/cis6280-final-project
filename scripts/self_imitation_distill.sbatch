#!/bin/bash
#SBATCH --job-name=6280-v3-distill-r
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
# One self-imitation distillation round: merge teacher full stacks with every listed round's successes,
# then finetune the round's actor on the merged cache.
#   sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 --open-mode=append \
#     --export=ALL,TASK_ROOT=<workspace>,ROUND=notes/v3/self-imitation/round-1.json scripts/self_imitation_distill.sbatch
# The round plan's "distill" block names the collections to merge, the merged-cache folder, the output
# run name and the recipe. The merge is skipped when its summary.json exists (requeue-safe).
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the v3 workspace}"
: "${ROUND:?Set ROUND to the round plan}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
DERIVED=/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/dataset/derived
ENCODER=/mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export WANDB_CONSOLE=off WANDB_DISABLE_CODE=true

get() { "$TASK_PYTHON" -c "import json, sys; v = json.load(open(sys.argv[1]))
for key in sys.argv[2].split('.'): v = v[key]
print('\n'.join(map(str, v)) if isinstance(v, list) else v)" "$1" "$2"; }
merged=$(get "$ROUND" distill.merged_cache)
label=$(get "$ROUND" distill.label)
run=$(get "$ROUND" distill.run_name)
mapfile -t collections < <(get "$ROUND" distill.collections)
printf 'SLURM_JOB_ID=%s NODE=%s RESTART_COUNT=%s\n' "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}" "${SLURM_RESTART_COUNT:-0}"
if [[ ! -f "$merged/summary.json" ]]; then
    rm -rf "$merged"
    "$TASK_PYTHON" -u -m assignment.training.data.self_cache --teacher-cache "$DERIVED/jepa-cache-4cube-20k" \
        --teacher-latents "$DERIVED/latents-smwm-c3" --collection "${collections[@]}" --label "$label" \
        --protected "$(get "$ROUND" pool)" --out "$merged"
fi
cat "$merged/summary.json"
resume_args=()
if [[ -f "checkpoints/$run/train-state.pt" ]]; then resume_args=(--resume); fi
nvidia-smi --query-gpu=name,memory.total --format=csv
exec "$TASK_PYTHON" -u -m assignment.training.training.train_distill_policy \
    --cache "$merged" --latents "$merged" --encoder "$ENCODER" --out "checkpoints/$run" \
    --init-policy "$(get "$ROUND" actor.path)" --expected-init-sha256 "$(get "$ROUND" actor.sha256)" \
    --steps "$(get "$ROUND" distill.steps)" --batch 1024 --microbatch 256 --lr "$(get "$ROUND" distill.lr)" \
    --warmup "$(get "$ROUND" distill.warmup)" --ema 0.999 --seed 0 --eval-every 2000 --save-every 5000 \
    --state-every 1000 --val-batch 1024 \
    --wandb-project 6280_actor --wandb-entity tianzizh-university-of-pennsylvania \
    --wandb-run-name "$run" --wandb-run-id "$run" "${resume_args[@]}"
