#!/bin/bash
#SBATCH --job-name=6280-val300
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
# Official Stage 5 benchmark of one agent: planning/evaluate.py on the 300 val scenes, sample seeds 0 2 3 (target
# count 4, horizon 1795), one report per seed into OUT. A 100-step one-scene smoke runs first. Seeds whose report
# exists are skipped, so a requeue resumes. Every command is appended to OUT/commands.jsonl.
#   sbatch ... --export=ALL,TASK_ROOT=$PWD,POLICY=<policy.pt>,KIND=G-32,OUT=outputs/val300/g32 scripts/evaluate_val300.sbatch
# Optional: WM (default smwm-c3), CONFIGS (JSON, default {}).
set -euo pipefail

TASK_ROOT=${TASK_ROOT:?set TASK_ROOT}
POLICY=${POLICY:?set POLICY}
KIND=${KIND:?set KIND}
OUT=${OUT:?set OUT}
WM=${WM:-/mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt}
CONFIGS=${CONFIGS:-'{}'}
GOALS=/mnt/projects/ll/tianzizh/cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
COMMIT=$(git rev-parse HEAD)
printf 'SLURM_JOB_ID=%s PARTITION=%s NODE=%s RESTART_COUNT=%s KIND=%s COMMIT=%s\n' "${SLURM_JOB_ID:-none}" \
    "${SLURM_JOB_PARTITION:-none}" "${SLURMD_NODENAME:-none}" "${SLURM_RESTART_COUNT:-0}" "$KIND" "$COMMIT"
nvidia-smi --query-gpu=name,memory.total --format=csv
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
mkdir -p "$OUT"
echo "policy $(sha256sum "$POLICY")"
echo "wm $(sha256sum "$WM")"

evaluate() {  # evaluate <out> <scenes> <horizon> <seed> <workers>
    local args=("$POLICY" --world-model "$WM" --kind "$KIND" --goals "$GOALS" --configs "$CONFIGS"
                --scenes "$2" --target-count 4 --horizon "$3" --sample-seeds "$4" --gpus 0 --workers "$5" --out-dir "$1")
    echo "\$ python -m assignment.training.planning.evaluate ${args[*]}"
    printf '{"argv": "%s", "job": "%s", "node": "%s", "gpu": "%s", "commit": "%s"}\n' "${args[*]//\"/\\\"}" \
        "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}" "$GPU" "$COMMIT" >> "$1/commands.jsonl"
    "$TASK_PYTHON" -u -m assignment.training.planning.evaluate "${args[@]}"
}

done_seed() {  # done_seed <seed>: a report for this seed exists
    local suffix="-n300-h1795"
    [[ $1 != 0 ]] && suffix+=".sample$1"
    compgen -G "$OUT/*${suffix}.json" > /dev/null
}

if ! { done_seed 0 && done_seed 2 && done_seed 3; }; then
    mkdir -p "$OUT-smoke"
    evaluate "$OUT-smoke" 1 100 0 1
fi
for seed in 0 2 3; do
    if done_seed "$seed"; then echo "seed $seed done"; continue; fi
    evaluate "$OUT" 300 1795 "$seed" 16
done
