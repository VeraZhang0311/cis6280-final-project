#!/bin/bash
#SBATCH --job-name=6280-v3-collect
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
# One self-imitation collection round: D1-RANDOM with trajectory records on the round plan's working units.
#   sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 --cpus-per-task=20 \
#     --open-mode=append --export=ALL,TASK_ROOT=<workspace>,ROUND=notes/v3/self-imitation/round-1.json \
#     scripts/self_imitation_collect.sbatch
# SHARD=k/N runs units k, k+N, ... of the plan (default 0/1, all units). SMOKE=1: first unit's first scene,
# sample seed of the plan's first seed, 100 control steps, one worker, output <out>-smoke.
# Each unit is its own evaluator run in OUT/<unit>; requeue resumes completed episodes.
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the v3 workspace}"
: "${ROUND:?Set ROUND to the round plan}"
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
SHARD=${SHARD:-0/1}
DEVICE=${DEVICE:-cuda}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

get() { "$TASK_PYTHON" -c "import json, sys; v = json.load(open(sys.argv[1]))
for key in sys.argv[2].split('.'): v = v[key]
print('\n'.join(map(str, v)) if isinstance(v, list) else v)" "$1" "$2"; }
actor=$(get "$ROUND" actor.path)
expected=$(get "$ROUND" actor.sha256)
actual=$(sha256sum "$actor" | cut -d' ' -f1)
if [[ "$actual" != "$expected" ]]; then echo "actor sha256 $actual != plan $expected" >&2; exit 1; fi
out=$(get "$ROUND" output)
units_dir=$(get "$ROUND" units_dir)
mapfile -t units < <(get "$ROUND" units)
mapfile -t seeds < <(get "$ROUND" sample_seeds)
common=(--policy "$actor" --world-model "$(get "$ROUND" world_model)" --groups D1-RANDOM --record-trajectories
        --device "$DEVICE" --gpus 0)
printf 'SLURM_JOB_ID=%s NODE=%s RESTART_COUNT=%s SHARD=%s\n' "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}" \
    "${SLURM_RESTART_COUNT:-0}" "$SHARD"
if [[ "$DEVICE" == cuda ]]; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
if [[ "${SMOKE:-0}" == 1 ]]; then
    unit="$units_dir/${units[0]}.json"
    scene=$(get "$unit" scene_seeds | head -1)
    exec "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor "${common[@]}" \
        --goals "$(get "$unit" goals)" --scenes "$scene" --sample-seeds "${seeds[0]}" \
        --horizon 100 --workers 1 --videos 1 --out "$out-smoke"
fi
k=${SHARD%/*}
n=${SHARD#*/}
for ((i = k; i < ${#units[@]}; i += n)); do
    name=${units[$i]}
    unit="$units_dir/$name.json"
    resume_args=()
    if [[ -f "$out/$name/run.json" ]]; then resume_args=(--resume); fi
    if [[ -f "$out/$name/summary.json" ]]; then echo "skip $name (done)"; continue; fi
    echo "unit $name"
    "$TASK_PYTHON" -u -m assignment.training.planning.evaluate_goal_actor "${common[@]}" \
        --goals "$(get "$unit" goals)" --scene-file "$unit" --sample-seeds "${seeds[@]}" \
        --horizon "$(get "$ROUND" horizon)" --workers "$(get "$ROUND" workers)" --videos "$(get "$ROUND" videos)" \
        --out "$out/$name" "${resume_args[@]}"
done
echo "collection shard $SHARD done"
