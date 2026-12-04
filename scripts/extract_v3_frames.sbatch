#!/bin/bash
#SBATCH --job-name=6280-v3-frames
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
# Rebuild the pixels of the v3 actor episodes (4,136 eligible episodes, frames 0..n) from the raw HF shards.
# CPU only: submit with -p batch --qos=normal. Restartable: finished shards leave a marker in $OUT/done.
set -euo pipefail

TASK_ROOT=${TASK_ROOT:?set TASK_ROOT to the v3 workspace}
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
DERIVED=/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/dataset/derived
OUT=${OUT:-dataset/v3-frames}
TMP=${TMP_SHARDS:-dataset/raw-shards}
WORKERS=${WORKERS:-4}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-v2-actor-20261104/runtime-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
# Keep the Hugging Face caches inside the workspace and do not keep a chunk cache of 187 GB of shards.
export HF_HOME="$TASK_ROOT/dataset/hf-home"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export HF_HUB_DISABLE_PROGRESS_BARS=1
printf 'SLURM_JOB_ID=%s NODE=%s\n' "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}"
mkdir -p "$TMP"
# shellcheck disable=SC2086
exec "$TASK_PYTHON" -u -m assignment.training.data.extract_frames \
    --cache "$DERIVED/jepa-cache-4cube-20k" --out "$OUT" --tmp "$TMP" --workers "$WORKERS" ${EXTRA:-}
