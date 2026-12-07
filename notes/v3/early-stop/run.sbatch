#!/bin/bash
#SBATCH --job-name=6280-early-stop
#SBATCH --mem=96G
#SBATCH --time=04:00:00
# Early-stop rule (notes/v3/early-stop): freeze the agent once the current frame looks worse to continue from.
#   sbatch --account=liu-account --partition=batch --qos=normal --gres=gpu:l40s:1 --cpus-per-task=20 --requeue \
#     -o logs/early-stop-%j.log --export=ALL,TASK_ROOT=<workspace>,PHASE=screen notes/v3/early-stop/run.sbatch
# PHASE=screen-smoke / screen: offline screen on the wm-collapse episodes (stop_screen.py).
# PHASE=x4-collect SPLIT=train|heldout SAMPLE=<seed>: D-32-X4 episodes for its own head (train: working-chunk-03..09,
#   heldout: working-chunk-00..02). PHASE=x4-screen: stop_screen.py on them.
# PHASE=count-smoke / count: count-dependent thresholds, count read from the frame (stop_screen_count.py).
# PHASE=check-smoke / check: loss curves, step budgets and calibration of the gain head (check_head.py).
# PHASE=loop-smoke: the stop agent on 4 scenes, horizon 300, tau forced low so that it stops.
# PHASE=loop-stop / loop-base: closed loop on working-chunk-00..02 (the held-out scenes), sample seeds 0 1 2,
#   control D1-RANDOM with and without the frozen stop rule. Then compare.py on the two runs.
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the workspace}"
PHASE=${PHASE:-screen}
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf 'SLURM_JOB_ID=%s NODE=%s RESTART_COUNT=%s PHASE=%s\n' "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}" \
    "${SLURM_RESTART_COUNT:-0}" "$PHASE"
nvidia-smi --query-gpu=name,memory.total --format=csv

D=/mnt/projects/ll/tianzizh/cis6280-v3-distill-20261201-01/checkpoints
ACTOR=$D/joint-intent0-s0/final/actor.pt
CONTROL=$D/joint-intent0-s0/final/wm.pt
POOL=notes/v3/self-imitation/pool
DATA=outputs/planning/v3/wm-collapse/control-d1-random
OUT=outputs/planning/v3/early-stop
sha256sum "$ACTOR" "$CONTROL"

if [[ "$PHASE" == screen-smoke || "$PHASE" == screen ]]; then
    EXTRA=(); DIR=$OUT/screen
    if [[ "$PHASE" == screen-smoke ]]; then EXTRA=(--limit 40 --steps 100); DIR=$OUT/screen-smoke; fi
    "$TASK_PYTHON" -u notes/v3/early-stop/stop_screen.py --encoder "$CONTROL" --train $DATA-train-s0 $DATA-train-s1 \
        --heldout $DATA --out "$DIR" "${EXTRA[@]}"
    exit 0
fi
X4=$OUT/x4
if [[ "$PHASE" == x4-collect ]]; then
    : "${SPLIT:?Set SPLIT to train or heldout}"; : "${SAMPLE:?Set SAMPLE to the sample seed}"
    if [[ "$SPLIT" == train ]]; then
        U=($(printf "$POOL/working-chunk-%02d.json " 3 4 5 6 7 8 9)); X=(--exclude-units $POOL/working-chunk-0{0,1,2}.json)
    else
        U=($POOL/working-chunk-0{0,1,2}.json); X=()
    fi
    "$TASK_PYTHON" -u notes/v3/wm-collapse/collect.py "$ACTOR" --world-model "$CONTROL" --kind D-32-X4         --units "${U[@]}" "${X[@]}" --sample-seeds "$SAMPLE" --workers 16 --out "$X4-$SPLIT-s$SAMPLE"
    exit 0
fi
if [[ "$PHASE" == x4-screen ]]; then
    "$TASK_PYTHON" -u notes/v3/early-stop/stop_screen.py --encoder "$CONTROL" --train $X4-train-s0 $X4-train-s1         --heldout $X4-heldout-s0 --out $X4-screen
    exit 0
fi
if [[ "$PHASE" == count-smoke || "$PHASE" == count ]]; then
    EXTRA=(); DIR=$OUT/screen-count
    if [[ "$PHASE" == count-smoke ]]; then EXTRA=(--limit 40 --steps 100); DIR=$OUT/screen-count-smoke; fi
    sha256sum $OUT/screen/scorer.pt
    "$TASK_PYTHON" -u notes/v3/early-stop/stop_screen_count.py --encoder "$CONTROL"         --train $DATA-train-s0 $DATA-train-s1 --heldout $DATA --scorer $OUT/screen/scorer.pt --out "$DIR" "${EXTRA[@]}"
    exit 0
fi
if [[ "$PHASE" == check-smoke || "$PHASE" == check ]]; then
    EXTRA=(); NAME=check
    if [[ "$PHASE" == check-smoke ]]; then EXTRA=(--limit 40); NAME=check-smoke; fi
    "$TASK_PYTHON" -u notes/v3/early-stop/check_head.py --encoder "$CONTROL" --train $DATA-train-s0 $DATA-train-s1         --heldout $DATA --scorer $OUT/screen/scorer.pt --out $OUT/$NAME.json "${EXTRA[@]}"
    exit 0
fi
UNITS=($POOL/working-chunk-00.json $POOL/working-chunk-01.json $POOL/working-chunk-02.json)
SCORER=$OUT/screen/scorer.pt
if [[ "$PHASE" == loop-smoke ]]; then
    SCORER=$OUT/screen-smoke/scorer.pt  # the code path only; tau is forced low
    sha256sum "$SCORER"
    "$TASK_PYTHON" -u notes/v3/early-stop/collect_stop.py --scorer "$SCORER" --tau -100 "$ACTOR"         --world-model "$CONTROL" --kind D1-RANDOM --units "${UNITS[@]}" --scenes 4 --horizon 300 --workers 4         --out $OUT/loop-smoke
    exit 0
fi
if [[ "$PHASE" == loop-stop ]]; then
    sha256sum "$SCORER"
    "$TASK_PYTHON" -u notes/v3/early-stop/collect_stop.py --scorer "$SCORER" "$ACTOR" --world-model "$CONTROL"         --kind D1-RANDOM --units "${UNITS[@]}" --sample-seeds 0 1 2 --workers 16 --out $OUT/loop-stop
    exit 0
fi
if [[ "$PHASE" == loop-base ]]; then
    "$TASK_PYTHON" -u notes/v3/wm-collapse/collect.py "$ACTOR" --world-model "$CONTROL" --kind D1-RANDOM         --units "${UNITS[@]}" --sample-seeds 0 1 2 --workers 16 --out $OUT/loop-base
    exit 0
fi
echo "unknown PHASE=$PHASE" >&2
exit 1
