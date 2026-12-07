#!/bin/bash
#SBATCH --job-name=6280-wm-collapse
#SBATCH --mem=96G
#SBATCH --time=04:00:00
# WM collapse diagnostic (notes/v3/wm-collapse): collect on-policy episodes, then evaluate three WMs on them.
#   sbatch --account=liu-account --partition=batch --qos=normal --gres=gpu:l40s:1 --cpus-per-task=20 \
#     -o logs/wm-collapse-%j.log --export=ALL,TASK_ROOT=<workspace>,PHASE=full notes/v3/wm-collapse/run.sbatch
# PHASE=smoke: 6 scenes (both splits), horizon 300, short probe training, into <out>-smoke.
# PHASE=train-collect SAMPLE=<seed>: finetuning episodes on working-chunk-03..09 into <out>-train-s<seed>.
# PHASE=ft-smoke: short finetune on the first collected episodes. PHASE=finetune WM_NAME=ref|control: finetune
#   that WM on both training sets. PHASE=ft-eval: rerun the diagnostic with the original and finetuned WMs.
# PHASE=branch-smoke / branch: branch ranking test (branch_rank.py, then rank_branches.py).
set -euo pipefail
: "${TASK_ROOT:?Set TASK_ROOT to the workspace}"
PHASE=${PHASE:-full}
TASK_PYTHON=${TASK_PYTHON:-/mnt/projects/ll/tianzizh/hoi_data_pipeline_runtime_20261029/bin/python}
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT:/mnt/projects/ll/tianzizh/cis6280-final-project/outputs/runtime-deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf 'SLURM_JOB_ID=%s NODE=%s RESTART_COUNT=%s PHASE=%s\n' "${SLURM_JOB_ID:-none}" "${SLURMD_NODENAME:-none}" \
    "${SLURM_RESTART_COUNT:-0}" "$PHASE"
nvidia-smi --query-gpu=name,memory.total --format=csv

D=/mnt/projects/ll/tianzizh/cis6280-v3-distill-20261201-01/checkpoints
ACTOR=$D/joint-intent0-s0/final/actor.pt
REF=/mnt/projects/ll/tianzizh/cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt
CONTROL=$D/joint-intent0-s0/final/wm.pt
INTENT=$D/joint-intent1-s0/final/wm.pt
POOL=notes/v3/self-imitation/pool
OUT=outputs/planning/v3/wm-collapse/control-d1-random
sha256sum "$ACTOR" "$REF" "$CONTROL" "$INTENT"

if [[ "$PHASE" == train-collect ]]; then
    # Finetuning data: the same agent on working-chunk-03..09 (the diagnostic scenes 00..02 stay held out).
    : "${SAMPLE:?Set SAMPLE to the sample seed}"
    "$TASK_PYTHON" -u notes/v3/wm-collapse/collect.py "$ACTOR" --world-model "$CONTROL" --kind D1-RANDOM \
        --units $(printf "$POOL/working-chunk-%02d.json " 3 4 5 6 7 8 9) \
        --exclude-units $POOL/working-chunk-00.json $POOL/working-chunk-01.json $POOL/working-chunk-02.json \
        --sample-seeds "$SAMPLE" --workers 16 --out "$OUT-train-s$SAMPLE"
    exit 0
fi
TRAIN_DATA="$OUT-train-s0 $OUT-train-s1"
if [[ "$PHASE" == ft-smoke ]]; then
    # Finetune smoke test on the first episodes collected so far; the checkpoint is thrown away.
    "$TASK_PYTHON" -u notes/v3/wm-collapse/finetune_wm.py --init "$REF" --actor "$ACTOR" --data $OUT-train-s0 \
        --max-episodes 80 --val-fraction .3 --val-anchors 2048 --steps 400 --warmup 50 --eval-every 200 \
        --out outputs/planning/v3/wm-collapse/finetune-smoke
    exit 0
fi
if [[ "$PHASE" == finetune ]]; then
    : "${WM_NAME:?Set WM_NAME to ref or control}"
    INIT=$REF; [[ "$WM_NAME" == control ]] && INIT=$CONTROL
    "$TASK_PYTHON" -u notes/v3/wm-collapse/finetune_wm.py --init "$INIT" --actor "$ACTOR" --data $TRAIN_DATA \
        --out checkpoints/wm-collapse/$WM_NAME-ft
    sha256sum checkpoints/wm-collapse/$WM_NAME-ft/model.pt
    exit 0
fi
if [[ "$PHASE" == ft-eval ]]; then
    # The same diagnostic on the held-out episodes (working-chunk-00..02), originals and finetuned WMs together.
    "$TASK_PYTHON" -u notes/v3/wm-collapse/evaluate_wm.py "$OUT" --actor "$ACTOR" \
        --wm ref="$REF" control="$CONTROL" ref-ft=checkpoints/wm-collapse/ref-ft/model.pt \
        control-ft=checkpoints/wm-collapse/control-ft/model.pt --out "$OUT/report-ft.json"
    exit 0
fi
BRANCH_OUT=outputs/planning/v3/wm-collapse/branch-rank
FAMILIES=(--family ref="$REF",ref-ft=checkpoints/wm-collapse/ref-ft/model.pt
          --family control="$CONTROL",control-ft=checkpoints/wm-collapse/control-ft/model.pt)
SCORE=(--probe-data "$OUT" --family ref="$REF" --family control="$CONTROL" --pairs ref:ref-ft control:control-ft)
if [[ "$PHASE" == branch-smoke || "$PHASE" == branch ]]; then
    # Branch ranking test: the benchmark planner (control final, D-32-XMIN) on the diagnostic's test scenes.
    EXTRA=(); DIR=$BRANCH_OUT; PROBE_STEPS=3000; SEEDS="0 1 2"
    if [[ "$PHASE" == branch-smoke ]]; then
        EXTRA=(--scenes 6 --max-branches 8); DIR=$BRANCH_OUT-smoke; PROBE_STEPS=50; SEEDS=0
    fi
    "$TASK_PYTHON" -u notes/v3/wm-collapse/branch_rank.py "$ACTOR" --world-model "$CONTROL" --kind D-32-XMIN \
        "${FAMILIES[@]}" --units $POOL/working-chunk-00.json $POOL/working-chunk-01.json $POOL/working-chunk-02.json \
        --split test --sample-seeds $SEEDS --workers 16 --out "$DIR" "${EXTRA[@]}"
    "$TASK_PYTHON" -u notes/v3/wm-collapse/rank_branches.py "$DIR" "${SCORE[@]}" --probe-steps $PROBE_STEPS \
        --out "$DIR/report.json"
    exit 0
fi
if [[ "$PHASE" == smoke ]]; then
    OUT=$OUT-smoke
    "$TASK_PYTHON" -u notes/v3/wm-collapse/collect.py "$ACTOR" --world-model "$CONTROL" --kind D1-RANDOM \
        --units $POOL/working-chunk-00.json --scenes 6 --horizon 300 --workers 6 --out "$OUT"
    "$TASK_PYTHON" -u notes/v3/wm-collapse/evaluate_wm.py "$OUT" --actor "$ACTOR" --probe-steps 50 \
        --test-fraction .5 --wm ref="$REF" control="$CONTROL" intent="$INTENT" --out "$OUT/report.json"
    exit 0
fi
"$TASK_PYTHON" -u notes/v3/wm-collapse/collect.py "$ACTOR" --world-model "$CONTROL" --kind D1-RANDOM \
    --units $POOL/working-chunk-00.json $POOL/working-chunk-01.json $POOL/working-chunk-02.json \
    --sample-seeds 0 --workers 16 --out "$OUT"
"$TASK_PYTHON" -u notes/v3/wm-collapse/evaluate_wm.py "$OUT" --actor "$ACTOR" \
    --wm ref="$REF" control="$CONTROL" intent="$INTENT" --out "$OUT/report.json"
