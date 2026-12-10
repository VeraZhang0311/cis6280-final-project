# Evidence behind the report

Each rubric section, what the report shows, and where each number comes from. Benchmark numbers (300 val scenes ×
sample seeds 0, 2, 3) come from [results/tables.md](results/tables.md), which
[make_tables.py](make_tables.py) builds from the `evaluate.py` JSON files in [results/val300/](results/val300/); the
run list is [runs.json](runs.json). Other numbers come from the experiment notes linked below, on the scenes stated
there.

**Metric.** Mean boxes is the official metric: the mean over episodes of `max_placed`, the peak stack in the goal
zone. We also report final boxes (`final_count`, the stack at the end) and official success. Intervals are 95% scene
bootstrap intervals (2,000 draws, a scene's seeds kept together).

## Official results

Runs `main`, `baseline-planner`, `baseline-policy` (job `official`): the submitted config and both course baselines
in one Slurm job, on one GPU, so their `agent_s` are comparable.

- Mean boxes next to the course's 1.27 and 1.41, with our own rerun of both baselines.
- Config: [runs.json](runs.json) → `main`; the command in the [README](../README.md#submitted-configuration).
- Compute ratio: mean `agent_s` per episode of `main` / of `baseline-planner` (limit 3).

## Experiment A (training track): with and without WM ranking

The final actor and WM, four planners, all on the 300 scenes:

| | 1 block per sample | 4 blocks per sample |
|---|---|---|
| no WM ranking (one sample) | `joint-d1` (D1-RANDOM) | `joint-d1-x4` (D1-RANDOM-X4) |
| WM ranks 32 samples | `joint-d32` (D-32) | `main` (D-32-X4) |

Supplementary, 100 scenes × seeds 0, 2, 3: the same two families at 1, 2, 4, 8, 16 blocks and XMIN, with planning
compute per episode ([notes/v3/chunk](../notes/v3/chunk/README.md#results-control-final-pair-2026-12-04)). Without the
WM, executing more than 2 blocks loses boxes (−0.54 final at 16); with WM ranking it does not.

## Experiment B (training track): one stage at a time

Actor alone (one sample per block, no WM ranking), 300 scenes:

| Run | Actor | Encoder/WM | Stage it adds |
|---|---|---|---|
| `baseline-policy` | course policy, no goal | smwm-c3 | course reference |
| `v2-d1` | v2: course policy + goal adapter, all low-noise episodes | smwm-c3 | goal conditioning |
| `v3-d1` | v3: from scratch, complete-success episodes, 3 past actions | smwm-c3 | success-only data, history, from scratch |
| `v3fh-d1` | v3-FH: + 3 past frames, 8 past actions | smwm-c3 | frame history |
| `joint-d1` | v3-FH after the joint finetune | finetuned | joint finetune |

With the submitted planner: `v3fh-x4` (before the joint finetune) vs `main` (after).

Offline evidence for the joint finetune ([notes/v3/joint](../notes/v3/joint/README.md#training-results-validation-ema-every-1000-steps)):
16-block WM rollout error 0.0209 → 0.0049 of the latent variance; latent variance and effective rank kept (0.131,
42.1); actor validation loss back to its start (0.1718 vs 0.1716).

## Analysis: what didn't work (selected)

1. **Goal-intent loss in the joint finetune.** Same recipe plus a β-NLL intent loss that shapes the encoder.
   100 val scenes × seeds 0, 2, 3, 300 episodes per group. Intent − control, Mean boxes (peak): −0.443
   (D1-RANDOM), −0.473 (D-32), −0.493 (D-32-END), all intervals below 0; final boxes −0.39 to −0.55. The intent
   head learns its target (NLL −0.454 vs −0.215) but the latent variance rises 1.7× and the WM rollout error is
   twice the control's. [notes/v3/joint](../notes/v3/joint/README.md#closed-loop-results-final-2026-12-04)
2. **Self-imitation.** Collect the actor's own successes (1,217 of 3,944 episodes on 986 working scenes), add them
   to the teacher data and finetune. The round-1 actor is worse on the same 986 scenes with new seeds: success
   −4.0 points [−5.7, −2.3], final −0.11 [−0.16, −0.07], peak −0.07 [−0.11, −0.03]. Stopped after round 2's
   collection. [notes/v3/self-imitation](../notes/v3/self-imitation/README.md)
3. **Planner scores meant to keep the tower** (v2 actor, 20 development scenes × seeds 0, 2, 3; the team's
   variants evaluated together):
   - Ruiming's trajectory score, Emoo's T1/L4/H8/H12 end-state terms, Shafaa's 2/4/8 s endpoint scores: none
     above A4-32 (Mean boxes 2.867); they range from 1.317 to 2.800
     ([notes/v2/integration](../notes/v2/integration/RESULTS.md)).
   - Emoo's HOLD and LOCAL-HOLD, in a separate batch with its own A4-32 (2.817): HOLD +0.000 [−0.050, +0.050],
     LOCAL-HOLD +0.033 [+0.000, +0.083] Mean boxes, final boxes not different from 0
     ([HOLD batch](../notes/v2/a4-32-hold/grasp-20261120/RESULTS.md)).
   - A learned drop-risk term added to the score: fewer boxes lost after the peak but fewer towers built; Mean
     boxes −0.258 [−0.483, −0.025] at the pre-registered weight; a final-goal gate and a recalibrated probe brought
     it back to ±0.01 without a gain ([round 1](../notes/v2/drop-risk/RESULTS.md),
     [round 2](../notes/v2/drop-risk2/RESULTS.md)).
   - Why: the current frame alone predicts a drop in the next 16 decisions (AUC 0.87–0.97), but from one state the
     WM cannot tell which of the 32 candidates will drop a box: within-decision AUC 0.64–0.65 after finetuning on
     collapses, against 0.91 for the real branches. Most dropping candidates (3,584 of 5,337) sit in the 112
     decisions where all 32 drop, so no ranking can avoid them
     ([notes/v3/wm-collapse](../notes/v3/wm-collapse/README.md)).
4. **Early stop.** Freeze the arm once a head on the current frame predicts that continuing will lose boxes. On the
   300 scenes with the final pair and D1-RANDOM it raises final boxes by +0.052 [+0.023, +0.084] but lowers Mean
   boxes by −0.036 [−0.051, −0.022], the official metric; for D-32-X4 the rule fails its held-out check (−0.015).
   Not used. [notes/v3/early-stop](../notes/v3/early-stop/README.md)

Not selected, but documented: on-policy WM finetuning (v2 A5: lower MSE, no ranking gain,
[notes/v2/a5](../notes/v2/a5/RESULTS.md)); the oracle decomposition of A4-32
([notes/v2/oracle](../notes/v2/oracle/README.md)); the final-block score D-32-END
([notes/v3/frame-history](../notes/v3/frame-history/README.md)).

## Analysis: failure cases

- Final boxes trail Mean boxes (peak) by about 0.5–0.6 for every agent: see `main` in
  [results/tables.md](results/tables.md).
- Replays of 11 such episodes ([notes/v3/official](../notes/v3/official/README.md#why-final-boxes-fall-short-of-peak-boxes-d-32-xmin-replays-2026-12-05),
  script [replay_drops.py](../notes/v3/official/replay_drops.py)): in 6 of 9 the tower stands while the hand holds
  the top box and falls 1–10 control steps after release; the agent never restacks in the ~330 steps left. Other
  cases: a box half on the table, and a hand-touch scoring artifact.

## Writing

- Commands: [README](../README.md) (training and evaluation), [run_benchmark.py](run_benchmark.py) (every
  benchmark run; `commands.jsonl` in each run folder holds the exact command, commit, node and GPU).
- AI-use statement: to be written by the team for the PDF.
