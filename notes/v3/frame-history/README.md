# v3-FH: the v3 actor with frame history

Status: **complete. No difference is significant on 20 scenes x 6 seeds.**

- **v3-FH alone vs v3 alone.** Final boxes are the same: 2.550 vs 2.525.
- **Ranking with v3-FH.** Neither WM ranking (the minimum or the final latent) changes the result: 2.575 and 2.542.
- **Runs.**
  - Training: Slurm `1587301`, best step 42,000.
  - v3 actor D-32-END: Slurm `1587309`.
  - v3-FH closed loop: Slurm `1587430`.

See [launch.json](launch.json) and [eval-plan.json](eval-plan.json).

## Actor

v3-FH keeps the v3 recipe and the single observation token. It widens what the actor sees of the past.

| Input | v3 (step 1) | v3-FH |
|---|---|---|
| Observation token | 1: `[z, g−z, z⊙(g−z)]` | same |
| Past frame tokens | none | 3: the normalized latents of frames t−3, t−2, t−1 |
| Past action tokens | 3: blocks executed after frames t−3..t−1 | 8: blocks executed after frames t−8..t−1 |
| Condition tokens | 4 | 12 (frames, then actions, then observation) |

- **Padding.** Frame slots and action slots before the episode start use two separate learned padding tokens.
- **Frame tokens.** Each past latent goes through its own MLP, 192 → 512 → 512, normalized like `z`.
- **Deployment.** The agent keeps the observed latents of its last three decisions and its last eight executed
  blocks.
- **Code.** `FrameHistoryGoalPolicy` in
  [distill_policy.py](../../../assignment/training/training/distill_policy.py). The v3 class and its checkpoints are
  unchanged.

## Training

Same data and recipe as step 1 ([notes](../distill/README.md)):

- **Data.** Low-noise teacher episodes that placed all four boxes: 3,652 train and 484 val episodes, 1,089,606
  train anchors.
- **Optimization.**
  - 60,000 steps at batch 1,024;
  - AdamW, LR 3e-4, 2,000 warmup steps, cosine schedule;
  - EMA 0.999, seed 0.
- **Evaluation.** Every 2,000 steps on 1,024 fixed val anchors.
- **Checkpoint (new).** `best.pt` is the EMA with the lowest validation flow-matching loss over the 30 evaluations,
  earliest on ties. `policy.pt` is still the final-step EMA.

Run with [scripts/train_distill_actor.sbatch](../../../scripts/train_distill_actor.sbatch), `ACTOR=v3fh SELECT=val_loss`.

### Result: training (Slurm `1587301`)

- **Run.** Completed in 2 h 13 min on one L40 (7.9 steps/s), with no restart.
- **Size.** 40,120,957 parameters (v3: 39,754,877).
- **Selection.** The lowest validation loss was at step 42,000, so `best.pt` is that EMA (sha256 `7f579662...`).
  The validation loss is flat from 38,000 to 60,000 (0.1746 to 0.1755).

| Validation, 1,024 fixed anchors | v3-FH best (42k) | v3-FH final (60k) | v3 final (60k, the deployed v3) | v3 best (50k) |
|---|---|---|---|---|
| FM loss | 0.1746 | 0.1755 | 0.1749 | 0.1748 |
| Sampled MSE, first block, random init | 0.059 | 0.059 | 0.052 | 0.052 |
| Sampled MSE, all blocks, random init | 0.108 | 0.110 | 0.112 | 0.113 |
| Sampled MSE, all blocks, zero init | 0.094 | 0.101 | 0.111 | 0.109 |

The flow loss is the same as v3's. The longer history helps the later blocks a little and the first block not
at all.

## Closed loop

Same 20 development scenes x sample seeds 0/2/3/4/5/6 as the v3 D1 and D-32 runs (120 episodes per group).

| Group | Candidates | Selection |
|---|---|---|
| D1-RANDOM | 1 | the actor alone, no WM |
| D-32 | 32 | WM minimum distance to the active goal over blocks 1..16 (the A4-32 rule) |
| D-32-END | 32 | WM distance to the active goal at the last block (16), like the course baseline planner |

The v3 actor also runs D-32-END on the same scenes and seeds ([eval-plan-v3-end.json](eval-plan-v3-end.json),
Slurm `1587309`). With it, the actor's effect and the score's effect can be read separately.

Comparisons: [compare.py](compare.py) pairs episodes by scene and seed, with a scene bootstrap.

- **Actor effect.** v3-FH vs v3 for each of D1-RANDOM, D-32 and D-32-END. The v3 D1-RANDOM and D-32 numbers are
  Slurm `1584836` (its D1-RANDOM equals `1583333`).
- **Score effect.** D-32-END − D-32 and D-32 − D1-RANDOM, for each actor.

### Result: v3 actor with D-32-END (Slurm `1587309`)

- **Run.** Completed in 22 min.
- **Pairing.** 120 episodes, paired with D1-RANDOM and D-32 of Slurm `1584836`.

| v3 actor | D1-RANDOM | D-32 | D-32-END |
|---|---|---|---|
| Final boxes | 2.525 | 2.358 | 2.583 |
| Peak boxes | 2.900 | 2.950 | 2.983 |
| Success | 41/120 | 32/120 | 47/120 |
| Peak-to-final loss | 0.375 | 0.592 | 0.400 |
| Reached 3 / kept 3 | 84 / 58 | 91 / 48 | 85 / 56 |
| Reached 4 / kept 4 | 46 / 41 | 38 / 32 | 52 / 47 |
| Decision time | 0.17 s | 0.44 s | 0.45 s |

| Paired difference [95% scene bootstrap] | Final boxes | Success | Peak-to-final loss |
|---|---|---|---|
| D-32-END − D-32 | +0.225 [−0.009, +0.483] | +12.5 pp [+4.2, +21.7] | −0.192 [−0.375, +0.000] |
| D-32-END − D1-RANDOM | +0.058 [−0.217, +0.317] | +5.0 pp [−5.0, +14.2] | +0.025 [−0.125, +0.192] |

- **The final-latent score is better than the minimum score.** It succeeds more often and loses fewer boxes from the
  peak. This fits the branch-log reading ([d32 notes](../d32/README.md)) that the minimum over 16 blocks rewards
  passing near the goal rather than staying there.
- **It is not clearly better than the actor alone.**

### Result: v3-FH closed loop (Slurm `1587430`)

- **Run.** Completed in 56 min, 360/360 episodes, no traceback.
- **Comparison.** Same scenes and seeds as the v3 runs. Produced by [compare.py](compare.py); the output is
  `outputs/planning/v3/fh-comparison.json` in the cluster workspace.

| Final boxes (success) | D1-RANDOM | D-32 | D-32-END |
|---|---|---|---|
| v3 (step 1) | 2.525 (41/120) | 2.358 (32/120) | 2.583 (47/120) |
| v3-FH | 2.550 (48/120) | 2.575 (45/120) | 2.542 (42/120) |

| v3-FH details | D1-RANDOM | D-32 | D-32-END |
|---|---|---|---|
| Peak boxes | 3.025 | 3.108 | 3.033 |
| Peak-to-final loss | 0.475 | 0.533 | 0.492 |
| Reached 3 / kept 3 | 87 / 60 | 92 / 56 | 87 / 60 |
| Reached 4 / kept 4 | 55 / 48 | 53 / 45 | 52 / 42 |
| Decision time | 0.17 s | 0.47 s | 0.47 s |

**Actor effect: v3-FH − v3, same selection** [95% scene bootstrap]

| Selection | Final boxes | Peak boxes | Success |
|---|---|---|---|
| D1-RANDOM | +0.025 [−0.308, +0.333] | +0.125 [−0.092, +0.325] | +5.8 pp [−6.7, +18.3] |
| D-32 | +0.217 [−0.167, +0.584] | +0.158 [−0.008, +0.325] | +10.8 pp [−3.3, +25.8] |
| D-32-END | −0.042 [−0.250, +0.150] | +0.050 [−0.133, +0.233] | −4.2 pp [−13.3, +4.2] |

**Score effect: within each actor**

| Difference | v3 | v3-FH |
|---|---|---|
| D-32 − D1-RANDOM | −0.167 [−0.458, +0.133] | +0.025 [−0.325, +0.392] |
| D-32-END − D1-RANDOM | +0.058 [−0.217, +0.317] | −0.008 [−0.308, +0.292] |
| D-32-END − D-32 | +0.225 [−0.009, +0.483] | −0.033 [−0.317, +0.250] |

**Reading:**
- **No interval excludes zero for final boxes.** At this size (20 scenes x 6 seeds), the intervals are about
  ±0.3 boxes.
- **v3-FH alone performs like v3 alone.** It reaches higher peaks: four boxes in 55 episodes vs 46, and a peak of
  +0.13. It also loses more from the peak: 0.475 vs 0.375.
- **The minimum score stops hurting with v3-FH.** For v3, D-32 was −0.17 below D1-RANDOM; for v3-FH it is +0.03.
  This interaction is not significant.
- **The final-latent score does not help v3-FH.** With v3 it was the best selection: +0.23 over D-32, and +12.5 pp
  success. With v3-FH it is −0.03 vs D-32. So the v3 D-32-END advantage may be partly noise.
- **Nothing here beats the actor alone significantly.** WM ranking costs 2.8x the decision time.
