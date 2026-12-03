# v3 distillation, step 1: results

Training: Slurm `1583322`, 60,000 steps in 1:35:27. Final-step EMA `checkpoints/v3-distill-s0/policy.pt`,
sha256 `81f8818deca5f0debfaf1a29ce79605547a8749f5a457318b3d44bb6f976f234`. W&B `6280_actor/v3-distill-s0`.

Closed loop: Slurm `1583333`, 240 episodes in 0:20:09 on one L40 with 16 workers. The 20 development
scenes x sample seeds 0/2/3/4/5/6 are those of [eval-plan.json](eval-plan.json).

Tables below "Training" were generated on GRASP by [report_distill.py](report_distill.py)
([evidence/REPORT.md](evidence/REPORT.md)).

**Answer.**

- **The new actor alone is clearly better than the old actor alone.** Final boxes +0.63 to +0.67
  over the 100k v2 actor's A1, with intervals above zero.
- **It is at least as good as the A4-32 planner.** Final boxes +0.31 (random) and +0.43 (zero) over
  A4-32, with intervals that touch zero, at about 38% of A4-32's decision time.
- **The gain is in keeping the tower:** peak-to-final loss is 0.38-0.40 boxes, against 0.74 for A4-32.
- **Zero vs random start: no reliable difference.** D1-ZERO - D1-RANDOM is +0.125
  [-0.317, +0.558] final boxes.
- **D1-ZERO is fully deterministic.** All six seeds of a scene give the same outcome, so it has 20
  distinct episodes, not 120.

All comparisons with other actors are cross-run on the same scenes and seeds, on development scenes
used before. No model choice in v3 looked at these scenes: the recipe and the final-EMA rule were fixed
before training.

## Training

| Step | Train FM loss | Val FM loss | Val MSE, random start (first / all blocks) | Val MSE, zero start (first / all) |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 0.224 | 0.207 | 0.134 / 0.183 | 0.118 / 0.167 |
| 10,000 | 0.195 | 0.180 | 0.075 / 0.139 | 0.054 / 0.111 |
| 20,000 | 0.188 | 0.177 | 0.069 / 0.127 | 0.054 / 0.100 |
| 30,000 | 0.186 | 0.176 | 0.059 / 0.117 | 0.043 / 0.100 |
| 40,000 | 0.184 | 0.175 | 0.058 / 0.116 | 0.046 / 0.104 |
| 50,000 | 0.182 | 0.175 | 0.052 / 0.113 | 0.039 / 0.109 |
| 60,000 | 0.182 | 0.175 | 0.052 / 0.112 | 0.040 / 0.111 |

- **No overfitting.** Validation FM loss falls throughout and is flat over the last 10k steps.
- **Zero start has the lower first-block error** (0.040 vs 0.052), as expected for the
  "most typical" sample.
- **Over all 16 blocks the two starts end equal** (0.111 vs 0.112).

## Closed loop, all six sample seeds

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | Peak >= 1/2/3/4 | Decision ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1-RANDOM | 120 | 2.900 | 2.525 | 41/120 | 0.375 | 41/46 | 0.93 / 0.89 / 0.70 / 0.38 | 167 |
| D1-ZERO | 120 | 3.050 | 2.650 | 42/120 | 0.400 | 42/54 | 0.95 / 0.85 / 0.80 / 0.45 | 169 |
| A4-32 (drop-risk2 run, Slurm 1581987) | 120 | 2.958 | 2.217 | 33/120 | 0.742 | 33/47 | 0.97 / 0.90 / 0.70 / 0.39 | 443 |

## Sample seeds 0/2/3, with the old actor alone

The A1 reference is the 100k v2 actor (`d039fbba...`, the A4 parent) from `cis6280-v2-eval-r2-20261104`,
the only actor-only run on these scenes.

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | Peak >= 1/2/3/4 | Decision ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1-RANDOM | 60 | 3.017 | 2.617 | 19/60 | 0.400 | 19/23 | 0.93 / 0.93 / 0.77 / 0.38 | 172 |
| D1-ZERO | 60 | 3.050 | 2.650 | 21/60 | 0.400 | 21/27 | 0.95 / 0.85 / 0.80 / 0.45 | 173 |
| A4-32 (drop-risk2 run) | 60 | 2.867 | 2.133 | 14/60 | 0.733 | 14/20 | 0.97 / 0.88 / 0.68 / 0.33 | 456 |
| A1, 100k v2 actor | 60 | 2.483 | 1.983 | 12/60 | 0.500 | 12/16 | 0.95 / 0.85 / 0.42 / 0.27 | 95 |

## Paired differences (scene bootstrap, 95% interval, unadjusted)

| Comparison | Episodes | Peak | Final | Success (pp) | Final: better / tie / worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| D1-ZERO - D1-RANDOM (same run) | 120 | +0.150 [-0.200, +0.525] | +0.125 [-0.317, +0.558] | +0.8 [-16.7, +19.2] | 35 / 52 / 33 |
| D1-RANDOM - A4-32 (cross-run) | 120 | -0.058 [-0.333, +0.208] | +0.308 [-0.017, +0.658] | +6.7 [-6.7, +21.7] | 48 / 39 / 33 |
| D1-ZERO - A4-32 (cross-run) | 120 | +0.092 [-0.367, +0.517] | +0.433 [-0.109, +0.967] | +7.5 [-15.8, +30.8] | 53 / 37 / 30 |
| D1-RANDOM - A1 100k (cross-run, seeds 0/2/3) | 60 | +0.533 [+0.183, +0.850] | +0.633 [+0.217, +1.050] | +11.7 [-5.0, +28.3] | 32 / 16 / 12 |
| D1-ZERO - A1 100k (cross-run, seeds 0/2/3) | 60 | +0.567 [+0.033, +1.067] | +0.667 [+0.050, +1.250] | +15.0 [-5.0, +35.0] | 30 / 16 / 14 |
| A4-32 - A1 100k (cross-run, seeds 0/2/3, for scale) | 60 | +0.383 [+0.133, +0.650] | +0.150 [-0.150, +0.433] | +3.3 [-8.3, +15.0] | 26 / 14 / 20 |

## D1-ZERO is deterministic

Every sample seed of a scene starts from the same official init state, and D1-ZERO draws no random
numbers. In all 20 scenes the six seeds give the same peak, final box count and episode length. Only
one scene (100169) shows any observation difference, from decision 130, from execution or rendering
nondeterminism, and its outcome is still identical. See
[evidence/REPORT.md](evidence/REPORT.md) for the per-scene table.

What this means:

- **D1-ZERO's numbers are 20 rollouts, each counted six times.** The scene bootstrap is still valid,
  because the scene is the resampling unit, but the six seeds add nothing for D1-ZERO.
- **D1-ZERO's per-scene final boxes** are 0 (1 scene), 1 (3), 2 (5), 3 (4) and 4 (7).
- **For the planned self-imitation loop, the zero start cannot explore.** It produces exactly one
  trajectory per scene, so new successes can only come from new scenes. The random start produces a
  different trajectory per seed: 41 of its 120 episodes succeeded, against 42 for D1-ZERO, which come
  from only 7 distinct scenes.

## Reading

1. **A better actor helps more than any planner change tried in v2.**
   - **Final boxes.** Seeds 0/2/3, against the old actor alone:
     - v3 random start: +0.63 [+0.22, +1.05];
     - v3 zero start: +0.67 [+0.05, +1.25];
     - A4-32's WM planner: +0.15 [-0.15, +0.43].
   - **Peak boxes.** The v3 actor alone matches or exceeds A4-32's peak.
   - **Decision time.** 167-169 ms, against 443 ms for A4-32.
2. **The gain is retention.** Compared with A4-32:
   - peak-to-final loss halves (0.38-0.40 vs 0.74);
   - D1-RANDOM keeps four boxes in 41/46 episodes (89%), against 33/47 (70%).
   - Training only on episodes that ended with four boxes stacked may teach the actor to leave a
     finished tower alone. Copying the last actions would show up as stuck episodes or no progress;
     this did not happen: peak >= 1 is 0.93-0.95.
3. **Zero vs random is not settled by this run.**
   - Zero is ahead on the point estimates (+0.15 peak, +0.13 final), with intervals that include zero.
   - Because zero is deterministic, more seeds will not narrow its interval. More scenes would.
4. **Scope.** These are development scenes reused across many earlier runs, and the comparisons with
   other actors cross runs. A reserved-scene check would make this a claim.

## Evidence

- [evidence/REPORT.md](evidence/REPORT.md), [evidence/summary.json](evidence/summary.json),
  [evidence/run.json](evidence/run.json), [evidence/attempts.jsonl](evidence/attempts.jsonl),
  [evidence/train-log.jsonl](evidence/train-log.jsonl).
- [evidence/v3-distill-evidence.tar.gz](evidence/v3-distill-evidence.tar.gz), sha256 `f5d07936...`,
  250 members:
  - the evaluation's run, summary and report files;
  - both groups' `summary.json` and 240 `episode.json`;
  - the training `run.json` and log;
  - both job logs.
- Steps, counts and videos stay on GRASP under `outputs/planning/v3/distill` (38 MB).
