# A4-32 drop risk, second round: final-goal gate and probe v2

Source: `outputs/planning/v2/drop-risk2` on GRASP, Slurm `1581987` (600 episodes: 5 groups x 20
development scenes x sample seeds 0/2/3/4/5/6). Probes (sha256 prefix): v1 `8a83935381633a9d`,
v2 `e60f23bb2a895d5c`. Cross-run rows use the [first run](../drop-risk/RESULTS.md) (`1581570`, same
scenes and seeds). These are development-scene results for fixes designed after seeing the same
scenes; see [plan.json](plan.json).

**Answer: neither fix improves A4-32.** All three pre-registered primaries are null, with the point
estimates at or near zero. The gate removes round one's progress cost, but the risk term then changes
picks under the final goal without changing how many boxes are lost. Probe v2 removes most false
alarms but keeps round one's trade: fewer boxes lost, fewer episodes reaching four.

| Primary (final boxes vs A4-32) | Difference [95%] | Better / tie / worse |
| --- | ---: | ---: |
| gate: `A4-32-FRISK4` | +0.058 [-0.067, +0.192] | 15 / 96 / 9 |
| probe v2: `A4-32-RISK16-V2` | +0.033 [-0.192, +0.250] | 37 / 47 / 36 |
| both: `A4-32-FRISK4-V2` | -0.000 [-0.100, +0.108] | 6 / 107 / 7 |

Tables down to "Checks" were generated on GRASP by [report_drop_risk2.py](report_drop_risk2.py)
([evidence/RESULTS.md](evidence/RESULTS.md)). The later sections come from
[diagnose_gate.py](diagnose_gate.py) ([evidence/DIAGNOSE.txt](evidence/DIAGNOSE.txt)) and
[reach_time.py](reach_time.py).

## Groups

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | Peak >= 1/2/3/4 | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A4-32 | 120 | 2.958 | 2.217 | 33/120 | 0.742 | 33/47 | 0.97 / 0.90 / 0.70 / 0.39 | 0.443 |
| A4-32-FRISK4 | 120 | 2.967 | 2.275 | 33/120 | 0.692 | 33/48 | 0.97 / 0.90 / 0.70 / 0.40 | 0.467 |
| A4-32-FRISK16 | 120 | 2.975 | 2.217 | 32/120 | 0.758 | 32/49 | 0.97 / 0.90 / 0.70 / 0.41 | 0.471 |
| A4-32-RISK16-V2 | 120 | 2.883 | 2.250 | 33/120 | 0.633 | 33/38 | 0.97 / 0.89 / 0.70 / 0.32 | 0.470 |
| A4-32-FRISK4-V2 | 120 | 2.967 | 2.217 | 32/120 | 0.750 | 32/48 | 0.97 / 0.90 / 0.70 / 0.40 | 0.470 |

Previous run, same scenes and seeds:

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | Peak >= 1/2/3/4 | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A4-32 (previous) | 120 | 2.958 | 2.200 | 32/120 | 0.758 | 32/47 | 0.97 / 0.90 / 0.70 / 0.39 | 0.445 |
| A4-32-RISK16 (previous) | 120 | 2.742 | 2.183 | 27/120 | 0.558 | 27/33 | 0.97 / 0.88 / 0.62 / 0.28 | 0.476 |
| A4-32-RISK4 (previous) | 120 | 2.700 | 2.108 | 25/120 | 0.592 | 25/34 | 0.97 / 0.83 / 0.62 / 0.28 | 0.471 |

## Paired differences, all seeds (scene bootstrap, 95% interval, unadjusted)

| Comparison | Peak | Final | Success (pp) | Final: better / tie / worse episodes |
| --- | ---: | ---: | ---: | ---: |
| A4-32-FRISK4 - A4-32 | +0.008 [+0.000, +0.025] | +0.058 [-0.067, +0.192] | +0.0 [-4.2, +5.0] | 15 / 96 / 9 |
| A4-32-FRISK16 - A4-32 | +0.017 [-0.017, +0.050] | +0.000 [-0.159, +0.158] | -0.8 [-5.0, +3.3] | 9 / 102 / 9 |
| A4-32-RISK16-V2 - A4-32 | -0.075 [-0.258, +0.100] | +0.033 [-0.192, +0.250] | -0.0 [-8.3, +6.7] | 37 / 47 / 36 |
| A4-32-FRISK4-V2 - A4-32 | +0.008 [-0.025, +0.050] | -0.000 [-0.100, +0.108] | -0.8 [-3.3, +1.7] | 6 / 107 / 7 |
| A4-32-FRISK16 - A4-32-FRISK4 | +0.008 [-0.017, +0.042] | -0.058 [-0.175, +0.075] | -0.8 [-4.2, +2.5] | 6 / 101 / 13 |
| A4-32-FRISK4-V2 - A4-32-FRISK4 | +0.000 [-0.033, +0.033] | -0.058 [-0.217, +0.092] | -0.8 [-5.8, +3.3] | 5 / 103 / 12 |
| A4-32-RISK16-V2 - A4-32-RISK16 (previous run) | +0.142 [-0.108, +0.367] | +0.067 [-0.167, +0.308] | +5.0 [-3.3, +13.3] | 44 / 37 / 39 |
| A4-32-FRISK4 - A4-32-RISK4 (previous run) | +0.267 [+0.033, +0.492] | +0.167 [-0.100, +0.434] | +6.7 [-2.5, +16.7] | 46 / 38 / 36 |
| A4-32-FRISK16 - A4-32-RISK16 (previous run) | +0.233 [+0.025, +0.442] | +0.033 [-0.208, +0.283] | +4.2 [-5.0, +14.2] | 44 / 39 / 37 |

## Sample seeds 0/2/3 only

| Comparison | Peak | Final | Success (pp) |
| --- | ---: | ---: | ---: |
| A4-32-FRISK4 - A4-32 | +0.000 [+0.000, +0.000] | +0.017 [-0.233, +0.300] | -1.7 [-10.0, +6.7] |
| A4-32-FRISK16 - A4-32 | +0.033 [+0.000, +0.083] | +0.033 [-0.233, +0.333] | +0.0 [-6.7, +6.7] |
| A4-32-RISK16-V2 - A4-32 | +0.050 [-0.217, +0.333] | +0.100 [-0.267, +0.483] | +3.3 [-10.0, +15.0] |
| A4-32-FRISK4-V2 - A4-32 | +0.033 [+0.000, +0.083] | +0.083 [-0.067, +0.267] | +0.0 [-5.0, +5.0] |
| A4-32-FRISK16 - A4-32-FRISK4 | +0.033 [+0.000, +0.083] | +0.017 [-0.183, +0.234] | +1.7 [-3.3, +6.7] |
| A4-32-FRISK4-V2 - A4-32-FRISK4 | +0.033 [+0.000, +0.083] | +0.067 [-0.250, +0.333] | +1.7 [-8.3, +10.0] |

## Risk term in the loop (pooled over decisions)

Gate open: share of decisions where the risk term counts (always 1 for ungated groups). Pick changed
compares with the candidate A4-32 would pick at the same state (`min_candidate`).

| Group | Decisions | Gate open | Pick changed while open | Pick changed, all decisions | Risk of min pick (open) | Risk of chosen pick (open) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A4-32-FRISK4 | 40598 | 0.126 | 0.383 | 0.048 | 0.1827 | 0.0606 |
| A4-32-FRISK16 | 40679 | 0.128 | 0.498 | 0.064 | 0.1800 | 0.0300 |
| A4-32-RISK16-V2 | 40758 | 1.000 | 0.144 | 0.144 | 0.0232 | 0.0016 |
| A4-32-FRISK4-V2 | 40657 | 0.127 | 0.155 | 0.020 | 0.0768 | 0.0247 |

## Checks

- **A4-32 against the previous run:** 119/120 episodes are identical (outcomes and selected
  candidates).
  - The exception is scene 100137 seed 5: final 4 boxes now, 2 before.
  - Up to decision 166, both runs have identical picks, observations and WM predictions.
  - At decision 167 the observation itself differs (goal distance 22.851 vs 22.865).
  - The source is execution or rendering nondeterminism on the GPU, not the planner.
  - The same episode is the only one where a gated group leaves A4-32's pick sequence before its gate
    opens. In all three gated groups, the observation differs first (decisions 142, 167 and 162), all
    before the gate opens (decisions 247-255).
  - This adds +0.017 to this run's A4-32 mean final. Within-run comparisons are unaffected;
    cross-run rows carry this noise.
- **A4-32-FRISK4:** 35493 gate-closed decisions, 0 picks differing from `min_candidate`. 119/120
  episodes equal A4-32 up to the first open-gate decision. 27 episodes never opened the gate.
- **A4-32-FRISK16:** 35485 gate-closed decisions, 0 picks differing from `min_candidate`. 119/120
  episodes equal A4-32 up to the first open-gate decision. 27 episodes never opened the gate.
- **A4-32-FRISK4-V2:** 35486 gate-closed decisions, 0 picks differing from `min_candidate`. 119/120
  episodes equal A4-32 up to the first open-gate decision. 27 episodes never opened the gate.
- **Run integrity:** `1581987` COMPLETED 0:0 in 01:52:51 with no restart and no traceback.
- **Decision time:** rises 5-6% (0.443 -> 0.467-0.471 s) for the probe call.

## Where the risk term acts

A decision loses a box when the simulator count after its block is below the count before it. The
planner does not see the count. "Final goal" means the goal used for selection is the episode's last;
that is when gated modes open. In A4-32, four boxes occur only under the final goal.

Box lost within the decision, per 100 decisions, at three and four boxes:

| Group | Final goal, 3 boxes | Final goal, 4 boxes | Pick changed (3 / 4) | P_drop of min pick -> chosen pick (4 boxes) |
| --- | ---: | ---: | ---: | ---: |
| A4-32 | 2.45 (1593) | 18.99 (79) | - | - |
| A4-32-FRISK4 | 2.25 (1731) | 20.25 (79) | 0.52 / 0.70 | 0.563 -> 0.228 |
| A4-32-FRISK16 | 3.61 (1580) | 18.31 (71) | 0.73 / 0.76 | 0.595 -> 0.177 |
| A4-32-FRISK4-V2 | 2.40 (1709) | 18.67 (75) | 0.28 / 0.52 | 0.449 -> 0.119 |
| A4-32-RISK16-V2 | 1.91 (836) | 12.16 (74) | 0.33 / 0.54 | 0.377 -> 0.099 |
| A4-32-RISK4 (previous) | 1.99 (1304) | 16.07 (56) | 0.53 / 0.71 | 0.552 -> 0.159 |
| A4-32-RISK16 (previous) | 1.18 (1358) | 6.12 (49) | 0.69 / 0.78 | 0.516 -> 0.141 |

Decisions in parentheses.

| Group | Box-loss decisions per episode, earlier goals / final goal | Episodes reaching the final goal | Final-goal losses vs A4-32: mean, episodes fewer / same / more |
| --- | ---: | ---: | ---: |
| A4-32 | 0.48 / 0.58 | 93 | - |
| A4-32-FRISK4 | 0.49 / 0.54 | 93 | -0.042, 17 / 88 / 15 |
| A4-32-FRISK16 | 0.48 / 0.66 | 93 | +0.075, 17 / 86 / 17 |
| A4-32-FRISK4-V2 | 0.48 / 0.50 | 93 | -0.083, 12 / 100 / 8 |
| A4-32-RISK16-V2 | 0.43 / 0.26 | 86 | -0.325, 27 / 77 / 16 |
| A4-32-RISK4 (previous) | 0.38 / 0.32 | 71 | |
| A4-32-RISK16 (previous) | 0.53 / 0.17 | 64 | |

Pick changes with no box down, before the final goal:

- RISK16-V2: 0.11.
- v1 at w = 4 (RISK4): 0.39.
- v1 at w = 16 (RISK16): 0.48.

Paired four-box retention against the A4-32 of the same run (same scene and seed):

| Group | Both reached four: A4-32 kept / group kept | Only A4-32 reached four (kept) | Only group reached four (kept) | Steps left after first reaching four (both reached): A4-32 / group |
| --- | ---: | ---: | ---: | ---: |
| A4-32-FRISK4 | 46: 32 / 32 | 1 (1) | 2 (1) | 389 / 391 |
| A4-32-FRISK16 | 46: 33 / 31 | 1 (0) | 3 (1) | 388 / 392 |
| A4-32-FRISK4-V2 | 45: 32 / 31 | 2 (1) | 3 (1) | 387 / 388 |
| A4-32-RISK16-V2 | 23: 17 / 21 | 24 (16) | 15 (12) | 403 / 386 |
| A4-32-RISK4 (previous) | 17: 10 / 14 | 30 (22) | 17 (11) | 380 / 379 |
| A4-32-RISK16 (previous) | 15: 12 / 15 | 32 (20) | 18 (12) | 384 / 399 |

## Reading

1. **No primary improves A4-32.** Gate +0.058 [-0.067, +0.192], probe v2 +0.033 [-0.192, +0.250],
   both -0.000 [-0.100, +0.108] in final boxes. Under the plan this does not justify a reserved-scene
   run.

2. **The gate removes round one's progress cost.**
   - FRISK4 - RISK4: peak +0.267 [+0.033, +0.492]. FRISK16 - RISK16: +0.233 [+0.025, +0.442]. Both are
     cross-run comparisons.
   - Gated groups match A4-32 in peak boxes (+0.008), reach the final goal in the same 93 episodes,
     and reach four boxes in 48-49 episodes (A4-32: 47).

3. **Under the final goal, the risk term changes picks without changing what happens.**
   - At four boxes, FRISK4 overrides 70% of A4-32's picks and cuts the executed candidate's predicted
     risk from 0.56 to 0.23. Boxes are still lost in 20.25 per 100 decisions (A4-32: 18.99).
   - In the 46 episodes where both reach four boxes, both keep them in 32.
   - FRISK16 overrides 76% (0.60 -> 0.18 predicted) and keeps 31 vs 33.
   - Final-goal losses per episode barely move (-0.042, +0.075, -0.083).
   - Reading: from one state, the probe's ranking of the candidates does not track which candidate
     actually drops a box. Its risk mostly reflects the state (a four-box tower is fragile whatever
     the arm does next), not the action.

4. **Probe v2 removes most false alarms but keeps the trade.**
   - Overrides with no box down fall from 0.48 (v1, same weight) to 0.11.
   - The peak cost shrinks: -0.075 [-0.258, +0.100] vs round one's RISK16 -0.217.
   - Final-goal box losses fall from 0.58 to 0.26 per episode (27 episodes fewer, 16 more). Four-box
     retention is 33/38 (A4-32: 33/47).
   - Fewer episodes reach the final goal (86 vs 93) and four boxes (38 vs 47), so final boxes net
     +0.033.
   - Combining v2 with the gate (FRISK4-V2) leaves A4-32 essentially unchanged: 107/120 ties.

5. **Retention improves only when the risk term acts from the start.**
   - In episodes where both A4-32 and an ungated mode reach four boxes, all three ungated modes keep
     them more often: RISK16-V2 21 vs 17 of 23, RISK4 14 vs 10 of 17, RISK16 15 vs 12 of 15.
   - Across these, 13 discordant episodes favor the risk mode and 2 favor A4-32.
   - Time left does not explain it: four boxes are first reached at the same step (about 1400 of
     1795) in both.
   - The gated modes show no such gain (32 vs 32, 31 vs 33, 31 vs 32).
   - A plausible mechanism: risk-aware picks while the tower is built leave a steadier four-box
     tower. The same picks slow progress, so fewer episodes reach four boxes at all.
   - Limits on this point:
     - the subsets are small;
     - they are conditioned on both runs reaching four, which happens after the treatment;
     - the two previous-run groups share one A4-32.

## What this rules out, and what is left

- **Ruled out:** gating the risk term on the final goal, with either probe. A risk term only helps
  retention if it shapes the episode from the start, and that is the version that costs progress.
- **Not settled:** whether a candidate-level signal exists at all. The branch logs already hold all
  32 candidates executed from the same state (see [score-screen](../score-screen/README.md)), so this
  is a CPU-only check: within each decision at three or more boxes, measure whether the probe ranks
  the candidates that really drop a box above those that do not (within-decision AUC, on WM latents).
  - If that AUC is near 0.5, finding 3 is confirmed offline, and a useful probe would need a
    within-decision training target (for example a ranking loss over the branch candidates) rather
    than per-block drop labels.
  - If it is well above 0.5, the loss is in the WM's imagination of the chosen block, and the WM is
    the place to work.
