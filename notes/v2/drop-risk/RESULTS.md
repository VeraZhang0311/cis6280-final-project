# A4-32 + learned drop risk: closed-loop results

Source: `outputs/planning/v2/drop-risk` (120 scene/seed pairs per group, 20 development scenes, sample seeds [0, 2, 3, 4, 5, 6]). Probe sha256 `8a83935381633a9d...`. Development-scene evidence with three weights tried; see [plan.json](plan.json).

## Groups

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | Peak >= 1/2/3/4 | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A4-32 | 120 | 2.958 | 2.200 | 32/120 | 0.758 | 32/47 | 0.97 / 0.90 / 0.70 / 0.39 | 0.445 |
| A4-32-RISK1 | 120 | 3.033 | 2.383 | 37/120 | 0.650 | 37/49 | 0.97 / 0.91 / 0.75 / 0.41 | 0.471 |
| A4-32-RISK4 | 120 | 2.700 | 2.108 | 25/120 | 0.592 | 25/34 | 0.97 / 0.83 / 0.62 / 0.28 | 0.471 |
| A4-32-RISK16 | 120 | 2.742 | 2.183 | 27/120 | 0.558 | 27/33 | 0.97 / 0.88 / 0.62 / 0.28 | 0.476 |

## Paired differences, all seeds (scene bootstrap, 95% interval)

Primary: `A4-32-RISK4 - A4-32` in final boxes.

| Comparison | Peak | Final | Success (pp) | Final: better / tie / worse episodes |
| --- | ---: | ---: | ---: | ---: |
| A4-32-RISK1 - A4-32 | +0.075 [-0.075, +0.217] | +0.183 [-0.108, +0.467] | +4.2 [-6.7, +14.2] | 48 / 41 / 31 |
| A4-32-RISK4 - A4-32 | -0.258 [-0.483, -0.025] | -0.092 [-0.408, +0.225] | -5.8 [-18.3, +5.0] | 36 / 42 / 42 |
| A4-32-RISK16 - A4-32 | -0.217 [-0.425, -0.008] | -0.017 [-0.333, +0.283] | -4.2 [-15.8, +6.7] | 40 / 35 / 45 |
| A4-32-RISK4 - A4-32-RISK1 | -0.333 [-0.558, -0.083] | -0.275 [-0.583, +0.075] | -10.0 [-20.0, +0.0] | 30 / 39 / 51 |
| A4-32-RISK16 - A4-32-RISK4 | +0.042 [-0.133, +0.242] | +0.075 [-0.092, +0.259] | +1.7 [-3.3, +5.8] | 38 / 44 / 38 |

## Sample seeds 0/2/3 only (as in earlier development runs)

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | Peak >= 1/2/3/4 | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A4-32 | 60 | 2.867 | 2.133 | 14/60 | 0.733 | 14/20 | 0.97 / 0.88 / 0.68 / 0.33 | 0.458 |
| A4-32-RISK1 | 60 | 3.150 | 2.467 | 21/60 | 0.683 | 21/29 | 0.95 / 0.93 / 0.78 / 0.48 | 0.483 |
| A4-32-RISK4 | 60 | 2.683 | 2.167 | 12/60 | 0.517 | 12/18 | 0.97 / 0.82 / 0.60 / 0.30 | 0.483 |
| A4-32-RISK16 | 60 | 2.617 | 2.000 | 11/60 | 0.617 | 11/15 | 0.97 / 0.85 / 0.55 / 0.25 | 0.489 |

| Comparison | Peak | Final | Success (pp) |
| --- | ---: | ---: | ---: |
| A4-32-RISK1 - A4-32 | +0.283 [+0.033, +0.533] | +0.333 [-0.017, +0.683] | +11.7 [-1.7, +23.3] |
| A4-32-RISK4 - A4-32 | -0.183 [-0.500, +0.150] | +0.033 [-0.267, +0.350] | -3.3 [-16.7, +8.3] |
| A4-32-RISK16 - A4-32 | -0.250 [-0.567, +0.067] | -0.133 [-0.483, +0.250] | -5.0 [-16.7, +8.3] |
| A4-32-RISK4 - A4-32-RISK1 | -0.467 [-0.833, -0.050] | -0.300 [-0.683, +0.133] | -15.0 [-28.3, -1.7] |
| A4-32-RISK16 - A4-32-RISK4 | -0.067 [-0.483, +0.350] | -0.167 [-0.550, +0.233] | -1.7 [-11.7, +8.3] |

## Risk term in the loop (pooled over decisions)

Each risk-mode decision logs the candidate A4-32 would pick (`min_candidate`). Risk values are the probe's max drop probability over imagined blocks 4/8/12/16.

| Group | Decisions | Pick changed | Risk of min pick | Risk of chosen pick | Min pick risk > .5 | Any candidate risk > .5 | Pick changed per episode (min / max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A4-32-RISK1 | 40274 | 0.217 | 0.0806 | 0.0259 | 0.072 | 0.188 | 0.081 / 0.630 |
| A4-32-RISK4 | 41211 | 0.324 | 0.0967 | 0.0172 | 0.088 | 0.218 | 0.109 / 0.691 |
| A4-32-RISK16 | 40958 | 0.422 | 0.1035 | 0.0163 | 0.096 | 0.234 | 0.206 / 0.802 |

## Check: A4-32 reproduces the reference run

Reference: `/mnt/projects/ll/tianzizh/cis6280-v2-oracle-20261128-01/outputs/planning/v2/oracle-r3`. Seeds 0/2/3: 60 episodes, 0 missing in the reference, 60 with equal peak/final/success/steps/decisions, 60 with an identical sequence of selected candidates.

## Where the risk term acts

From [diagnose_counts.py](diagnose_counts.py) (output in [evidence/DIAGNOSE.txt](evidence/DIAGNOSE.txt)). The
box count at a decision is the simulator count when the decision is made; the planner does not see it.

| Boxes down | Share of decisions | Box lost within the decision, per 100 (A4-32 / R1 / R4 / R16) | Pick changed (R1 / R4 / R16) | Risk of min pick (R1 / R4 / R16) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.22 | 0.00 / 0.00 / 0.00 / 0.00 | 0.29 / 0.39 / 0.48 | 0.074 / 0.084 / 0.079 |
| 1 | 0.34 | 0.09 / 0.08 / 0.04 / 0.08 | 0.21 / 0.32 / 0.40 | 0.092 / 0.113 / 0.114 |
| 2 | 0.29 | 0.32 / 0.19 / 0.23 / 0.18 | 0.16 / 0.27 / 0.39 | 0.056 / 0.073 / 0.103 |
| 3 | 0.14 | 1.07 / 0.84 / 0.86 / 0.89 | 0.24 / 0.36 / 0.48 | 0.106 / 0.117 / 0.113 |
| 4 | < 0.005 | 20.3 / 13.8 / 16.1 / 6.0 | 0.68 / 0.71 / 0.78 | 0.521 / 0.552 / 0.506 |

| Group | Box-loss events per episode | Episodes reaching 3 / 4 boxes | 3->4 conversion | Median step of first 3 / first 4 |
| --- | ---: | ---: | ---: | ---: |
| A4-32 | 2.19 | 84 / 47 | 0.56 | 991 / 1400 |
| A4-32-RISK1 | 1.85 | 90 / 49 | 0.54 | 985 / 1380 |
| A4-32-RISK4 | 1.57 | 74 / 34 | 0.46 | 994 / 1406 |
| A4-32-RISK16 | 1.55 | 74 / 33 | 0.45 | 987 / 1386 |

## Reading

1. **The primary result is negative.** `A4-32-RISK4 - A4-32` in final boxes is -0.092 [-0.408, +0.225],
   and peak boxes fall by 0.258 [-0.483, -0.025]. The offline gain (WM regret -0.030 [-0.066, -0.004])
   did not carry over to closed loop. Under the plan this does not justify a reserved-scene run.
2. **The probe does reduce drops.** Box-loss events per episode fall from 2.19 to 1.85 / 1.57 / 1.55,
   peak-to-final loss from 0.758 to 0.650 / 0.592 / 0.558, and four-box retention rises from 32/47 to
   37/49, 25/34 and 27/33.
3. **It pays for that in progress, mostly where nothing can be lost.** With no box down (22% of
   decisions, no loss in any group) RISK4 overrides A4-32's pick 39% of the time and RISK16 48%. With
   one or two boxes down, losses are 0.04-0.32 per 100 decisions, yet overrides run 16-40%. The probe's
   risk for the min pick averages 0.06-0.11 at these counts, not zero, and at w >= 4 that is enough to
   move the pick. Fewer episodes reach three boxes (84 -> 74) and four boxes (47 -> 34 / 33). Episodes
   that reach them do so as fast as A4-32, so the cost is in reaching, not in speed. The offline screen
   could not see this. Its outcome only counted boxes at the end of a 16-block branch, which is the
   caveat noted in the [README](README.md).
4. **RISK1 is the only weight above A4-32, and the evidence for it is weak.** Final +0.183
   [-0.108, +0.467], success +4.2 pp [-6.7, +14.2], 48 / 41 / 31 episodes better / tied / worse. It
   overrides least (16-29%) and keeps progress (90 episodes reach three boxes). It was not the
   pre-registered weight, and its gain on seeds 0/2/3 (+0.333) is only +0.033 on seeds 4/5/6. The
   three weights were tried on the same scenes.
5. **Checks pass.** A4-32 on seeds 0/2/3 reproduces the oracle run's A4-32 in every episode, with
   identical pick sequences (60/60). Every risk-mode decision called the probe once. Mean decision time
   rises 6% (0.445 -> 0.471 s).

What this suggests (not tested): the risk term should act only when the tower can actually lose a box.
Gating it on the simulator's box count would use state the planner does not observe, so the gate needs
an observed signal, for example a head on the current latent that predicts the count. Any variant
chosen after these results is tuned on the development scenes and needs a fresh check.
