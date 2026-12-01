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
