Source: `outputs/planning/v3/distill`; A4-32 context: `/mnt/projects/ll/tianzizh/cis6280-v2-drop-risk2-20261201-01/outputs/planning/v2/drop-risk2/A4-32`; A1 context: `/mnt/projects/ll/tianzizh/cis6280-v2-eval-r2-20261104/outputs/planning/v2/full/A1`.

## Groups, all six sample seeds

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | Peak >= 1/2/3/4 | Decision ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1-RANDOM | 120 | 2.900 | 2.525 | 41/120 | 0.375 | 41/46 | 0.93 / 0.89 / 0.70 / 0.38 | 167 |
| D1-ZERO | 120 | 3.050 | 2.650 | 42/120 | 0.400 | 42/54 | 0.95 / 0.85 / 0.80 / 0.45 | 169 |
| A4-32 (drop-risk2 run) | 120 | 2.958 | 2.217 | 33/120 | 0.742 | 33/47 | 0.97 / 0.90 / 0.70 / 0.39 | 443 |

## Groups, sample seeds 0/2/3 (where the A1 reference exists)

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention | Peak >= 1/2/3/4 | Decision ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1-RANDOM | 60 | 3.017 | 2.617 | 19/60 | 0.400 | 19/23 | 0.93 / 0.93 / 0.77 / 0.38 | 172 |
| D1-ZERO | 60 | 3.050 | 2.650 | 21/60 | 0.400 | 21/27 | 0.95 / 0.85 / 0.80 / 0.45 | 173 |
| A4-32 (drop-risk2 run) | 60 | 2.867 | 2.133 | 14/60 | 0.733 | 14/20 | 0.97 / 0.88 / 0.68 / 0.33 | 456 |
| A1, 100k v2 actor (eval-r2 run) | 60 | 2.483 | 1.983 | 12/60 | 0.500 | 12/16 | 0.95 / 0.85 / 0.42 / 0.27 | 95 |

## Paired differences (scene bootstrap, 95% interval, unadjusted)

| Comparison | Episodes | Peak | Final | Success (pp) | Final: better / tie / worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| D1-ZERO - D1-RANDOM (same run) | 120 | +0.150 [-0.200, +0.525] | +0.125 [-0.317, +0.558] | +0.8 [-16.7, +19.2] | 35 / 52 / 33 |
| D1-RANDOM - A4-32 (drop-risk2 run) (cross-run) | 120 | -0.058 [-0.333, +0.208] | +0.308 [-0.017, +0.658] | +6.7 [-6.7, +21.7] | 48 / 39 / 33 |
| D1-ZERO - A4-32 (drop-risk2 run) (cross-run) | 120 | +0.092 [-0.367, +0.517] | +0.433 [-0.109, +0.967] | +7.5 [-15.8, +30.8] | 53 / 37 / 30 |
| D1-RANDOM - A1, 100k v2 actor (eval-r2 run) (cross-run, seeds 0/2/3) | 60 | +0.533 [+0.183, +0.850] | +0.633 [+0.217, +1.050] | +11.7 [-5.0, +28.3] | 32 / 16 / 12 |
| D1-ZERO - A1, 100k v2 actor (eval-r2 run) (cross-run, seeds 0/2/3) | 60 | +0.567 [+0.033, +1.067] | +0.667 [+0.050, +1.250] | +15.0 [-5.0, +35.0] | 30 / 16 / 14 |
| A4-32 (drop-risk2 run) - A1, 100k v2 actor (eval-r2 run) (cross-run, seeds 0/2/3) | 60 | +0.383 [+0.133, +0.650] | +0.150 [-0.150, +0.433] | +3.3 [-8.3, +15.0] | 26 / 14 / 20 |

## D1-ZERO is deterministic given the observation

Every sample seed of a scene starts from the same official init state, and D1-ZERO draws no random numbers, so seeds of one scene can differ only through execution or rendering nondeterminism.

| Scene | Distinct (peak, final, steps) over 6 seeds | First decision where any seed's observation differs from seed 0 | Finals |
| ---: | ---: | ---: | --- |
| 100035 | 1 | never | 2 2 2 2 2 2 |
| 100038 | 1 | never | 4 4 4 4 4 4 |
| 100057 | 1 | never | 4 4 4 4 4 4 |
| 100060 | 1 | never | 4 4 4 4 4 4 |
| 100069 | 1 | never | 3 3 3 3 3 3 |
| 100072 | 1 | never | 3 3 3 3 3 3 |
| 100078 | 1 | never | 4 4 4 4 4 4 |
| 100085 | 1 | never | 0 0 0 0 0 0 |
| 100087 | 1 | never | 2 2 2 2 2 2 |
| 100098 | 1 | never | 4 4 4 4 4 4 |
| 100102 | 1 | never | 2 2 2 2 2 2 |
| 100137 | 1 | never | 1 1 1 1 1 1 |
| 100145 | 1 | never | 4 4 4 4 4 4 |
| 100152 | 1 | never | 1 1 1 1 1 1 |
| 100164 | 1 | never | 4 4 4 4 4 4 |
| 100166 | 1 | never | 2 2 2 2 2 2 |
| 100169 | 1 | 130 | 2 2 2 2 2 2 |
| 100175 | 1 | never | 1 1 1 1 1 1 |
| 100183 | 1 | never | 3 3 3 3 3 3 |
| 100186 | 1 | never | 3 3 3 3 3 3 |
