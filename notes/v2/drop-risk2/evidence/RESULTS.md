# A4-32 drop risk, second round: final-goal gate and probe v2

Source: `outputs/planning/v2/drop-risk2` (120 scene/seed pairs per group, 20 development scenes, sample seeds [0, 2, 3, 4, 5, 6]). Probes (sha256 prefix): {'risk_probe': '8a83935381633a9d', 'risk_probe_v2': 'e60f23bb2a895d5c'}. Previous run for cross-run rows: `/mnt/projects/ll/tianzizh/cis6280-v2-drop-risk-20261201-01/outputs/planning/v2/drop-risk`. Development-scene evidence; see [plan.json](plan.json).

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

Gate open: share of decisions where the risk term counts (always 1 for ungated groups). Pick changed compares with the candidate A4-32 would pick at the same state (`min_candidate`).

| Group | Decisions | Gate open | Pick changed while open | Pick changed, all decisions | Risk of min pick (open) | Risk of chosen pick (open) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A4-32-FRISK4 | 40598 | 0.126 | 0.383 | 0.048 | 0.1827 | 0.0606 |
| A4-32-FRISK16 | 40679 | 0.128 | 0.498 | 0.064 | 0.1800 | 0.0300 |
| A4-32-RISK16-V2 | 40758 | 1.000 | 0.144 | 0.144 | 0.0232 | 0.0016 |
| A4-32-FRISK4-V2 | 40657 | 0.127 | 0.155 | 0.020 | 0.0768 | 0.0247 |

## Checks

- A4-32 against the previous run: 120 episodes compared, 119 with equal peak/final/success/steps/decisions, 119 with identical selected candidates.
  - differs: (100137, 5): final 4 vs 2, first differing pick at decision 167
- A4-32-FRISK4: 35493 gate-closed decisions, 0 picks differing from `min_candidate`; 119/120 episodes equal A4-32 up to the first open-gate decision; 27 episodes never opened the gate.
- A4-32-FRISK16: 35485 gate-closed decisions, 0 picks differing from `min_candidate`; 119/120 episodes equal A4-32 up to the first open-gate decision; 27 episodes never opened the gate.
- A4-32-FRISK4-V2: 35486 gate-closed decisions, 0 picks differing from `min_candidate`; 119/120 episodes equal A4-32 up to the first open-gate decision; 27 episodes never opened the gate.
