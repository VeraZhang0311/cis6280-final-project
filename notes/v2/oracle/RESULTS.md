# Oracle decomposition results

Source: `outputs/planning/v2/oracle-r3/summary.json`. Development scenes; see plan for scope.

| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A4-32 | 60 | 2.867 | 2.133 | 14/60 | 0.733 | 14/20 |
| A4-32-ORACLE-LATENT | 60 | 3.483 | 2.600 | 28/60 | 0.883 | 28/38 |
| A4-32-ORACLE-TASK | 60 | 3.600 | 3.283 | 36/60 | 0.317 | 37/43 |

## Paired differences (scene bootstrap, 95% interval)

| Comparison | Peak | Final | Success (pp) |
| --- | ---: | ---: | ---: |
| A4-32-ORACLE-LATENT − A4-32 | +0.617 [+0.267, +1.017] | +0.467 [-0.083, +0.933] | +23.3 [+5.0, +38.3] |
| A4-32-ORACLE-TASK − A4-32 | +0.733 [+0.433, +1.083] | +1.150 [+0.783, +1.550] | +36.7 [+18.3, +55.0] |
| A4-32-ORACLE-TASK − A4-32-ORACLE-LATENT | +0.117 [-0.067, +0.317] | +0.683 [+0.200, +1.183] | +13.3 [-5.0, +33.3] |

## Oracle traces (pooled over decisions)

| Statistic | ORACLE-LATENT | ORACLE-TASK |
| --- | ---: | ---: |
| Decisions | 19377 | 19042 |
| WM pick = latent-oracle pick | 0.304 | 0.303 |
| WM pick = task-oracle pick | 0.290 | 0.287 |
| Latent pick = task pick | 0.943 | 0.937 |
| Decisions where candidates differ in task outcome | 0.151 | 0.160 |
| WM pick loses a box within 8 s | 0.028 | 0.026 |
| Latent-oracle pick loses a box | 0.025 | 0.025 |
| Task-oracle pick loses a box | 0.008 | 0.003 |
| Mean tower-count gap, task pick − WM pick | 0.078 | 0.079 |
| Mean normalized latent regret of the WM pick | 0.569 | 0.571 |
| Decisions where WM pick misses an available success | 262 | 292 |
| Non-executable candidates | 0 | 0 |
| Branch physics errors | 0 | 0 |
| Max realized first-block latent error | 0.011691 | 0.008772 |
| Oracle compute hours | 93.44 | 95.08 |
