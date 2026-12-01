# A4-32 drop risk, second round: final-goal gate and probe v2

Status: **complete, all three primaries null**. See [RESULTS.md](RESULTS.md).

- **Gate** (`A4-32-FRISK4 - A4-32`, final boxes): +0.058 [-0.067, +0.192].
- **Probe v2** (`A4-32-RISK16-V2 - A4-32`): +0.033 [-0.192, +0.250].
- **Both** (`A4-32-FRISK4-V2 - A4-32`): -0.000 [-0.100, +0.108].

The gate removes round one's progress cost. Under the final goal, though, the risk term overrides
most picks without lowering real box losses. Probe v2 cuts false alarms (overrides with no box down:
0.48 -> 0.11) but still trades reaching four boxes for keeping them.

Run: Slurm `1581987`, 600/600 episodes in 1:52:51 (see [launch.json](launch.json)). CPU smoke:
`1581986`. Evidence:
[summary.json](evidence/summary.json), [run.json](evidence/run.json), the
[600-episode bundle](evidence/drop-risk2-evidence-600.tar.gz) (episode records, report, diagnostic and
job log; steps.jsonl, counts.jsonl and videos stay on GRASP).

## Why

The [first closed-loop run](../drop-risk/RESULTS.md) found that adding `w x P_drop` to A4-32's score
cut drops but lowered peak boxes. RISK4 - A4-32 was -0.092 [-0.408, +0.225] in final boxes and
-0.258 [-0.483, -0.025] in peak boxes. Two observations point at the fixes tested here.

1. **Where boxes are lost.** In the first run's A4-32 episodes, 55% of the decisions that lost a box
   (71/129) came while the final goal was active, but only 13% of all decisions did. At four boxes
   under the final goal, A4-32 lost a box in 20% of decisions; RISK16 in 6%. The planner knows which
   goal is active, so it can turn the risk term on only there. This is the same kind of gate HOLD
   used, and it reads no simulator state.
2. **Where the probe raises false alarms.** v1 was trained on real latents of decisions with at least
   one box. It never saw an empty table, yet in the loop it gave the WM's own pick a mean risk of
   0.07-0.08 with no box down, and RISK4 overrode 39% of those picks. Probe v2 is trained on the
   WM's imagined latents, which are what the planner actually scores, and keeps decisions with no box
   as negatives.

## Planner modes

All keep A4-32 (same actor, WM, 32 candidates, 16 imagined blocks, goal switching, one executed
block) and use `cost = min_b d_b / reference_gap + w x max_{b in 4,8,12,16} P_drop(imagined latent_b)`:

| Mode | w | Risk term counts | Probe |
| --- | ---: | --- | --- |
| `A4-32-FRISK4` | 4 | only while the final goal is active | v1 |
| `A4-32-FRISK16` | 16 | only while the final goal is active | v1 |
| `A4-32-RISK16-V2` | 16 | always | v2 |
| `A4-32-FRISK4-V2` | 4 | only while the final goal is active | v2 |

While the gate is closed, a gated mode takes exactly A4-32's pick; it still runs the probe and logs
the risk. v1 weights are the first run's (4 primary, 16 strongest retention). v2 weights were chosen
on the fit scenes with WM distances (16 ungated, 4 gated), because v2's calibrated outputs are on a
different scale.

## Probe v2

Four probes were trained on the branch-log fit split and compared offline (Slurm `1581918` and
`1581962`). The comparison used the heldout override rate by box count, the offline counterpart of the
first run's failure. Offline, v1's `min+4risk` override at no box (0.42) matched the closed loop
(0.39).

| `min+4risk` heldout | Override at 0 / 1 / 2 / 3+ boxes | WM regret vs `min` |
| --- | --- | --- |
| v1 | 0.42 / 0.26 / 0.29 / 0.37 | -0.030 [-0.066, -0.004] |
| imagined latents + empty-table negatives | 0.19 / 0.28 / 0.39 / 0.47 | -0.023 [-0.047, -0.002] |
| empty-table negatives | 0.23 / 0.24 / 0.28 / 0.35 | -0.023 [-0.057, +0.007] |
| **empty-table negatives, calibrated (v2)** | **0.08 / 0.10 / 0.09 / 0.15** | -0.026 [-0.052, -0.011] |

The WM pick's real drop rate is 0 / 1.5 / 1.9 / 4.7% at those counts.

- **Imagined latents did not help.** Training on the WM's imagined latents raised overrides at
  two or more boxes, so v2 is trained on real latents like v1.
- **The fix is two things.** Empty tables become negatives. The output is prior-corrected:
  training used a class-balanced loss (`pos_weight` = 42), so raw outputs overstate odds about
  42-fold. v2 reports `sigmoid(logit - log(pos_weight))`. That squashes small risks (0.1 -> 0.003)
  and keeps confident ones.
- **The choice of v2 was made on offline data.** The closed loop is the test.

Command (Slurm `1581976`): `screen_scores.py --probe --probe-min-count 0 --probe-calibrate
--save-probe checkpoints/drop-risk-probe-v2.pt`. The same screen with v1 settings reproduced v1's
weights exactly.

## Evaluation

The run uses the same 20 development scenes x sample seeds 0/2/3/4/5/6 as the first run, with a
fresh A4-32 in the same job: 5 groups x 120 = 600 episodes.

Primaries ([plan.json](plan.json)): `FRISK4 - A4-32` (gate), `RISK16-V2 - A4-32` (probe), and
`FRISK4-V2 - A4-32` (both), in final boxes, with scene bootstrap. Same-weight comparisons isolate one
change at a time. Some are within the run (`FRISK4-V2 - FRISK4`); others are against the first run's
groups (`RISK16-V2 - RISK16`, `FRISK4 - RISK4`, `FRISK16 - RISK16`). This is possible because A4-32
reproduces across runs: 119/120 episodes are identical. The exception is one episode with execution
or rendering nondeterminism; see the checks in RESULTS.md.

These fixes were designed after seeing development-scene results. A positive result would justify a
reserved-scene run, not a claim.
