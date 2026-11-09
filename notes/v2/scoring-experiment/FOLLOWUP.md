# Clean T1 hold experiment

Date: 2026-11-08. Status: implementation and deterministic verification in
progress; closed-loop GPU results pending.

## Motivation and previous evidence

On the locked scene `100038`, seed `0`, T1 reached four boxes and finished with
three, compared with four and one for v2 A4-32. The first retention follow-up
did not improve T1:

| Group | Peak | Final | Interpretation |
| --- | ---: | ---: | --- |
| `A4-32-T1` | 4 | 3 | retained reference |
| `A4-32-T1-L4` | 2 | 1 | late-four averaging damaged approach behavior |
| `A4-32-T1-H8` | 0 | 0 | intermediate endpoint was a poor selector |
| `A4-32-T1-H12` | 0 | 0 | intermediate endpoint was a poor selector |
| `A4-32-T1-L4-HOLD` | 2 | 1 | never reached the target, so Hold was not tested |

The L4-HOLD group inherited L4 before confirmation. It therefore failed before
the hold state could activate and cannot establish whether a post-completion
hold state is useful.

## Locked second experiment

Every group uses the released 120k A4 goal actor, original frozen WM, official
dense goals, 32 candidates, 16 generated and imagined blocks, ten flow velocity
evaluations, real-observation-only goal switching, one executed block, and the
same scene and policy seed.

| Group | Before confirmation | After confirmation |
| --- | --- | --- |
| `A4-32-T1` | retained T1 | retained T1 |
| `A4-32-T1-HOLD-MEAN` | **exact retained T1** | minimize normalized mean distance over blocks 13–16 |
| `A4-32-T1-HOLD-WORST` | **exact retained T1** | late-four mean + `0.25 *` late-four maximum |

The two experimental groups must produce exactly the same candidate costs and
selected candidate as T1 before their latch activates. This is checked by a
deterministic unit test. No L4, H8, H12, stage-dependent weight, different
candidate count, or different rollout horizon is present during approach.

## Hold state machine

The latch activates only after two consecutive planning decisions satisfy both:

1. the active reference is the final official subgoal; and
2. the current **real observation** has strict latent distance below
   `0.25 * ||g_final - g_previous||^2`.

The latch remains active for the rest of the episode. It reads no simulator
truth, box count, placement count, reward, or success. Traces record the
confirmation streak, latch state, hold rule, candidate retention distances,
selection costs, and selected candidate.

## Decision rule

This is a debugging screen on one scene, not final evidence.

- Promote a hold variant only if it preserves T1's peak of four and improves
  final boxes or official success.
- If neither variant activates, inspect the real-observation confirmation trace;
  do not change the hold cost based on a non-activated run.
- If both activate but reduce final boxes, retain T1 and stop this hypothesis.
- If one succeeds, freeze it before a paired multi-scene run. Do not tune it on
  the confirmation scenes.

Primary metrics are final boxes, success, target retention
`P(final >= 4 | peak >= 4)`, number and first step of hold activations, and
peak-to-final loss. Peak boxes and decision latency are guardrails.
# Low-intervention feasibility follow-up (local only, 2026-11-09)

The clean Hold experiment reached four boxes in every group, but both post-confirmation
latent-tracking variants finished with one box versus three for T1. The negative result
is retained locally. It motivates a separate, controlled test of reduced intervention:

- `A4-32-T1-IDLE`: exact T1 until two consecutive real final-goal confirmations, then
  emit a zero raw-action block.
- `A4-32-T1-LOWACT`: exact T1 until confirmation, then select the sampled candidate
  whose first executable block has minimum mean-squared raw action.
- `A4-32-T1-GATED`: exact T1 until confirmation, restrict candidates to T1 score within
  `0.05` of the best, then select minimum action effort.

Primary endpoint: final boxes. Secondary endpoints: peak-to-final loss, target retention,
activation step, selected action effort, and decision latency. These are feasibility
ablations, not replacements for T1; one scene cannot support confidence intervals.
