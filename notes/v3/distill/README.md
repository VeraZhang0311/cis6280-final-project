# v3 distillation, step 1: imitation-train a history goal actor on full-stack teacher episodes

Status: **complete.** See [RESULTS.md](RESULTS.md).

- **Training:** Slurm `1583322`, 60k steps, W&B `6280_actor/v3-distill-s0`.
- **Closed loop:** Slurm `1583333`, 240 episodes.
- **Main results**, final boxes, all cross-run:
  - the v3 actor alone beats the old 100k actor alone by +0.63 [+0.22, +1.05] (random start);
  - it is at least on par with the A4-32 planner: +0.31 [-0.02, +0.66] random, +0.43 [-0.11, +0.97] zero.
- **Zero vs random start:** +0.125 [-0.317, +0.558], no reliable difference. The zero start is fully
  deterministic: each scene gives one trajectory.

Launch details: [launch.json](launch.json), [eval-plan.json](eval-plan.json).
Later steps (not started): a self-imitation loop that collects the actor's own successful episodes and
distills them back in.

## What changes from the v2 actor

| | v2 actor (A-series) | v3 actor (this step) |
| --- | --- | --- |
| Initialization | adapter finetune of the official actor | from scratch, same Transformer size (dim 512, depth 8, 8 heads, MLP 2048) |
| Condition | one token from `z`, plus a zero-initialized adapter of `[g-z, z*(g-z)]` | one observation token from `[z, g-z, z*(g-z)]`, plus three history tokens |
| History | none | the action blocks executed after frames t-3, t-2, t-1; a learned padding token before the episode start |
| Proprioception | none | none (deliberately left out) |
| Training data | all low-noise train episodes (sigma <= 0.04) | low-noise train episodes that placed all four boxes: **3,652** (val: 484) |
| Training noise | Gaussian rectified flow | Gaussian rectified flow (unchanged) |
| Sampling start | Gaussian noise | compared: Gaussian noise (`random`) vs a fixed zero tensor (`zero`) |

`z` and `g` are the normalized current and active-goal latents of the frozen smwm-c3 encoder. Actions
are the 16 future blocks of 5 control steps (125 values each), normalized with the cache statistics.
History blocks use the same normalization.

## Data

Source: the released offline cache, with no new collection:

- `derived/jepa-cache-4cube-20k`: index and executed actions;
- `derived/latents-smwm-c3`: frame latents.

Both are on GRASP under `cis6280-v2-actor-20261104/dataset/derived`. Proprioception and raw episodes
are not on GRASP; v3 does not need them.

**Episode filter:** split, `sigma <= 0.04` and `placed == 4`.

| Split | Episodes | Anchors (all pre-stop) | Anchors with a full 16-block label | Anchors with three history blocks |
| --- | ---: | ---: | ---: | ---: |
| train | 3,652 | 1,089,606 | 1,034,826 | 1,078,650 |
| val | 484 | 144,805 | 137,545 | 143,353 |

**Anchors and goals.** This is the A4 recipe (`include_tail`):

- every pre-stop anchor is used;
- `R = min(16, remaining pre-stop blocks)`;
- the goal is the latent `K` blocks ahead in the same episode, with `K` uniform in `1..R`;
- labels after `R` are masked.

## Training recipe

Fixed before training ([scripts/train_distill_actor.sbatch](../../../scripts/train_distill_actor.sbatch)):

- **Optimizer:** AdamW, betas (0.9, 0.95), weight decay 0.01 (not on `pos` or parameters with fewer
  than 2 dims), gradient clip 1.
- **Schedule:** LR 3e-4 with 2,000 warmup steps, then cosine decay over 60,000 steps.
- **Batch:** effective batch 1,024, microbatch 256.
- **EMA** 0.999 with the original startup schedule.
- **Checkpoint rule:** final-step EMA. Validation metrics do not select the model.
- **Validation** every 2,000 steps on 1,024 fixed val anchors:
  - the flow-matching loss;
  - sampled-action MSE for the first block and for all valid blocks, for both sampling inits.

The batch and LR follow the official actor's from-scratch recipe (batch 1,024, LR 3e-4). 60k steps is
about 56 passes over the train anchors.

Code: [distill_policy.py](../../../assignment/training/training/distill_policy.py) (model, data,
sampler, checkpoints) and [train_distill_policy.py](../../../assignment/training/training/train_distill_policy.py)
(trainer). Tests: [tests/test_distill_policy.py](../../../tests/test_distill_policy.py).

## Closed-loop comparison of the two sampling starts

Two planner-free modes (no WM, like A1) are in `assignment/training/planning`:

- `D1-RANDOM` samples from Gaussian noise;
- `D1-ZERO` integrates from a zero tensor, so the actor is deterministic.

Both execute the first block of one sample per decision and replan after every block. The agent keeps
the last three executed blocks (clipped to [-1, 1], renormalized) as history. Goals, goal switching and
the task are the same as the A-series evaluation. `evaluate_goal_actor.py` runs them with
`--groups D1-RANDOM D1-ZERO` and pairs `D1-ZERO - D1-RANDOM`.

## Risks to watch

- **Copying past actions.** An imitation policy that sees its own past actions can learn to repeat
  them and then fail to react in closed loop. Offline validation MSE can look good while this
  happens. If closed loop shows it, a run with history dropout is the next variant.
- **Only successful episodes.** The actor never sees recoveries from teacher noise beyond sigma 0.04,
  or from failed stacks.
