# Joint finetuning of the encoder, world model and v3-FH actor, with and without a goal-intent loss

Status: **closed loop of both `final/` pairs done.** The control's `best/` supplement was cancelled; only the step
20,000 checkpoints (`final/`) are evaluated.

- Both arms finished 20,000 steps:
  - control: Slurm `1588017`, COMPLETED in 11:37:42;
  - intent: Slurm `1588030`, COMPLETED in 11:48:14.

  Validation curves are in [Training results](#training-results-validation-ema-every-1000-steps).
- The frozen reference closed loop is done (Slurm `1588020`, 2:21:41).
- Closed loop of the joint pairs (submitted 2026-12-04):
  - `final/` of the control: Slurm `1592255`, COMPLETED in 2:21:39;
  - `final/` of the intent arm: Slurm `1592256`, COMPLETED in 2:22:15;
  - the control's `best/` (step 15,000), as a supplement: Slurm `1592257`, cancelled by the user's choice after
    13:52 (170 of 300 D1-RANDOM episodes; the partial output is not used).

  Results are in [Closed-loop results](#closed-loop-results-final-2026-12-04).

The deployment smoke run (Slurm `1588031`) loaded a joint `wm.pt` and `actor.pt` pair (the β = 1 smoke
`final/`) through `scripts/evaluate_v3_plan.sbatch`. It ran 100 control steps of D1-RANDOM, D-32 and D-32-END
without error.

## Question

Does training the SMWM encoder and world model together with the actor help? And does adding a goal-intent
loss help more? The goal-intent loss aligns local dynamics (inverse dynamics, z_t → z_{t+1}) with intent
dynamics (z_t → z_goal).

- **Two arms.** They differ only in the intent weight.
  - `intent1`: the intent loss shapes the encoder (weight 1).
  - `intent0`: the control. The intent head trains on detached latents, so both arms report the same metric.
- **Reference.** The frozen pair: smwm-c3 and v3-FH best.pt.

## Data: pixels of the v3 actor episodes

The cluster's derived cache had `index.json` and `actions.f32` but not `frames.u8`, so the encoder could not be
trained. [extract_frames.py](../../../assignment/training/data/extract_frames.py) rebuilds the pixels from the
raw Hugging Face shards (`YongYong/cis6280-stack-datasets-v2`, folder `bc-noise-4cube-20k`, 40 tar shards, 187 GB).

- **Episodes.** Only the v3 actor episodes are kept:
  - split train or val, sigma ≤ 0.04, all four boxes placed;
  - 3,652 train and 484 val episodes.
- **Frames.** For each episode, frames 0..n, with n = min(control_steps//5, length−1). These are every frame a v3
  anchor or its goal can touch.
- **Size.** 1,238,547 frames: 1,093,258 train and 145,289 val, 121.8 GB.
- **Layout.** The frames go into a compact memmap with the same tiling as `data/cache.py` (front|side along the
  width). `frames.json` maps each episode's compact start to its derived start.
- **Checks per episode.**
  - The RGB steps are 0, 5, 10, ….
  - The frame count equals the derived length.
  - The raw action blocks equal `actions.f32` exactly.
- **Run.** Slurm `1587744`, CPU, 4 shards at a time. Each shard is deleted after it is read.
- **Run.** Completed in 13 min 48 s; the 40 shards came down at 100–180 MB/s. All 4,136 episodes passed the
  checks. The memmap occupies about 29 GB on disk, because ZFS compresses it.
- **Encoder check (Slurm `1587821`).** [check_frames.py](check_frames.py) re-encodes 4,096 random rebuilt frames
  with the frozen smwm-c3 (eval mode, bf16, like `data/encode.py`) and compares them with `latents-smwm-c3`.
  - Cosine similarity: at least 0.99989.
  - Largest absolute difference: 0.016 (float16 storage).
  - Every new latent's nearest cached latent among the 4,096 is its own frame.
  - So the pixels and the frame alignment are right.

## Model and losses

[joint_finetune.py](../../../assignment/training/training/joint_finetune.py). Each sample is a v3 anchor a with
its goal a+K, where K is uniform in 1..R (the v3 recipe). Six frames are encoded with gradients:

- a−3, a−2, a−1: the v3-FH frame history;
- a and a+1;
- the goal a+K.

With H = 4, nine frames are encoded per sample: a−3..a, a+1..a+4 and a+K. Slots before the episode start
repeat its first frame and are masked. Future slots after the last pre-stop frame repeat it and are masked.

| Loss | Definition | Weight |
|---|---|---|
| actor | v3-FH flow matching on normalized latents. The normalization is fixed to the smwm-c3 train statistics. | 1 |
| pred | open-loop autoregressive rollout MSE over H = 4 blocks from the full context a−2..a (see below) | 1 |
| inverse | SMWM inverse dynamics MSE on the three pairs of a−2..a+1 (guards against collapse) | 1 |
| intent | β-NLL (β = 1) of the normalized block a_t under the Gaussian q(a_t \| z_t, z_{a+K}). The reported metric is the plain NLL. | 1, or 0 (probe) |

- **Intent head.** It mirrors the inverse head: Linear(384, 256)–ReLU–Linear(256, 256)–ReLU–Linear(256, 250).
  The output is the mean and log-variance, and the log-variance is clamped to [−7, 3].
- **Relation to inverse dynamics.** With K = 1, the intent loss is inverse dynamics with a likelihood.
- **Masks.** pred and inverse use samples whose a−2 is inside the episode.

### Why pred is a rollout loss and not the SMWM teacher-forced loss

The first smoke run (Slurm `1587822`) used the SMWM pretraining loss: teacher forcing on all three predictor
positions. It showed a problem within 100 warmup steps:

- the validation teacher-forced error fell tenfold;
- the 16-block rollout error rose sixfold (0.021 → 0.125 of the latent variance);
- chunk ranking fell from 0.996 to 0.926.

The deployed smwm-c3 `model.pt` is not the pretrained model. Its info records
`init: jepa/smwm-c3/pretrain.pt` and 60,000 steps of stage-4 on-policy finetuning. Stage 4 trains only 16-block
rollouts from full three-frame contexts. A per-position check on 512 validation windows (Slurm `1587830`) shows
the result:

| smwm-c3 teacher-forced error (latent variance 0.16) | position 0 (1 frame) | position 1 (2 frames) | position 2 (3 frames) |
|---|---|---|---|
| BatchNorm eval (deployed) | 0.105 | 0.092 | 0.0008 |
| BatchNorm batch statistics | 0.121 | 0.109 | 0.025 |

- **Diagnosis.** The partial-context positions are untrained. The teacher-forced loss spends its gradient on
  them and disturbs the full-context predictor that planning uses.
- **Fix.** pred is now the stage-4 kind of objective: an open-loop rollout from the full context. It runs for H
  blocks because H = 16 would need 16 more encoded frames per sample. The 16-block rollout error and the chunk
  ranking are monitored on validation.

## Optimization

| Group | Parameters | LR | Weight decay | Betas |
|---|---|---|---|---|
| encoder | ViT and projector | 3e-5 | 1e-3 | (0.9, 0.999) |
| world model | predictor, pred_proj, action encoder, inverse head | 1e-4 | 1e-3 | (0.9, 0.999) |
| intent head | new | 1e-4 | 1e-3 | (0.9, 0.999) |
| actor | v3-FH | 3e-4 | 1e-2 (not on 1-D parameters) | (0.9, 0.95) |

- **LRs.** The encoder LR is a tenth of the actor's, following the other group's recipe (3e-5 vs 3e-4). The world
  model keeps its stage-4 finetune LR.
- **Steps.** 20,000 steps at batch 256 (microbatch 64), with 1,000 warmup steps and a cosine schedule.
  - About 0.52 steps/s and 25 GB on one L40.
  - Data wait is under 3% with 12 loader workers.
- **Clipping.** Unit norm, separately for the actor and for the world-model side.
- **EMA.** 0.999 over all parameters.
- **BatchNorm.** The projector and pred_proj layers stay in eval mode (the smwm-c3 running statistics), so the
  actor trains on the latents it sees when deployed. Predictor dropout stays on, as in SMWM training.
- **Sampling.** The batch of step s is drawn from rng([seed, s]), so a restarted run sees the same batches.
- **Initialization.** smwm-c3 `model.pt` and v3-FH `best.pt` (step 42,000). The optimizer is new.

## Smoke runs: stability of the encoder (600 steps, warmup 200, so full LR from step 200)

Validation at step 0 (the frozen pair) and step 200. Slurm `1587843` (intent, plain NLL) and `1587889` (control).

| Validation | step 0 | control, step 200 | intent plain NLL, step 200 | intent plain NLL, step 600 |
|---|---|---|---|---|
| latent variance | 0.166 | 0.165 | 0.505 | 0.399 |
| effective rank | 42.1 | 41.3 | 34.4 | 37.6 |
| rollout error, block 1 / 16 (relative) | 0.0044 / 0.021 | 0.0036 / 0.008 | 0.011 / 0.072 | 0.028 / 0.057 |
| chunk ranking top-1 (final block) | 0.996 | 1.000 | 0.938 | 0.961 |
| actor FM loss | 0.1716 | 0.1739 | 0.1764 | 0.1742 |
| intent NLL (control: probe) | 1.099 | 0.505 | 0.267 | −0.046 |
| world-model-side gradient norm (train) | — | 0.77 | 2.8 | 4.7 |

- **The control is stable.** Joint training with the rollout loss keeps the latent scale and rank, and it
  improves the 16-block rollout. The actor loss rises a little at the peak LR.
- **The plain Gaussian NLL takes over the encoder.** As the head grows confident, the NLL gradient grows as
  1/σ², and the world-model side is clipped at every step. Meanwhile:
  - the latent variance doubles to triples and the rank falls;
  - the rollout error triples;
  - the NLL keeps falling (below 0) while the mean's MSE improves only a little (0.358 → 0.260).
- **Next.** β-NLL (Seitzer et al. 2022) weights each dimension by stop-grad(σ^(2β)):
  - β = 1 gives the mean an MSE gradient, on the scale of inverse dynamics;
  - β = 0.5 is the paper's default.

  Smoke runs: Slurm `1587920` (β = 0.5, stopped after step 200) and `1587921` (β = 1).

| Validation | control, step 600 | β = 0.5, step 200 | β = 1, step 200 | β = 1, step 600 |
|---|---|---|---|---|
| latent variance / effective rank | 0.163 / 41.3 | 0.478 / 34.0 | 0.444 / 33.6 | 0.446 / 35.6 |
| rollout error, block 16 | 0.0072 | 0.034 | 0.018 | 0.016 |
| chunk ranking top-1 (final block) | 1.000 | 0.965 | 0.992 | 0.996 |
| actor FM loss / sampled MSE, first block (zero init) | 0.1730 / 0.059 | 0.1752 / 0.056 | 0.1750 / 0.057 | 0.1734 / 0.053 |
| intent NLL / MSE | 0.154 / 0.273 (probe) | 0.293 / 0.293 | 0.404 / 0.291 | 0.084 / 0.231 |
| world-model-side gradient norm (train) | 0.84 | 1.09 | 0.76 | 1.62 |

- **Scale.** The latent variance rises about 2.7× under every intent objective, and the rank falls, so the push
  is in the objective's direction and not only in its scale. With β = 1 it stops growing after step 200.
- **Choice: β = 1.** It removes the 1/σ² instability.
  - The world model stays at least as good as the frozen reference: rollout error 0.016 vs 0.021 at block 16,
    ranking 0.996.
  - The actor matches the control.
  - Intent is learned better than by the control's probe.
- **The representation change is the treatment.** The closed loop decides whether it helps.
- **Both arms use β = 1.** The control's head (on detached latents) trains with β = 1 too, so the arms differ only
  in whether the intent gradient reaches the encoder.

## Evaluation

Every 1,000 steps, the EMA is evaluated on fixed validation data (1,024 anchors and 256 windows):

- the actor's flow-matching loss and its sampled MSE (random and zero init);
- pred, the inverse loss, the intent NLL and the intent MSE;
- the latent variance and effective rank;
- open-loop rollout error at 1–16 blocks, relative to the latent variance;
- chunk ranking: the teacher chunk against 7 chunks from other windows, ranked by distance to the real frame
  a+16 (final block or minimum over blocks).

Step 0 is the frozen reference.

- **Checkpoints.** `best/` holds the EMA with the lowest validation actor loss (earliest on ties). Each folder
  (`best/`, `final/`, `step-*`) holds a deployable pair:
  - `wm.pt` for `--world-model`;
  - `actor.pt` for `--policy`, whose `encoder` field points to that `wm.pt`.
- **Closed loop.** After training: D1-RANDOM, D-32 and D-32-END for both arms and the frozen reference, on the
  same scenes and seeds (100 val scenes × sample seeds 0/2/3).

### Which checkpoint is compared (decided on 2026-12-03, before any closed-loop result of the joint runs)

- **Primary: `final/` of each arm.** This is the EMA at step 20,000, when the LR has decayed to 0. Both arms use the
  same rule.
- **Why not `best/`.** Through step 2,000 (control) and step 1,000 (intent), neither arm's validation actor loss
  went below step 0 (0.1716):
  - control: 0.1738 at step 1,000 and 0.1739 at step 2,000;
  - intent: 0.1746 at step 1,000.

  So `best/` was still the frozen reference itself. Under the min-actor-loss rule, `best/` could end up equal to
  the reference and would not test the joint training.
- **`best/` as a supplement.** It is evaluated only if it ends after step 0.
- **Plans.** `python notes/v3/joint/make_plans.py --ref-actor checkpoints/v3fh-s0/best.pt --runs
  checkpoints/joint-intent0-s0 checkpoints/joint-intent1-s0 --folder final --out notes/v3/joint`
- **How `best/` ended.**
  - The control's `best/` is step 15,000 (actor loss 0.17158 against 0.17163 at step 0), so it is evaluated as a
    supplement (`eval-plan-intent0-s0-best.json`, with `--folder best --runs checkpoints/joint-intent0-s0`).
  - The intent arm's `best/` is step 0, the frozen reference, so it is not evaluated.
  - **The control's `best/` run was cancelled (2026-12-04, the user's choice).** Only the step 20,000 checkpoints
    are used. `best/` won on a 0.00005 margin in validation actor loss, and its validation metrics are close to
    `final/` (actor 0.1716 against 0.1718, 16-block rollout 0.0052 against 0.0049). The run (Slurm `1592257`)
    had finished 170 of 300 D1-RANDOM episodes in `outputs/planning/v3/joint-intent0-s0-best`. They are left on
    disk but not compared, because no group is complete.

The plans (copied byte-identical from the cluster):

| Plan | sha256 | Actor | WM |
|---|---|---|---|
| `eval-plan-ref.json` | `8fcd5699…` | v3-FH `best.pt` (`7f579662…`) | smwm-c3 (`26590118…`) |
| `eval-plan-intent0-s0.json` | `3504d982…` | control `final/` (`a00401f0…`) | `8309fdb1…` |
| `eval-plan-intent1-s0.json` | `3931c569…` | intent `final/` (`8d7a1f12…`) | `71dbad75…` |
| `eval-plan-intent0-s0-best.json` | `c894f9e3…` | control `best/`, step 15,000 (`27a346e0…`) | `fb281686…` |

## Training results (validation EMA, every 1,000 steps)

Rollout errors are relative to the latent variance. Chunk ranking was 1.0 (or 0.996) top-1 at every step after
step 0 in both arms, so it is left out.

| Step | Arm | Actor FM | Zero-init MSE (first) | Inverse | Intent NLL | Intent MSE | Latent var | Rank | Rollout 1 | Rollout 4 | Rollout 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | both (frozen) | 0.1716 | 0.0513 | 0.0398 | 1.099 | 0.358 | 0.166 | 42.1 | 0.0044 | 0.0090 | 0.0209 |
| 1,000 | control | 0.1738 | 0.0627 | 0.0390 | 0.079 | 0.225 | 0.157 | 41.5 | 0.0034 | 0.0053 | 0.0074 |
| 1,000 | intent | 0.1746 | 0.0631 | 0.0426 | −0.072 | 0.207 | 0.407 | 37.0 | 0.0067 | 0.0109 | 0.0137 |
| 5,000 | control | 0.1738 | 0.0613 | 0.0348 | −0.101 | 0.140 | 0.131 | 43.1 | 0.0031 | 0.0047 | 0.0066 |
| 5,000 | intent | 0.1744 | 0.0564 | 0.0364 | −0.346 | 0.088 | 0.266 | 46.5 | 0.0075 | 0.0096 | 0.0108 |
| 10,000 | control | 0.1724 | 0.0591 | 0.0327 | −0.169 | 0.117 | 0.125 | 43.1 | 0.0028 | 0.0042 | 0.0059 |
| 10,000 | intent | 0.1729 | 0.0583 | 0.0345 | −0.421 | 0.075 | 0.222 | 48.3 | 0.0065 | 0.0086 | 0.0102 |
| 15,000 | control | 0.1716 | 0.0548 | 0.0311 | −0.204 | 0.107 | 0.128 | 42.5 | 0.0025 | 0.0037 | 0.0052 |
| 15,000 | intent | 0.1721 | 0.0573 | 0.0339 | −0.448 | 0.072 | 0.217 | 48.7 | 0.0062 | 0.0078 | 0.0099 |
| 20,000 | control | 0.1718 | 0.0547 | 0.0308 | −0.215 | 0.105 | 0.131 | 42.1 | 0.0024 | 0.0036 | 0.0049 |
| 20,000 | intent | 0.1721 | 0.0555 | 0.0338 | −0.454 | 0.071 | 0.220 | 48.6 | 0.0060 | 0.0072 | 0.0101 |

For the control, the intent columns are the probe on detached latents.

- **The actor does not improve on teacher data.**
  - Both arms rise to about 0.174 while the LR warms up, then come back to the step-0 loss as it decays.
  - The zero-init sampled MSE ends slightly worse than at step 0 (0.0547 and 0.0555 against 0.0513).
  - v3-FH `best.pt` was already trained on this data for 42,000 steps, so the actor loss was at its floor.
- **The world model improves in both arms.**
  - Control: the 16-block rollout error drops 4.3× (0.0209 → 0.0049). The inverse loss improves 23%. The latent
    variance and rank stay close to the start (0.131, 42.1).
  - Intent: the 16-block rollout error drops 2.1× (→ 0.0101). This is half the control's gain.
- **The intent loss changes the representation.**
  - The latent variance overshoots to 0.41 at step 1,000 and settles at 0.22 (1.7× the control's).
  - The effective rank rises to 48.6, against 42.1 for the control and at step 0.
  - The intent is predicted much better than by the control's probe: NLL −0.454 against −0.215, MSE 0.071
    against 0.105.

Whether any of this changes the closed loop is the open question. The reference closed loop (`1588020`, 100 val
scenes × 3 sample seeds = 300 episodes per group):

| Group | Mean final boxes | Mean peak boxes | Success | s per decision |
|---|---|---|---|---|
| D1-RANDOM | 2.523 | 2.977 | 0.337 | 0.166 |
| D-32 | 2.487 | 3.053 | 0.327 | 0.461 |
| D-32-END | 2.360 | 2.923 | 0.293 | 0.470 |

## Closed-loop results (`final/`, 2026-12-04)

Same 100 val scenes × sample seeds 0/2/3 for every pair, 300 episodes per group. Paired scene bootstrap (2,000
draws, 95% interval). Output: `outputs/planning/v3/joint-compare-final.json` in the run workspace.

```
python notes/v3/joint/compare.py --ref outputs/planning/v3/joint-ref --intent0 outputs/planning/v3/joint-intent0-s0 \
    --intent1 outputs/planning/v3/joint-intent1-s0 --out outputs/planning/v3/joint-compare-final.json
```

| Pair | Group | Mean final boxes | Mean peak boxes | Success | Reach 3 / keep 3 | Reach 4 / keep 4 | s per decision |
|---|---|---|---|---|---|---|---|
| reference | D1-RANDOM | 2.523 | 2.977 | 0.337 | 210 / 148 | 126 / 101 | 0.166 |
| reference | D-32 | 2.487 | 3.053 | 0.327 | 231 / 141 | 119 / 98 | 0.461 |
| reference | D-32-END | 2.360 | 2.923 | 0.293 | 218 / 132 | 110 / 88 | 0.470 |
| control `final/` | D1-RANDOM | 2.547 | 3.023 | 0.307 | 219 / 144 | 118 / 92 | 0.172 |
| control `final/` | D-32 | 2.490 | 3.000 | 0.330 | 198 / 130 | 121 / 99 | 0.477 |
| control `final/` | D-32-END | 2.467 | 2.867 | 0.283 | 196 / 134 | 101 / 85 | 0.485 |
| intent `final/` | D1-RANDOM | 2.157 | 2.580 | 0.340 | 177 / 126 | 124 / 102 | 0.175 |
| intent `final/` | D-32 | 2.087 | 2.527 | 0.320 | 175 / 113 | 112 / 96 | 0.481 |
| intent `final/` | D-32-END | 1.913 | 2.373 | 0.250 | 167 / 107 | 99 / 75 | 0.486 |

Paired differences in mean final boxes (peak boxes in the last column):

| Difference | D1-RANDOM | D-32 | D-32-END | Peak boxes (D1-RANDOM / D-32 / D-32-END) |
|---|---|---|---|---|
| control − reference | +0.023 [−0.143, +0.193] | +0.003 [−0.183, +0.197] | +0.107 [−0.043, +0.263] | +0.047 / −0.053 / −0.057 (all intervals include 0) |
| intent − reference | −0.367 [−0.610, −0.130] | −0.400 [−0.640, −0.167] | −0.447 [−0.667, −0.230] | −0.397 / −0.527 / −0.550 (all exclude 0) |
| intent − control | −0.390 [−0.610, −0.177] | −0.403 [−0.657, −0.160] | −0.553 [−0.760, −0.357] | −0.443 / −0.473 / −0.493 (all exclude 0) |

| Difference within a pair (final boxes) | reference | control `final/` | intent `final/` |
|---|---|---|---|
| D-32 − D1-RANDOM | −0.037 [−0.193, +0.130] | −0.057 [−0.223, +0.107] | −0.070 [−0.243, +0.107] |
| D-32-END − D1-RANDOM | −0.163 [−0.340, +0.010] | −0.080 [−0.217, +0.060] | −0.243 [−0.413, −0.080] |

- **The control's joint finetune does not change the closed loop.** All three groups are within ±0.11 boxes of the
  frozen reference, and every interval includes 0. The 4.3× lower 16-block rollout error of its WM does not show up
  as a closed-loop gain. The one interval that excludes 0 is a smaller peak-to-final loss for D-32-END (−0.163
  [−0.273, −0.057]); its final boxes are +0.107 [−0.043, +0.263].
- **The intent arm is worse by about 0.4 boxes in every group**, against both the control and the reference.
  - Peak boxes fall by as much as final boxes, so the episodes reach fewer boxes; they do not lose more of them.
  - Success (all four boxes kept) does not differ (D1-RANDOM +0.033 [−0.040, +0.103] against the control). The loss
    is in the episodes that do not finish: fewer reach 3 boxes (177 against 219 of 300 in D1-RANDOM).
  - This is one training seed per arm.
- **The WM-ranked pick still does not beat a single random sample** in any pair (D-32 − D1-RANDOM within ±0.07,
  intervals include 0). The final-block rule D-32-END is lower in all three pairs, significantly so for the intent
  pair.
- **Chunk execution.** By the rule in [`notes/v3/chunk`](../chunk/README.md), the pooled D1-RANDOM + D-32 mean final
  boxes pick the pair: control 2.518 against intent 2.122 (600 episodes each). The control `final/` pair is used.
