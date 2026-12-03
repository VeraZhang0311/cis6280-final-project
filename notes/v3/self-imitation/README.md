# v3 self-imitation

Status: **stopped; the step-1 actor is kept.** Round-1 distillation made the actor worse on the working scenes
(−4.0 points kept), so self-imitation was dropped after the round-2 collection.

- The cause was not isolated. It could be the self data or the finetune recipe; the teacher-only finetune control
  that would separate them was not run.
- The round-2 distillation job `1584434` was cancelled. Round-2 collection: Slurm `1584432` and `1584433`.
- The protected scenes were never used. See [launch.json](launch.json), [round-1.json](round-1.json) and
[round-2.json](round-2.json).

Starting actor: the step-1 teacher-only v3 actor (`checkpoints/v3-distill-s0/policy.pt`, sha256 `81f8818d...`;
[results](../distill/RESULTS.md)). Each round:

1. **Collect.** The current actor runs `D1-RANDOM` (Gaussian-noise sampling, one sample per decision, first
   block executed) on every working scene with four sample seeds. Each episode saves a trajectory record:
   the latent of every frame and every fully executed raw block.
2. **Keep successes.** An episode counts if the official success flag is set and four boxes remain at
   the end.
3. **Merge.** [self_cache.py](../../../assignment/training/data/self_cache.py) writes one latent cache:
   - the 3,652 + 484 low-noise teacher full stacks (train and val);
   - every self success of this and earlier rounds, labelled train and tagged with its round (its collection
     folder, e.g. `self-r1`);
   - the teacher's normalization statistics, unchanged.
4. **Distill.** Finetune the current actor on the merged cache with
   [train_distill_policy.py](../../../assignment/training/training/train_distill_policy.py) `--init-policy`:
   - fresh AdamW, LR schedule and EMA;
   - anchors sampled uniformly over teacher and self episodes alike;
   - final-step EMA.
   The new actor collects the next round.

Within a round, the collection success rate on the working scenes is the development signal.

## Scenes

Built by [make_pool.py](make_pool.py):

- **Candidates.** The first 1,040 val-split seeds from 600000 (600009-610569), in 10 chunks. Reference goals
  come from the scripted controller with recovery, a subgoal every 80 control steps, the same generator as
  the official goals ([goals.py](../../../assignment/training/planning/goals.py),
  [scripts/self_imitation_goals.sbatch](../../../scripts/self_imitation_goals.sbatch)).
- **Pool: 1,096 scenes.** The 100 official val scenes plus the 996 candidates whose reference reached
  four stages. 44 candidates did not, so there are 996 new scenes rather than 1,000. Lists:
  [pool/pool.json](pool/pool.json).
- **Protected, 10% (110 scenes: 103 new, 3 v2-reserved, 4 other official).** Taken by a fixed hash (`sha256("v3-protected-v1/<seed>")`) from the
  clean scenes: the pool minus the 20 development and 20 earlier v1.1-validation scenes.
- **Protected scenes are used only for the final evaluation.** They are never collected on, trained on,
  or used to choose anything.
- **All other pool scenes are working scenes (986)**, including the reused development and v1.1 scenes.
  Round 1 collects 986 x 4 = 3,944 episodes.

Test-split seeds and the teacher-data scenes (400000-419999) are not in the pool.

## Round 1

Collected by Slurm `1583546` and `1583547`. Merged and distilled by `1583548`. All three jobs exited 0:0.

**Collection.** Actor: the teacher-only v3 (`81f8818d...`). Mode: D1-RANDOM, sample seeds 0-3, on the 986 working scenes.

- **Kept: 1,217 of 3,944 episodes (30.9%).** Every episode with the success flag also ended with four boxes.
- **Scenes:** 599 of 986 have at least one success.

  | Successes (of 4 seeds) | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | Scenes | 387 | 223 | 195 | 120 | 61 |

- **Boxes:**
  - mean final 2.44, mean peak 2.86;
  - final 0/1/2/3/4 boxes: 280 / 753 / 1,097 / 597 / 1,217 episodes.
- **By sample seed:** 29.2-31.7%.
- **By unit:**
  - new-scene chunks 27.0-35.0%;
  - working-official 23.9% (89/372).

**Merged cache** (`dataset/v3-self-imitation/cache-r1`): 1,681,602 frames.

- 4,136 teacher episodes plus 1,217 self episodes from 599 scenes.
- Train: 4,869 episodes, of which 25% are self. Val: the 484 teacher val episodes.

**Distillation.**

- Ran 20k steps from the round actor at LR 1e-4, keeping the final-step EMA.
- Output: `checkpoints/v3-self-r1/policy.pt`, sha256 `23b6cc29b8efcd036d40efdeaca6066809b4fa36b9096c6d4ce73e61644e24e4`.
  The checkpoint records training phase 2 and its parent's sha256.
- Train loss: 0.145 → 0.143.
- Teacher val stayed flat:

  | | val loss | MSE random first | MSE random all | MSE zero first | MSE zero all |
  |---|---|---|---|---|---|
  | parent, step 60k | 0.1749 | 0.0522 | 0.1116 | 0.0403 | 0.1111 |
  | self-r1, step 20k | 0.1749 | 0.0546 | 0.1112 | 0.0400 | 0.1064 |

  This shows the teacher fit was not lost. It does not show whether closed-loop success improved, because that
  has not been evaluated yet.

## Round 2

The round-1 actor (`v3-self-r1`, `23b6cc29...`) collects with D1-RANDOM:

- **Scenes and seeds:** the same 986 working scenes, with sample seeds 4-7.
- **Development signal:** its success rate, compared with round 1's 30.9%.
- **Distillation data:** the successes of both rounds are merged into `cache-r2`, and the r1 actor is finetuned
  for 20k steps into `v3-self-r2`.

Before the launch, the merge was changed to tag each self episode with its round. Tests passed (103/103) and a CPU
smoke with the r1 actor wrote a trajectory record.

**Early check: the r1 actor looks worse.** Measured on the first complete unit, working-chunk-00 (90 scenes x 4 seeds):

| | step-1 actor (round 1, seeds 0-3) | r1 actor (round 2, seeds 4-7) |
|---|---|---|
| Kept | 35.0% | 25.6% |
| Mean final boxes | 2.41 | 2.21 |

- The paired per-scene difference is −9.4 points, 95% scene bootstrap [−15.8, −3.1].
- Part of the gap may be regression to the mean: chunk-00 was round 1's best unit.
- The round-2 rate is still below round 1's overall 30.9%.
- Self successes are not longer than teacher episodes (median 1,462 vs 1,478 control steps). They are 23% of the
  cache-r1 train frames.

The distillation job was held so that the r1 actor is not finetuned further before the full collection is in.
Release it with `scontrol release 1584434`, or cancel it.

**Full collection: the r1 actor is worse on all 986 scenes.**

| | step-1 actor (round 1, seeds 0-3) | r1 actor (round 2, seeds 4-7) | paired difference [95% scene bootstrap] |
|---|---|---|---|
| Kept | 30.9% | 26.9% (1,060 of 3,944) | −4.0 points [−5.7, −2.3] |
| Mean final boxes | 2.44 | 2.32 | −0.11 [−0.16, −0.07] |
| Mean peak boxes | 2.86 | 2.79 | −0.07 [−0.11, −0.03] |

Every one of the 11 units is lower in round 2. The drop ranges from −1.1 points (working-chunk-03) to −9.4 points
(working-chunk-00).

## Final evaluation (after the last round)

On the protected scenes, with several sample seeds:

- the teacher-only v3 actor;
- each round's actor;
- A4-32 for reference.

All are paired on the same scenes and seeds.
