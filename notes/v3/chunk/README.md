# Open-loop chunk execution: executing more than the first block of each sampled chunk

Status: **done for the control (`intent0-s0`) `final/` pair** (Slurm `1592679`, `1592680`, `1592681`, all
COMPLETED on 2026-12-04). Results are in [Results](#results-control-final-pair-2026-12-04). The deployment smoke
run (Slurm `1592506`) passed.

## Question

In every D mode so far, the actor samples a 16-block chunk and only its first block (5 control steps) is executed
before the next sample. Does executing more of the chunk change the closed loop? This is asked both for the actor
alone and for a WM-ranked pick:

- **D1-RANDOM-X\<k\>**: one sample from Gaussian noise, no WM.
- **D-32-X\<k\>**: 32 samples, ranked by the WM with the D-32 rule (minimum imagined distance to the active goal over
  blocks 1..16, earliest tie).

These are run with k = 2, 4, 8 and 16 fixed blocks. k = 1 is the base mode itself (D1-RANDOM, D-32).

XMIN lets the WM choose k. It executes through the block the D-32 rule scores:

- **D-32-XMIN**: the D-32 pick; k is the pick's nearest imagined block, the block (1..16, earliest on ties) whose
  predicted latent is closest to the active goal. Blocks 1..k are executed and the rest of the chunk is dropped.
  With k = 16, the whole chunk runs.
- **D1-RANDOM-XMIN**: the single random sample, rolled out by the WM only to find its nearest block. The D-32 rule
  is applied to one candidate.
  - Unlike D1-RANDOM-X\<k\>, this mode calls the WM at every sample.

## Modes (`assignment/training/planning/variants.py`, `goal_actor.py`)

- **Same sample and pick as the base mode.** Selection is unchanged: D-32-X\<k\> and D-32-XMIN rank by the minimum
  over all 16 imagined blocks. D-32-END (the final-block rule) is not part of this test.
- **Execution.** After a sample, blocks 1..k of the pick are returned one per `step` call, then the next sample
  follows.
  - k is fixed per mode, or fixed per sample for XMIN.
  - A goal switch inside a chunk does not trigger an early sample.
- **Every block's frame is still observed and encoded.** It is used for:
  - the active-goal index;
  - the v3-FH actor's last three frames and last eight executed blocks;
  - the WM context (last three frames and the two blocks between them).

  So the next sample sees the same kind of history as in the base mode.
- **Unchanged for the other modes.** k = 1 for every existing mode. `step` now calls `_plan` for the sample and
  selection, and keeps the pick as a chunk.
  - The tests check that D1-RANDOM and D-32 still sample at every block and return the same blocks.
  - The other agent tests pass unchanged.
- **New trace fields.** Traces carry:
  - `planned`;
  - `chunk_block`;
  - `execute_blocks`: the chunk's k, which varies per sample for XMIN.

  `episode.json` carries `plans` (samples) next to `decisions` (executed blocks).
- **Tests.** `tests/test_distill_policy.py::ChunkExecutionTests` covers:
  - D-32-X4 executes blocks 0..3 of the WM pick, then samples again with the executed blocks as history and the
    right WM context;
  - D1-RANDOM-X16 runs whole chunks without the WM;
  - D-32-XMIN executes through the pick's nearest block (3, 8, 1, 1 blocks in turn);
  - D1-RANDOM-XMIN rolls out its single sample (1 candidate, 16 predictor steps per sample) and executes through
    its nearest block;
  - reset drops a chunk;
  - the base modes still sample every block.

  59/59 tests pass in `test_distill_policy` and `test_goal_actor` on the GRASP login node.

## Which joint pair is used (decided on 2026-12-04, before the intent arm's closed-loop result)

The user asked to run this on the better of the two joint arms once their comparison has a conclusion.

- **Rule.** The arm with the higher mean final boxes, pooled over its D1-RANDOM and D-32 episodes, is used. That is
  600 episodes per arm, the k = 1 points of the two families tested here. D-32-END is not used.
- **When the arms do not differ.** If the paired interval of intent1 − intent0 includes 0, the point estimate still
  decides. The comparison only picks the pair; it is not itself a claim that one arm is better.
- **Exact tie.** The control (`intent0-s0`) is used.
- **What "pair" means.** Each arm's `final/` actor and WM are used together, because the actor was trained on that
  encoder's latents.
- **Outcome (2026-12-04).** Pooled mean final boxes: control 2.518, intent 2.122 (600 episodes each). The control
  `final/` pair is used. Here the arms do differ: intent − control is about −0.4 boxes in every group, with
  intervals that exclude 0 ([`notes/v3/joint`](../joint/README.md#closed-loop-results-final-2026-12-04)).

## Plans and runs

```
python notes/v3/chunk/make_plans.py --joint notes/v3/joint/eval-plan-intent0-s0.json \
    notes/v3/joint/eval-plan-intent1-s0.json --out notes/v3/chunk
```

- **Three plans per arm.** All were generated on 2026-12-04 and copied byte-identical from the cluster.
  - The xmin plans were added later the same day, before any chunk result.
  - Regenerating then reproduced the random and wm32 plans byte for byte.

  | Plan | Groups | sha256 | Actor |
  |---|---|---|---|
  | `eval-plan-intent0-s0-random.json` | D1-RANDOM-X2/4/8/16 | `9873b5c0…` | control `final/` (`a00401f0…`) |
  | `eval-plan-intent0-s0-wm32.json` | D-32-X2/4/8/16 | `80a373b8…` | control `final/` (`a00401f0…`) |
  | `eval-plan-intent0-s0-xmin.json` | D1-RANDOM-XMIN, D-32-XMIN | `a7710efd…` | control `final/` (`a00401f0…`) |
  | `eval-plan-intent1-s0-random.json` | D1-RANDOM-X2/4/8/16 | `81617cdf…` | intent `final/` (`8d7a1f12…`) |
  | `eval-plan-intent1-s0-wm32.json` | D-32-X2/4/8/16 | `5aab24ab…` | intent `final/` (`8d7a1f12…`) |
  | `eval-plan-intent1-s0-xmin.json` | D1-RANDOM-XMIN, D-32-XMIN | `63fe6716…` | intent `final/` (`8d7a1f12…`) |
- **What each plan copies from the arm's joint plan.** The models and their sha256, the goals, the 100 val scenes,
  sample seeds 0/2/3, horizon 1795, 16 workers and 2 videos. Each plan also records the sha256 of its parent plan.
- **k = 1.** The arm's own D1-RANDOM and D-32 episodes from the joint run serve as k = 1. They come from the same
  pair, scenes, sample seeds and policy seeds; only the source snapshot differs, and the base-mode path is unchanged.
- **Workspace.** `/mnt/projects/ll/tianzizh/cis6280-v3-chunk-20261204-01`, a separate git-archive snapshot. The joint
  evaluations still running in `cis6280-v3-distill-20261201-01` require an unchanged source snapshot to resume, so
  the new code is kept out of that workspace.
- **Deployment smoke.** Slurm `1592506`: D1-RANDOM-X16, D-32-X4, D1-RANDOM-XMIN, D-32-XMIN and D-32 with the
  control `final/` pair, 100 control steps each. It replaces `1592463` (cancelled before it started), which had no
  XMIN groups.
  - **Result.** COMPLETED in 0:22 on 2026-12-04, exit 0, no traceback. Each mode ran one episode of 20 blocks:

    | Mode | Samples | Blocks executed per sample | Predictor calls |
    |---|---|---|---|
    | D1-RANDOM-X16 | 2 | 16, 16 (4 left at the horizon) | 0 |
    | D-32-X4 | 5 | 4 each | 80 |
    | D1-RANDOM-XMIN | 2 | 15, 16 | 32 |
    | D-32-XMIN | 2 | 16, 16 | 32 |
    | D-32 | 20 | 1 each | 320 |

    Each sample costs 16 predictor calls, so the counts match the samples.
  - **Watch in the full run.** Both D-32-XMIN samples in the smoke run executed all 16 blocks, as did one of the two
    D1-RANDOM-XMIN samples. Early in an episode the imagined distance to the goal may keep falling along the whole
    chunk. If that holds in most samples, XMIN behaves close to X16. The full run's distribution of
    `execute_blocks` will show it.
- **Submission order (the user's choice, 2026-12-04).** The chosen arm's three plans are submitted as soon as the
  arm is picked, without waiting for the smoke run, which was queued behind them. The new modes are unit-tested.
  A deployment error would stop a plan at its first episode, so little GPU time is at risk.
- **Runs (control `final/` pair, submitted 2026-12-04 14:07 from the chunk workspace).**

  | Slurm | Plan | Output |
  |---|---|---|
  | `1592679` | `eval-plan-intent0-s0-random.json` | `outputs/planning/v3/chunk-intent0-s0-random` |
  | `1592680` | `eval-plan-intent0-s0-wm32.json` | `outputs/planning/v3/chunk-intent0-s0-wm32` |
  | `1592681` | `eval-plan-intent0-s0-xmin.json` | `outputs/planning/v3/chunk-intent0-s0-xmin` |

  The sha256 of each plan on the cluster was checked against the table above before submission. k = 1 comes from
  `outputs/planning/v3/joint-intent0-s0` in `cis6280-v3-distill-20261201-01` (Slurm `1592255`).
- **Comparison.** `notes/v3/chunk/compare_chunks.py`:
  - per group: final, peak, success, samples, executed blocks per sample and actor/WM seconds per episode;
  - paired: \<base\>-X\<k\> − \<base\>, \<base\>-XMIN − \<base\>, and D-32-X\<k or MIN\> − D1-RANDOM-X\<k or
    MIN\>.

## Results (control `final/` pair, 2026-12-04)

- **Runs.** random `1592679` (0:36:33), wm32 `1592680` (1:04:52), xmin `1592681` (0:19:56). All COMPLETED, no
  traceback, 300 episodes per group.
- **Command.** Output: `outputs/planning/v3/chunk-compare-intent0-s0.json` in the chunk workspace.

  ```
  python notes/v3/chunk/compare_chunks.py \
      --k1 /mnt/projects/ll/tianzizh/cis6280-v3-distill-20261201-01/outputs/planning/v3/joint-intent0-s0 \
      --random outputs/planning/v3/chunk-intent0-s0-random --wm32 outputs/planning/v3/chunk-intent0-s0-wm32 \
      --xmin outputs/planning/v3/chunk-intent0-s0-xmin --out outputs/planning/v3/chunk-compare-intent0-s0.json
  ```
- **Compute column.** "Actor + WM s" is the summed decision time per episode, the planning compute; it does not
  include simulation or rendering.

| Group | Mean final boxes | Mean peak boxes | Success | Samples per episode | Blocks per sample | Actor + WM s per episode |
|---|---|---|---|---|---|---|
| D1-RANDOM (k = 1) | 2.547 | 3.023 | 0.307 | 339.2 | 1.00 | 58.5 |
| D1-RANDOM-X2 | 2.627 | 3.027 | 0.347 | 168.8 | 2.00 | 28.0 |
| D1-RANDOM-X4 | 2.403 | 2.897 | 0.307 | 85.1 | 3.99 | 15.3 |
| D1-RANDOM-X8 | 2.143 | 2.770 | 0.240 | 43.1 | 7.96 | 9.1 |
| D1-RANDOM-X16 | 2.010 | 2.467 | 0.203 | 22.2 | 15.59 | 6.4 |
| D1-RANDOM-XMIN | 2.127 | 2.623 | 0.240 | 43.0 | 7.98 | 15.6 |
| D-32 (k = 1) | 2.490 | 3.000 | 0.330 | 337.4 | 1.00 | 161.0 |
| D-32-X2 | 2.530 | 2.990 | 0.330 | 169.3 | 2.00 | 77.6 |
| D-32-X4 | 2.680 | 3.140 | 0.383 | 83.8 | 3.99 | 36.2 |
| D-32-X8 | 2.470 | 2.987 | 0.350 | 42.3 | 7.96 | 18.2 |
| D-32-X16 | 2.527 | 3.047 | 0.380 | 21.5 | 15.56 | 10.1 |
| D-32-XMIN | 2.547 | 3.110 | 0.357 | 42.9 | 7.81 | 18.4 |

X16 runs fewer than 16 blocks per sample on average because the last chunk is cut at the horizon.

Paired differences in mean final boxes (2,000 scene-bootstrap draws, 95% interval):

| k | D1-RANDOM-X\<k\> − D1-RANDOM | D-32-X\<k\> − D-32 | D-32-X\<k\> − D1-RANDOM-X\<k\> |
|---|---|---|---|
| 1 | — | — | −0.057 [−0.223, +0.107] |
| 2 | +0.080 [−0.093, +0.257] | +0.040 [−0.120, +0.200] | −0.097 [−0.287, +0.093] |
| 4 | −0.143 [−0.323, +0.033] | +0.190 [+0.017, +0.360] | +0.277 [+0.123, +0.427] |
| 8 | −0.403 [−0.573, −0.233] | −0.020 [−0.197, +0.170] | +0.327 [+0.140, +0.523] |
| 16 | −0.537 [−0.740, −0.327] | +0.037 [−0.203, +0.273] | +0.517 [+0.307, +0.713] |
| MIN | −0.420 [−0.623, −0.220] | +0.057 [−0.143, +0.273] | +0.420 [+0.223, +0.610] |

Extra paired comparisons, run after the table above, against the original D1-RANDOM (k = 1):

| Difference | Final boxes | Success |
|---|---|---|
| D-32-X4 − D1-RANDOM | +0.133 [−0.023, +0.283] | +0.077 [+0.017, +0.137] |
| D-32-X16 − D1-RANDOM | −0.020 [−0.227, +0.197] | +0.073 [−0.007, +0.153] |
| D-32-XMIN − D1-RANDOM | +0.000 [−0.183, +0.183] | +0.050 [−0.013, +0.113] |
| D-32-XMIN − D-32-X8 | +0.077 [−0.120, +0.273] | +0.007 [−0.067, +0.077] |
| D1-RANDOM-XMIN − D1-RANDOM-X8 | −0.017 [−0.217, +0.170] | +0.000 [−0.067, +0.070] |

How many blocks XMIN executed per sample (share of samples):

| Group | Samples | 1 block | 2–15 blocks | 16 blocks | Mean | Median | First sample of an episode: 16 blocks |
|---|---|---|---|---|---|---|---|
| D1-RANDOM-XMIN | 12,901 | 37% | 31% | 31% | 8.05 | 6 | 81% |
| D-32-XMIN | 12,876 | 42% | 21% | 36% | 7.89 | 3 | 87% |

### Reading

- **Without the WM, open-loop execution hurts beyond 2 blocks.**
  - X2 is no worse than k = 1, with half the actor compute.
  - From X4 on, final boxes fall steadily, to −0.537 at X16. The episodes reach fewer boxes: peak boxes fall by
    −0.557 at X16. X8 also loses more after its peak: peak-to-final loss +0.150 [+0.030, +0.263].
- **With the WM pick, executing longer chunks costs nothing.** D-32-X\<k\> stays at the D-32 level for every k up
  to 16.
- **So the WM ranking matters once a sample is committed for several blocks.** D-32 − D1-RANDOM is −0.06 at k = 1
  and −0.10 at k = 2, and grows to +0.28, +0.33 and +0.52 at k = 4, 8 and 16. A likely reading:
  - When the planner replans every block, a bad sample is replaced at the next block, so ranking adds nothing.
  - When a sample runs open loop for many blocks, filtering out bad samples is what keeps the closed loop at its
    k = 1 level.
- **D-32-X4 has the highest point estimate:** 2.680 final boxes, success 0.383.
  - Against D-32: +0.190 [+0.017, +0.360].
  - Against D1-RANDOM: +0.133 [−0.023, +0.283]; success +0.077 [+0.017, +0.137].

  The interval only just excludes 0, and it is one of 16 planned comparisons plus the extra ones above. It is a
  candidate to replicate, not an established gain.
- **Compute.** D-32-X16 matches D1-RANDOM in final boxes (−0.020 [−0.227, +0.197]) with 10.1 s of actor + WM time
  per episode. That is against 58.5 s for D1-RANDOM and 161 s for D-32.
- **XMIN behaves like X8, its fixed-length counterpart with the same mean length.**
  - It is bimodal: the WM's nearest block is mostly block 1 (37–42%) or block 16 (31–36%).
  - The first sample of an episode runs all 16 blocks in 81–87% of episodes, which is what the smoke run showed.
  - Against X8: D-32 +0.077 [−0.120, +0.273], D1-RANDOM −0.017 [−0.217, +0.170].

  So letting the WM choose the length did not beat a fixed length.
- **Scope.** Only the control `final/` pair, one training seed. Its WM has a 4.3× lower 16-block rollout error than
  the frozen smwm-c3. Whether long chunks are as safe with the frozen reference pair is not tested.
