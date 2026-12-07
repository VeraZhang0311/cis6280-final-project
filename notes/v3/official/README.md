# Stage 5 benchmark: the control `final/` pair with D-32-X4 and D-32-XMIN, and the reference with D1-RANDOM

Status: **done** (2026-12-05). D-32-X4 (Slurm `1592721`), D-32-XMIN (`1593243`) and reference D1-RANDOM (`1593244`),
900 episodes each, no Traceback, smoke passed.

## Protocol

This is the course benchmark: the Stage 5 command in `assignment/training/README.md`, run with `--scenes 300
--sample-seeds 0 2 3`.

- **Fixed by the benchmark.** Scenes, seeds, horizon, target count and metric are not changed:
  - 300 val scenes from start seed 100000 (100035 … 103240);
  - sample seeds 0, 2, 3, so 900 episodes per agent;
  - target count 4, horizon 1795, resolution 128;
  - `summarize` in `planning/evaluate.py`.
- **Changed: how `evaluate.py` builds the agent.** This is allowed by the benchmark rules.
- **Modes.** Both were chosen from the 100-scene chunk results in [`notes/v3/chunk`](../chunk/README.md):
  - D-32-X4 has the highest point estimate there;
  - D-32-XMIN lets the WM choose how many blocks to execute.
- **Baseline (added 2026-12-04 at the user's request).** The frozen reference pair (v3-FH `best.pt` with smwm-c3,
  the reference of [`notes/v3/joint`](../joint/README.md)) with D1-RANDOM: the actor alone, one random sample per
  replan, no WM selection.

## Code change

- **`assignment/training/planning/evaluate.py`.** `--kind` now accepts every v3 D mode:
  - D1-RANDOM, D1-ZERO, D-32, D-32-END;
  - the chunk modes D1-RANDOM-X\<k\>, D-32-X\<k\>, D1-RANDOM-XMIN, D-32-XMIN.

  They are built as `GoalActorAgent(policy, 'cuda', mode=kind, world_model=...)`, the same way as the A modes, and
  reset with the scene's subgoals like `--kind goal`. Branch modes are left out, because they need a simulator
  oracle.
- **Tests.** `tests/test_evaluate_kinds.py` checks:
  - the kind list;
  - that the mode and WM are passed through, and the agent is rebuilt when the mode changes;
  - that an unknown kind is rejected.

  63/63 pass with `test_distill_policy` and `test_goal_actor` on the GRASP login node.
- **`scripts/evaluate_official.sbatch`.** It checks the sha256 of the actor, WM and goals, runs a 100-step smoke on
  one scene, then the benchmark command with 16 workers on one L40.

## Inputs

| Input | Path | sha256 |
|---|---|---|
| actor (control) | `cis6280-v3-distill-20261201-01/checkpoints/joint-intent0-s0/final/actor.pt` | `a00401f0…` |
| WM (control) | `cis6280-v3-distill-20261201-01/checkpoints/joint-intent0-s0/final/wm.pt` | `8309fdb1…` |
| actor (reference) | `cis6280-v3-distill-20261201-01/checkpoints/v3fh-s0/best.pt` | `7f579662…` |
| WM (reference) | `cis6280-final-project/checkpoints/jepa/smwm-c3/model.pt` | `26590118…` |
| goals | `cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz` | `806baf20…` |

- **Goals.** Downloaded on 2026-12-04, with the user's approval, from the Hugging Face dataset
  `YongYong/cis6280-stack-datasets-v2`: `goals/scripted-val300-every80/goals.npz` and `goals.json`.
  - The sha256 matches the Hub's LFS record.
  - 300 scenes; their first 100 seeds are the 100 scenes of `scripted-val100-every80` used in `notes/v3/joint`
    and `notes/v3/chunk`.
- **Workspace.** `/mnt/projects/ll/tianzizh/cis6280-v3-official-20261204-01`, a git-archive snapshot of the working
  tree (tree `6f3598e90af533fa61b69187d0e5ba6911d88c20`, `*.docx` excluded).
  - It has no `.git`, so the reports' `code` field is empty; the tree id above identifies the code.
  - Its `assignment/`, `scripts/` and `tests/` trees are identical to those of commit `4b3755d` on
    `tianzi/v3.0-distillation`, so the benchmark ran the code of that commit.
- **Reports.** One per sample seed, in `outputs/planning/v3/official-val300/`:
  - control: `final.actor.<kind>.default.val-t4.wm-final-wm.scripted-val300-every80.seed100000-n300-h1795[.sample<s>].json`;
  - reference: `v3fh-s0.best.D1-RANDOM.default.val-t4.wm-smwm-c3-model.scripted-val300-every80.seed100000-n300-h1795[.sample<s>].json`.

## Runs

```
sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 --cpus-per-task=20 \
  --open-mode=append -o logs/official-<kind>-%j.log \
  --export=ALL,TASK_ROOT=<workspace>,KIND=<kind>,POLICY=<actor.pt>,WM=<wm.pt>,GOALS=<goals.npz>,OUT=outputs/planning/v3/official-val300,POLICY_SHA256=...,WM_SHA256=...,GOALS_SHA256=... \
  scripts/evaluate_official.sbatch
```

| Slurm | Kind | State |
|---|---|---|
| `1592721` | D-32-X4 | COMPLETED 2026-12-04 17:36–18:27 on `ll-l40-0` (51 min); smoke passed, no Traceback |
| `1592722` | D-32-XMIN | cancelled while pending: Slurm estimated a start on 2026-12-09, all 24 L40s of `liu-compute` being allocated |
| `1593115` | D1-RANDOM, reference pair | cancelled while pending, as `1592722` |
| `1593243` | D-32-XMIN | COMPLETED 2026-12-04 23:46 – 2026-12-05 00:19 on `dj-l40-0` (33 min), not preempted; smoke passed, no Traceback |
| `1593244` | D1-RANDOM, reference pair | COMPLETED 2026-12-05 00:19–01:35 on `dj-l40-0` (75 min), not preempted; smoke passed, no Traceback |

- **Moved to `batch` (2026-12-04, the user's choice).** `1593243` and `1593244` have the same inputs, sha256 checks
  and benchmark arguments, and the same GPU type (L40). Only the scheduling flags differ:
  `--partition=batch --qos=normal --time=04:00:00 --requeue`.
  - On `batch`, `ll-med` jobs can preempt them. A preempted job is requeued and runs again from the start, because
    reports are written only when a sample seed is complete.

## Results

900 episodes per agent (300 scenes × sample seeds 0, 2, 3). "Peak" is `max_placed`, "final" is `final_count`;
success and `placed>=k` are from `summarize`. Intervals are 95% scene-bootstrap intervals (2,000 draws, the 3 seeds
of a scene kept together).

| Agent | Success | Mean peak | Mean final | placed>=1 | >=2 | >=3 | >=4 |
|---|---|---|---|---|---|---|---|
| control `final/` + D-32-X4 | 0.312 [0.276, 0.350] | **3.052** [2.971, 3.131] | **2.493** [2.400, 2.591] | 0.997 | 0.941 | 0.721 | 0.393 |
| control `final/` + D-32-XMIN | 0.314 [0.279, 0.349] | 3.027 [2.951, 3.098] | 2.402 [2.302, 2.497] | 0.994 | 0.941 | 0.692 | 0.399 |
| reference + D1-RANDOM | **0.318** [0.281, 0.354] | 2.953 [2.859, 3.047] | 2.448 [2.344, 2.550] | 0.952 | 0.901 | 0.697 | 0.403 |

Per sample seed (success / mean peak / mean final):

| Agent | Seed 0 | Seed 2 | Seed 3 |
|---|---|---|---|
| D-32-X4 | 0.303 / 3.070 / 2.467 | 0.330 / 3.053 / 2.520 | 0.303 / 3.033 / 2.493 |
| D-32-XMIN | 0.307 / 3.067 / 2.413 | 0.333 / 3.050 / 2.467 | 0.303 / 2.963 / 2.327 |
| reference D1-RANDOM | 0.323 / 2.947 / 2.437 | 0.323 / 2.930 / 2.427 | 0.307 / 2.983 / 2.480 |

Paired against the reference (same scene and sample seed, 900 pairs, scene bootstrap):

| Difference | Success | Mean peak | Mean final |
|---|---|---|---|
| D-32-X4 − reference | −0.006 [−0.046, +0.032] | +0.099 [+0.006, +0.190] | +0.046 [−0.064, +0.153] |
| D-32-XMIN − reference | −0.003 [−0.050, +0.042] | +0.073 [−0.029, +0.179] | −0.046 [−0.172, +0.078] |

First 100 scenes (the scenes of `notes/v3/joint` and `notes/v3/chunk`) and the other 200:

| Agent | First 100: success / peak / final | 100-scene run before | Other 200: success / peak / final |
|---|---|---|---|
| D-32-X4 | 0.373 / 3.137 / 2.653 | 0.383 / 3.140 / 2.680 (chunk) | 0.282 / 3.010 / 2.413 |
| D-32-XMIN | 0.360 / 3.113 / 2.550 | 0.357 / 3.110 / 2.547 (chunk) | 0.292 / 2.983 / 2.328 |
| reference D1-RANDOM | 0.337 / 2.977 / 2.523 | 0.337 / 2.977 / 2.523 (joint) | 0.308 / 2.942 / 2.410 |

- **The three agents tie on success.** 0.312, 0.314 and 0.318; both paired differences are under 0.01 with
  intervals of about ±0.04. Neither joint finetuning nor WM selection raises the benchmark success.
- **The control pair reaches more boxes.** D-32-X4 has +0.099 peak boxes over the reference, an interval that just
  excludes 0. Most of it is the first box: the reference places no box in 4.8% of episodes (placed>=1 0.952), the
  control pair in 0.3–0.6%. From the third box on, the three agents are level.
- **Final boxes do not follow.** The extra boxes are lost again: D-32-X4 is +0.046 final, XMIN −0.046, both intervals
  include 0.
- **The 100-scene numbers reproduce.** On the first 100 scenes, all three agents match their earlier 100-scene runs
  (the reference exactly). The other 200 scenes are harder for the control pair (success 0.28–0.29) than for the
  reference (0.31), which is why the 100-scene lead of D-32-X4 (0.383 vs 0.337) does not hold on 300 scenes.
- **Time per episode** (16 workers, one L40):

  | Agent | Node | Wall | Seconds per episode | Actor + WM s per episode |
  |---|---|---|---|---|
  | D-32-X4 | `ll-l40-0` | 51 min | 53.2 | 37.0 |
  | D-32-XMIN | `dj-l40-0` | 33 min | 33.2 | 19.0 |
  | reference D1-RANDOM | `dj-l40-0` | 75 min | 78.8 | 58.4 |

## Why final boxes fall short of peak boxes (D-32-XMIN replays, 2026-12-05)

The gap is not specific to XMIN: final is below peak by 0.56 (X4), 0.62 (XMIN) and 0.51 (reference) boxes. In
XMIN, 404 of 900 episodes end below their peak, none of them a success; 33 go from 4 boxes to 1, and only 24 have a
box on the ground.

- **Replays.** [`replay_drops.py`](replay_drops.py) reran 11 of these XMIN episodes (scene:sample seed
  100164:0 100436:0 100349:0 100976:0 101015:0 100087:0 100287:0 100195:0 100221:0 100038:0 100085:0) on an L40S
  (Slurm `1593747`, 1 min 49 s).
  - It records the tower count three ways each step: the benchmark rule; hand contact ignored; and also the goal
    zone ignored.
  - It writes a 384 px front/side video with the active subgoal and the counts.
  - Outputs: `outputs/planning/v3/official-val300-replay/D-32-XMIN` (workspace and local copy).
- **Not bit-identical.** None of the 11 replays repeats its official episode exactly (another GPU type; the WM pick
  is sensitive to small numeric differences). They are the same scenes, seeds and agent, and 9 of 11 again end below
  peak (100038 and 100976 succeed in the replay).
- **Main cause: the tower falls right after the last box is released** (6 of 9: 100087, 100195, 100221, 100287,
  100436, 101015).
  - The boxes are stacked with growing offsets and tilts. While the hand still holds the top box, the tower stands:
    `no_hand` is already 4.
  - Once the hand lets go, the top box slides off or the whole tower topples, 1–10 control steps (0.1–1 s) after
    release. Hand contact plays no part at the drop (no box is touched), and the zone-free count drops as much.
  - It happens with 1-block chunks (100087, 100195, 100436) as well as during long open-loop chunks (100287 released
    at block 13 of 16).
- **No recovery.** The subgoal index never goes back.
  - After the collapse, the active subgoal stays at the last one. In 100287 it even moves on from index 12 to 18 with
    one box standing.
  - The agent keeps replanning but never restacks: about 330 steps are left after a fourth-box collapse, and one
    box takes about 300–400 steps to stack.
- **Other cases.**
  - 100349 (peak 2 → 1): the placed box ends half on the box below and half on the table, so it no longer counts;
    the zone-free count is still 2.
  - 100164 (peak 1 → 0): a scoring artifact. The hand touches the only tower box in the last 4 steps, so the
    benchmark rule excludes it; the physical count is still 1.
- **Clips.** About 12 s before to 5 s after each drop, in real time, for 100087, 100195, 101015, 100287 and the last
  15 s of 100164: `<scene>-s0-clip-<first>-<last>.mp4` in the same folder.
