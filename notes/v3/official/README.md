# Stage 5 benchmark: the control `final/` pair with D-32-X4 and D-32-XMIN

Status: **submitted 2026-12-04** (Slurm `1592721` D-32-X4, `1592722` D-32-XMIN), pending.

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
| actor | `cis6280-v3-distill-20261201-01/checkpoints/joint-intent0-s0/final/actor.pt` | `a00401f0…` |
| WM | `cis6280-v3-distill-20261201-01/checkpoints/joint-intent0-s0/final/wm.pt` | `8309fdb1…` |
| goals | `cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz` | `806baf20…` |

- **Goals.** Downloaded on 2026-12-04, with the user's approval, from the Hugging Face dataset
  `YongYong/cis6280-stack-datasets-v2`: `goals/scripted-val300-every80/goals.npz` and `goals.json`.
  - The sha256 matches the Hub's LFS record.
  - 300 scenes; their first 100 seeds are the 100 scenes of `scripted-val100-every80` used in `notes/v3/joint`
    and `notes/v3/chunk`.
- **Workspace.** `/mnt/projects/ll/tianzizh/cis6280-v3-official-20261204-01`, a git-archive snapshot of the working
  tree (tree `6f3598e90af533fa61b69187d0e5ba6911d88c20`, `*.docx` excluded).
  - It has no `.git`, so the reports' `code` field is empty; the tree id above identifies the code.
- **Reports.** `outputs/planning/v3/official-val300/final.actor.<kind>.default.val-t4.wm-final-wm.scripted-val300-every80.seed100000-n300-h1795[.sample<s>].json`,
  one per sample seed.

## Runs

```
sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 --cpus-per-task=20 \
  --open-mode=append -o logs/official-<kind>-%j.log \
  --export=ALL,TASK_ROOT=<workspace>,KIND=<kind>,POLICY=<actor.pt>,WM=<wm.pt>,GOALS=<goals.npz>,OUT=outputs/planning/v3/official-val300,POLICY_SHA256=...,WM_SHA256=...,GOALS_SHA256=... \
  scripts/evaluate_official.sbatch
```

| Slurm | Kind | State |
|---|---|---|
| `1592721` | D-32-X4 | pending (time limit lowered to 4 h for backfill) |
| `1592722` | D-32-XMIN | pending (time limit lowered to 4 h for backfill) |
