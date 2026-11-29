# A4-32 simulator-oracle decomposition

Status: implemented, unit-tested and smoke-tested on GRASP. The full
20-scene x seeds 0/2/3 run (180 episodes) is queued on the lab's non-preemptible
`liu-compute` partition as Slurm `1576984` (run 3, output
`outputs/planning/v2/oracle-r3`). Run 1 failed on an oracle bug and run 2 on a resume
bug after preemption; see [launch.json](launch.json). There are no oracle task results yet.

### Run 2 (Slurm `1576623`): preempted, resume failed, superseded

Submitted November 29 to the shared `batch` partition. It ran 22:40 on `dj-l40-0` and
completed the 60 A4-32 episodes, then was PREEMPTED. `batch` jobs are requeued when the
node owner's partition, or an `ll-med` job on the `ll-l40` nodes, needs the GPU. On
restart, `validate_resume` rejected the run (`requires the same config`). The live manifest
holds `TRAJECTORY_SPECS` values as tuples, but `run.json` reads them back as lists, so the
check could never pass after any requeue. This was a pre-existing bug shared by all
evaluation runs. Fix: compare the JSON-normalized live manifest (regression check in
`test_resume_rejects_changed_checkpoint_configuration_or_source`). Checked against run 2's
`run.json`: raw config unequal, normalized config equal.

Run 3 uses `liu-compute` with QoS `ll-med`. That partition is not preempted by `batch`
or owner jobs, which matters because a single oracle episode takes 1.67 h and every
preemption discards all in-progress episodes. The log uses `--open-mode=append`, so a
requeue no longer overwrites it.

### Run 1 (Slurm `1575613`): failed, superseded

Submitted November 28 (batch partition, one L40 on `dj-l40-0`, 16 workers). The fresh
A4-32 control (60/60 episodes) matched the historical aggregate exactly (2.867 mean peak,
2.133 mean final, 14/60 success). After 25 `A4-32-ORACLE-LATENT` episodes the job
stopped after 5:04:51 with `RuntimeError: oracle_no_executable_candidate`.

Cause: `BranchOracle.evaluate` marked a candidate executable only if it simulated a
full first block (5 steps). When the real hold counter is already 6-9 (complete tower,
hands free), a hands-free branch reaches official success after 1-4 steps and stops
there. Those branches were marked non-executable and excluded from selection, even
though the real episode would end in success at the same step. When all 32 candidates
did this, selection raised. The 25 finished episodes had 4 affected decisions in 2
episodes, both of which still succeeded later. All 94 non-executable candidates in that
run were such early-success branches; there were no physics errors.

Fix: only a physics error before the first block ends now makes a candidate
non-executable (`failed_early`). Regression test:
`test_success_inside_the_first_block_is_executable_and_preferred`. Resume refuses a
changed source snapshot, so the next run starts all three groups from scratch in a new
output folder. The run-1 output stays in `outputs/planning/v2/oracle` as evidence and is not
used for results.

In run 1, completed oracle episodes averaged 1.67 h each (max 2.14 h, mean decision
17.1 s, p95 30.8 s, 23/25 full length). The estimate for run 2 is therefore about
13-14 h wall time with 16 workers.

- Unit tests (run 3 source): 60/60 on the GRASP runtime.

- Unit tests: `tests/test_oracle.py` (10 tests) plus the existing goal-actor,
  goal-policy and A5 suites, 60/60 passing on the GRASP runtime
  (torch 2.11.0+cu128, mujoco 3.15.0), CPU, single-threaded math.
- Smoke: Slurm job `1575534`, one L40 on `ll-l40-0`, scene `100038`, sample seed 0,
  100 control steps (20 decisions per group), all three groups. COMPLETED `0:0`
  in 6:22, with videos, step logs, `summary.json` and the report table.
  - An oracle decision with full 16-block branches for 32 candidates took
    about **10.3 s** on one worker (mean 8.4 s including shorter end-of-horizon
    branches). A full-length 1795-step episode is therefore roughly 1 hour per
    worker.
  - The realized first-block latent error was at most **0.0019** (squared
    distance), about 100x below the WM's one-step error, consistent with
    deterministic restore and batched-encoding round-off.
  - No branch errors or non-executable candidates occurred. No candidate changed
    the tower count within the first 10 s, so both oracle episodes made identical
    choices. The WM pick matched the latent oracle in 2/20 decisions, with mean
    normalized regret 1.25. These are early-approach decisions from one scene,
    not an estimate.

Estimated full cost: the 20-scene x seed-0 screen needs about 40 oracle
worker-hours (about 3-4 h wall time with 16 workers if they scale on one GPU);
the matched 20 x 3-seed design needs about 120 (about 8-10 h).

## Question

The training-track (A5 on-policy WM) and planning-track (member scoring
variants, HOLD) changes did not improve on A4-32. That leaves open which
component limits A4-32:

1. the WM's predictions/ranking of the actor's candidates,
2. the planner score itself (squared latent distance to the active goal), or
3. the actor's 32 proposals.

This experiment bounds (1) and (2) with the real simulator, using the same
locked 120k actor, original WM, official goals, goal switching, and
first-block execution as A4-32.

## Groups

| Group | Candidate ranking at every decision |
| --- | --- |
| `A4-32` | Fresh same-job control: frozen WM rollout, minimum over 16 imagined blocks of `||z_hat - g_active||^2`. |
| `A4-32-ORACLE-LATENT` | Same 32 candidates executed open loop in a restored simulator copy; real frame after each block encoded with the frozen encoder; the **A4-32 score with real latents**. |
| `A4-32-ORACLE-TASK` | Same branches ranked lexicographically by simulator outcome: official success inside the branch, then hands-free tower count at the branch end, then the ORACLE-LATENT cost. |

Every oracle decision still runs the WM rollout and logs its pick, so the
traces also measure closed-loop WM agreement and regret at states visited
by the oracle policy. Candidates come from the same policy RNG stream as A4-32
until trajectories diverge.

Each branch runs at most 16 blocks and stops where the real episode would
stop: at the episode horizon (1795 control steps), the simulator time limit,
official success (the `StackTaskEnv` 10-step hands-free hold counter, continued
from its real value), or a physics error. A candidate whose first block raises a
physics error is never selected. A candidate that reaches success inside its
first block remains selectable. Physics, controller targets, score history
and MuJoCo warning counters are restored after each decision with the same
`snapshot/restore` used by A5 collection, so the real episode continues from
an unchanged state. The next real observation is compared to the selected
branch's first-block latent (`oracle_realized_block1_error`) to check that the
restore is deterministic.

## Reading the result

| Outcome | Interpretation | Next training investment |
| --- | --- | --- |
| ORACLE-LATENT clearly above A4-32 | WM prediction/ranking is the bottleneck under the current score | Ranking-aware WM finetuning (anchor-grouped batches, listwise loss on trajectory costs), WM ensembles |
| ORACLE-LATENT close to A4-32, ORACLE-TASK clearly above | The latent goal-distance score is the bottleneck | Learned progress/reachability cost, or representation reshaping (INTACT-style goal-intent loss) |
| ORACLE-TASK close to A4-32 | The actor's proposals are the bottleneck | On-policy actor improvement (best-of-N distillation from real branches, DAgger-style recovery data) |

The oracles are upper bounds for this actor and candidate budget, not
deployable methods. ORACLE-TASK sees only 8 seconds ahead and only the
first block is executed, so it is not a global optimum. Decision time
includes simulator branches and is not comparable to A4-32.

## Logged evidence

Per decision (`steps.jsonl`): WM pick, both oracle picks, the WM's predicted
per-candidate minimum distance (`candidate_min_distance`), true per-candidate
minimum distance and nearest block, end/minimum tower counts, success and step,
executed steps, errors, the tower count before the decision, and whether the WM
pick or the selected candidate loses a box within the branch.

Per episode (`episode.json["oracle"]`) and per group (`summary.json`): pooled
WM/oracle agreement rates, the fraction of decisions where candidates differ in
task outcome, box-drop rates of the WM, latent-oracle, task-oracle and selected
picks, mean tower-count gap between the task pick and the WM pick, mean
normalized latent regret of the WM pick (the closed-loop analogue of the A5
calibration regret), non-executable candidates, branch errors, realized
first-block error, and oracle compute hours.

## Run

Code: `assignment/training/planning/oracle.py` (branches, selection, summaries),
hooks in `goal_actor.py` and `evaluate_goal_actor.py`, modes in `variants.py`,
tests in `tests/test_oracle.py`. Frozen screen plan: [plan.json](plan.json)
(20 development scenes x sampler seeds 0/2/3, three groups, 180 episodes).

```bash
W=/mnt/projects/ll/tianzizh/cis6280-v2-oracle-20261128-01
sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 \
  --export=ALL,TASK_ROOT=$W --output=$W/logs/smoke-%j.log scripts/smoke_oracle.sbatch
sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 \
  --cpus-per-task=20 --mem=64G --time=1-00:00:00 --open-mode=append \
  --export=ALL,TASK_ROOT=$W,OUT=outputs/planning/v2/oracle-r3 \
  --output=$W/logs/oracle-r3-%j.log scripts/evaluate_oracle.sbatch
python scripts/report_oracle.py outputs/planning/v2/oracle-r3
```

Avoid the shared `batch` partition for the full oracle run: it is preemptible, and each
preemption discards all in-progress 1.7 h episodes (run 2 was preempted after 23 min).
The fresh same-job A4-32 control keeps the comparison matched on any node. The full job
resumes from atomically completed episodes when requeued. Results land in
`$W/outputs/planning/v2/oracle-r3/`. Superseded outputs: run 1 in
`$W/outputs/planning/v2/oracle/`, run 2 in `$W/outputs/planning/v2/oracle-r2/`.
