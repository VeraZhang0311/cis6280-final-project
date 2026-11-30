# A4-32 simulator-oracle decomposition

Status: **completed.** Run 3 (Slurm `1576984`) ran on the lab's non-preemptible
`liu-compute` partition with one L40 on `ll-l40-0`. It finished all 180 episodes
(20 development scenes x sampler seeds 0/2/3 x three groups) with exit `0:0` after
13:20:57, with no preemption or restart. Generated report: [RESULTS.md](RESULTS.md).
Evidence: [summary.json](evidence/summary.json), [run.json](evidence/run.json), and the
[180-episode bundle](evidence/oracle-r3-evidence-180.tar.gz) (episode records, report and
job log; manifest in [bundle.json](evidence/bundle.json)). Runs 1 and 2 failed and are
superseded (see [Run history](#run-history) and [launch.json](launch.json)).

## Result

Both the WM and the latent score limit A4-32, at different stages. The WM mainly limits
how high the tower gets. The score mainly limits whether the tower is kept.

| Group | Mean peak | Mean final | Success | Peak->final loss | 4-box retention |
| --- | ---: | ---: | ---: | ---: | ---: |
| A4-32 | 2.867 | 2.133 | 14/60 | 0.733 | 14/20 |
| A4-32-ORACLE-LATENT | 3.483 | 2.600 | 28/60 | 0.883 | 28/38 |
| A4-32-ORACLE-TASK | 3.600 | 3.283 | 36/60 | 0.317 | 37/43 |

Paired differences, with 95% scene-bootstrap intervals:

| Comparison | Peak | Final | Success (pp) |
| --- | ---: | ---: | ---: |
| ORACLE-LATENT − A4-32 | +0.617 [+0.267, +1.017] | +0.467 [−0.083, +0.933] | +23.3 [+5.0, +38.3] |
| ORACLE-TASK − A4-32 | +0.733 [+0.433, +1.083] | +1.150 [+0.783, +1.550] | +36.7 [+18.3, +55.0] |
| ORACLE-TASK − ORACLE-LATENT | +0.117 [−0.067, +0.317] | +0.683 [+0.200, +1.183] | +13.3 [−5.0, +33.3] |

The fresh A4-32 control reproduces the historical aggregate exactly (2.867 / 2.133 / 14/60).

- **WM prediction and ranking.** ORACLE-LATENT keeps the A4-32 score but uses real
  latents. That alone raises peak by 0.62 and success by 23 pp, and neither interval
  includes zero. ORACLE-TASK is 0.733 boxes ahead of A4-32 on peak. ORACLE-LATENT covers
  0.617 of that gap (84%). Of the 36.7 pp success gap it covers 23.3 pp (64%).
  - In closed loop, the WM's pick matches the latent-oracle pick in 30% of decisions.
  - The mean normalized latent regret of the WM's pick is 0.57.
  - In 262 decisions (ORACLE-LATENT episodes), the WM passed over a candidate that
    reached official success inside its branch.
- **Score.** ORACLE-LATENT shows what the score does when predictions are correct.
  It loses more boxes after the peak (0.883) than A4-32 does (0.733).
  - 10 of the 38 ORACLE-LATENT episodes that reached four boxes did not succeed. Four
    of them ended with no boxes stacked.
  - Ranking the same branches by task outcome cuts the loss to 0.317. Final rises by
    0.68 [+0.20, +1.18], while peak rises by only 0.12 (interval includes zero).
  - The score takes the minimum distance over 16 imagined blocks. It rewards the
    closest approach to the active goal and ignores the branch's end state and the
    risk of dropping a box.
  - In ORACLE-LATENT episodes, the latent-oracle pick loses a box within 8 s in 2.5% of
    decisions. The task-oracle pick does so in 0.8%.
- **Actor proposals.** Ranked by outcome, the same 32 candidates reach 36/60 success
  and a mean final of 3.28.
  - Summed over its three seeds, ORACLE-TASK's final count beats A4-32 in 17 of 20
    scenes and loses in none.
  - The proposals are therefore not the first limit.
  - Candidates differ in task outcome in only 15–16% of decisions, and 24/60
    ORACLE-TASK episodes still fail. With an 8 s branch horizon and first-block
    execution, this residual cannot be assigned to one component.

Scope and caveats:
- These are development scenes, not a held-out estimate.
- The oracles are upper bounds for this actor, 32-candidate budget and 8 s horizon.
  They are not deployable.
- Episode-level gains are not monotone. Closed-loop trajectories diverge, so A4-32
  succeeded where ORACLE-LATENT failed in 7 of 60 pairs (21 the other way). ORACLE-TASK
  failed where ORACLE-LATENT succeeded in 10 pairs (18 the other way).
- Branch restore stayed deterministic. The largest realized first-block latent error
  was 0.0117. That is about 6x the smoke maximum, but still more than an order of
  magnitude below the WM's one-step error.
- There were no non-executable candidates or branch physics errors in 38,419 oracle
  decisions.

### Episode breakdown

From the 180 episode records ([analyze_episodes.py](analyze_episodes.py) on the bundle).
Cells show success, then mean final boxes.

| Group | Seed 0 | Seed 2 | Seed 3 |
| --- | ---: | ---: | ---: |
| A4-32 | 4/20, 2.35 | 3/20, 1.80 | 7/20, 2.25 |
| A4-32-ORACLE-LATENT | 11/20, 2.85 | 7/20, 2.10 | 10/20, 2.85 |
| A4-32-ORACLE-TASK | 11/20, 3.15 | 12/20, 3.25 | 13/20, 3.45 |

| Paired episodes (better / tie / worse) | Final boxes | Success | Scenes, summed final |
| --- | ---: | ---: | ---: |
| ORACLE-LATENT vs A4-32 | 26 / 17 / 17 | 21 / 32 / 7 | 13 / 2 / 5 |
| ORACLE-TASK vs A4-32 | 37 / 18 / 5 | 27 / 28 / 5 | 17 / 3 / 0 |
| ORACLE-TASK vs ORACLE-LATENT | 26 / 23 / 11 | 18 / 32 / 10 | 15 / 1 / 4 |

Each oracle episode took 1.57–1.60 h of wall time on average (max 2.11 h). The two
oracle groups used 93.4 and 95.1 oracle compute hours.

### Implication for the next training investment

Both rows of [Reading the result](#reading-the-result) apply.

1. **WM ranking.** This accounts for most of the peak and success gain. Candidates are
   ranking-aware WM finetuning, with anchor-grouped batches and a listwise loss on
   trajectory costs, or a WM ensemble. A5's on-policy finetuning lowered h=16 latent
   MSE but did not lower calibration regret on the actor's candidates (see
   [A5 results](../a5/RESULTS.md)). That suggests training on the candidate ranking
   directly, not on prediction error.
2. **Score.** This accounts for most of the retention gain. Options are a cost that
   includes the branch end state and drop risk, or a learned progress/retention cost.
   A new score can be screened against ORACLE-LATENT with this oracle (real latents, no
   training) before it is combined with the WM. Under the WM, ranking errors may hide
   its effect: the HOLD variants changed only the final-stage score and did not beat
   A4-32.

## Run history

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

### Tests and smoke

- Unit tests (run 3 source): `tests/test_oracle.py` (10 tests) plus the existing
  goal-actor, goal-policy and A5 suites, 60/60 passing on the GRASP runtime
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

Pre-run cost estimate: about 120 oracle worker-hours (8-10 h wall time) for the
matched 20 x 3-seed design. Actual cost in run 3: 188.5 oracle compute hours and
13:21 wall time with 16 workers on one L40. Oracle episodes ran longer than the
one-scene smoke suggested.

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
# from the repository copy of the evidence:
python notes/v2/oracle/analyze_episodes.py notes/v2/oracle/evidence/oracle-r3-evidence-180.tar.gz
```

Avoid the shared `batch` partition for the full oracle run: it is preemptible, and each
preemption discards all in-progress 1.7 h episodes (run 2 was preempted after 23 min).
The fresh same-job A4-32 control keeps the comparison matched on any node. The full job
resumes from atomically completed episodes when requeued. Results land in
`$W/outputs/planning/v2/oracle-r3/`. Superseded outputs: run 1 in
`$W/outputs/planning/v2/oracle/`, run 2 in `$W/outputs/planning/v2/oracle-r2/`.
