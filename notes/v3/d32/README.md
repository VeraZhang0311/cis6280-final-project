# v3 D-32 and the v3 branch log

Status: **complete. D-32 is not better than D1-RANDOM. At three or more boxes, its extra drops come from the
score, not from WM error.**

- Development closed loop: Slurm `1584836`, see Result 1.
- Branch log: fit `1584840` and heldout `1584841`, both completed (about 3 h 12 min each). See Results 2 and 3.
- Attribution: Slurm `1587265`. The output stays in the cluster workspace at `outputs/planning/v3/d32-attribution.json`.
- Tests passed: 107/107.
- The smoke (Slurm `1584753`) confirmed that D-32-BRANCH-LOG makes exactly the D-32 picks. Every logged pick is
  reproduced by the WM minimum over the logged distances.

See [launch.json](launch.json).

Self-imitation was stopped ([notes](../self-imitation/README.md)), so the step-1 v3 actor (`v3-distill-s0`,
sha256 `81f8818d...`) is kept. This folder is the first step of the WM ranking work
([proposal](../../v2/wm-rank/PROPOSAL.md)), moved from the v2 actor to the v3 actor.

## Modes

- **D-32.** The v3 actor draws 32 samples from Gaussian noise. The frozen WM ranks them with the A4-32 rule:
  the minimum imagined distance to the active goal over blocks 1..16, earliest tie. The first block of the pick
  is executed and becomes part of the actor's three-block history.
- **D-32-BRANCH-LOG.** Data collection, not a planner. It executes the unchanged D-32 pick. On the A4-32-BRANCH-LOG
  schedule (every third decision, and every decision with three or more stacked boxes), it also runs the same 32
  candidates for up to 16 blocks in a restored simulator. Each branched decision is saved to `branches.npz`:
  real per-block latents and distances, tower counts, WM predictions, actions and the WM context.

Both use [goal_actor.py](../../../assignment/training/planning/goal_actor.py) and
[evaluate_goal_actor.py](../../../assignment/training/planning/evaluate_goal_actor.py). The plans run with
[scripts/evaluate_v3_plan.sbatch](../../../scripts/evaluate_v3_plan.sbatch).

## Runs

1. **Closed loop on the development scenes** ([eval-plan.json](eval-plan.json)).
   - D-32 vs D1-RANDOM on the 20 v3 development scenes x sample seeds 0/2/3/4/5/6 (120 episodes each).
   - These are the scenes and seeds of the step-1 evaluation.
   - Primary: D-32 − D1-RANDOM in mean final boxes, by scene bootstrap.
2. **Branch log** ([branch-log-fit.json](branch-log-fit.json), [branch-log-heldout.json](branch-log-heldout.json)).
   - D-32-BRANCH-LOG and D1-RANDOM on the 64 train-split scenes of the v2 A4-32 branch log (32 fit, 32 heldout)
     x sample seeds 0/2.
   - The same scenes let the WM's ranking of v3 candidates be compared with its ranking of v2 candidates.
   - D1-RANDOM on the same scenes gives a second paired D-32 vs D1 comparison.
   - The fit and heldout parts are separate jobs.

## Result 1: development closed loop (Slurm `1584836`)

**D-32 is not better than the actor alone.** It reaches three boxes more often but keeps them less often.

| | D1-RANDOM | D-32 | D-32 − D1-RANDOM [95% scene bootstrap] |
|---|---|---|---|
| Final boxes | 2.525 | 2.358 | −0.167 [−0.458, +0.133] |
| Peak boxes | 2.900 | 2.950 | +0.050 [−0.125, +0.258] |
| Success | 41/120 | 32/120 | −7.5 pp [−20.0, +4.2] |
| Peak-to-final loss | 0.375 | 0.592 | |
| Decision time | 0.17 s | 0.44 s | |

- **Three boxes.** D-32 reached three or more boxes in 91 episodes and kept three in 48 (53%). D1-RANDOM reached
  three in 84 and kept three in 58 (69%).
- **Four boxes.** D-32 reached four in 38 episodes and kept 32. D1-RANDOM reached four in 46 and kept 41.
- **Same pattern as A4-32.** With the v2 actor, A4-32 also had a high peak and lost 0.74 boxes from peak to
  final. In the v2 branch log, the WM ranked worst at three boxes.
- **Reproducibility.** The D1-RANDOM rerun is identical to the step-1 run on all 120 episodes.

The branch log separates two possible causes:

- the WM's prediction error;
- the score itself (minimum distance over 16 blocks), even with true latents.

## Analysis plan: WM error or score?

[attribute_drop.py](attribute_drop.py) judges each logged decision's candidates by their real outcome at the
branch end. The outcomes are box drop, change in box count, and success. It compares four pick rules:

- **RANDOM:** the average over the candidates, which is what one actor sample gets.
- **TRUE-MIN:** the D-32 score on true latents, i.e. a perfect WM.
- **WM-MIN:** the actual D-32 pick.
- **TASK-BEST:** the best real outcome, as an upper bound.

From these:

- **Score effect** = TRUE-MIN − RANDOM.
- **WM-error effect** = WM-MIN − TRUE-MIN.

Both are reported by box count with scene-bootstrap intervals. The analysis also screens the other scores of the v2
screen on true and WM distances. It uses the screen's helpers.

Caveat: branches run 16 blocks open loop, while the planner executes one block and replans.

**Check on the v2 A4-32 branch log** (same 64 scenes; pooled fit + heldout, 18,360 decisions):

- **Ranking.** Agreement 0.336 and Spearman 0.641, which reproduces the v2 baseline.
- **Drops at three or more boxes:**

  | Rule | Drop rate per branch |
  |---|---|
  | RANDOM | 0.066 |
  | TRUE-MIN | 0.063 |
  | WM-MIN | 0.062 |
  | TASK-BEST | 0.017 |

  Neither the score nor the WM error moves the drop rate there. The score does not see drops, while the
  best candidate avoids most of them.
- **At two boxes:**
  - the score with true latents lowers drops by 0.008 [0.003, 0.012];
  - the WM error gives back 0.007 [0.003, 0.011].

## Result 2: closed loop on the branch-log scenes

- Episodes: D-32-BRANCH-LOG (the same picks as D-32) vs D1-RANDOM on the 64 branch-log scenes x seeds 0/2.
- Pairs: 128.
- Intervals: scene bootstrap.

| | D1-RANDOM | D-32 | D-32 − D1-RANDOM [95%] |
|---|---|---|---|
| Final boxes | 2.477 | 2.438 | −0.039 [−0.312, +0.266] |
| Peak boxes | 2.945 | 2.898 | −0.047 [−0.242, +0.164] |
| Success | 27.3% | 28.9% | +1.6 pp [−9.4, +13.3] |
| Peak-to-final loss | 0.469 | 0.461 | −0.008 [−0.172, +0.141] |

- Three boxes: D-32 kept 61 of 89; D1-RANDOM kept 59 of 93.
- Four boxes: D-32 kept 37 of 45; D1-RANDOM kept 35 of 43.
- The retention gap on the development scenes does not replicate here.
- On both scene sets, D-32 is no better than the actor alone, at 2.6x the decision time.

## Result 3: WM error or score?

**Data.**
- 19,008 v3 decisions (fit 9,609, heldout 9,399) on 64 scenes.
- 6,722 of them at three or more boxes, on 48 scenes.
- The WM minimum reproduces every logged pick in both parts.
- Numbers are pooled over fit and heldout. Intervals are 95% scene bootstrap.

**At three or more boxes:**

| Rule | Drop rate per branch | Utility (10 x success + end boxes) |
|---|---|---|
| RANDOM | 0.028 | 3.869 |
| TRUE-MIN (perfect WM) | 0.035 | 3.859 |
| WM-MIN (D-32) | 0.036 | 3.834 |
| TASK-BEST | 0.008 | 4.058 |

| Effect | Drop | Gain in boxes | Utility |
|---|---|---|---|
| Total, WM-MIN − RANDOM | +0.008 [−0.001, +0.018] | −0.011 [−0.024, −0.000] | −0.035 [−0.069, −0.002] |
| Score, TRUE-MIN − RANDOM | +0.008 [−0.001, +0.017] | −0.008 [−0.020, +0.001] | −0.010 [−0.034, +0.012] |
| WM error, WM-MIN − TRUE-MIN | +0.000 [−0.003, +0.004] | −0.003 [−0.009, +0.003] | −0.025 [−0.057, +0.003] |
| Headroom, TASK-BEST − RANDOM | −0.020 [−0.028, −0.012] | +0.045 [+0.034, +0.057] | +0.189 [+0.141, +0.243] |

- **Drops come from the score.** With true latents, the minimum-distance score already drops 0.8 pp more than a
  random candidate. WM error adds 0.0 pp.
- **No distance score sees drops.** None of the screened scores lowers the drop rate below RANDOM, on true or on WM
  distances. The lowest are `end` and `stay`, at +0.1 to +0.2 pp.
- **The best candidate drops much less.** The best of the 32 candidates drops 0.8% of the time.
- **The total utility loss is significant.** It is −0.035. Neither the score part nor the WM part is significant
  alone.

**Over all decisions:**
- WM error costs progress:
  - utility −0.012 [−0.022, −0.001];
  - gain −0.004 [−0.007, −0.001].
- The score with true latents changes utility by +0.000.
- At zero or one box, the score with true latents adds gain, +0.006 [+0.003, +0.011]. WM error gives back about
  half of it, −0.003 [−0.006, −0.000].
- The two-box drop reduction seen on fit alone, −0.004, did not replicate on heldout, +0.003. Pooled, it is −0.001
  [−0.004, +0.003].

**Ranking and headroom vs the v2 actor (same scenes):**

| | v3, all | v2, all | v3, 3+ | v2, 3+ |
|---|---|---|---|---|
| Top-1 agreement | 0.270 | 0.336 | 0.273 | 0.317 |
| Top-4 | 0.506 | 0.594 | 0.515 | 0.559 |
| Normalized regret | 0.831 | 0.569 | 0.841 | 0.663 |
| Spearman | 0.521 | 0.641 | 0.506 | 0.579 |
| Utility headroom | +0.087 | +0.183 | +0.189 | +0.450 |
| Drop headroom | −0.010 | −0.025 | −0.020 | −0.050 |

- The WM ranks v3 candidates worse than v2 candidates.
- The v3 candidates are better on average, so a perfect ranker has about half the room it had with v2.

**Answer.**
- The extra drops at three or more boxes are a problem of the score, not of the WM. The score rewards coming close
  to the goal at any block of the 16, and it has no term for whether the tower stays up.
- WM error is a separate, smaller cost to progress, mainly before the third box.
- A ranking-aware WM finetune could at most recover the WM-error part (about 0.012 utility per decision). It would
  not change drops unless the score changes too.
- The fit-only preliminary read (about 52 episodes) put a third of the drop increase on WM error. The full data
  does not support that.

Caveat: branches run 16 blocks open loop, while the planner replans every block.
