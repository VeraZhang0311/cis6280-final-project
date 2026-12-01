# Proposal: ranking-aware WM finetune for A4-32 (not started)

Status: **proposal only**, recorded 2026-12-01 after the [second drop-risk round](../drop-risk2/RESULTS.md).
Nothing below has been implemented or run, except the baseline measurement in the next section.

## Why

A4-32 ranks 32 actor candidates by the frozen WM's predicted closest approach to the active goal.
The ranking is poor, and a perfect ranking under the same score would help a lot.

**Baseline.** Measured by [wm_rank_baseline.py](wm_rank_baseline.py) on the score-screen branch log (`outputs/planning/v2/branch-log` in
`cis6280-v2-score-screen-20261130-01`). Each decision executes the same 32 candidates from one
restored state, so this is a counterfactual check. True cost = min over 16 blocks of the real
latent's squared distance to the active goal; blocks after a branch stops hold their last value.

| Split (decisions) | WM pick = true best | True best in WM top 4 | Normalized regret | Spearman | Latent MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| fit (9,144) | 0.328 | 0.581 | 0.586 | 0.634 | 0.00426 |
| heldout (9,216) | 0.344 | 0.606 | 0.553 | 0.648 | 0.00379 |

- **Where ranking is worst.** At three boxes down (heldout n = 2,862): agreement 0.316, regret
  0.655, Spearman 0.580. At four boxes (n = 37): Spearman 0.41. These are the states where boxes
  are lost.
- **What drives the errors.** Remove the cost error shared by all candidates of a decision. What
  is left is a candidate-specific error whose spread is 0.59x the true spread between candidates
  (heldout median). That is the part that reorders candidates.
- **Near-ties are common.** The true best-vs-second gap has a median of 0.15 std, so regret is a
  better measure than top-1 agreement.
- **Headroom.** In the [oracle run](../oracle/RESULTS.md), picking by the true latent cost
  (ORACLE-LATENT) gives, relative to A4-32 on seeds 0/2/3:
  - final boxes +0.467 [-0.083, +0.933];
  - peak boxes +0.617 [+0.267, +1.017];
  - success +23.3 pp [+5.0, +38.3].

## Why A5 did not help, and what changes

[A5](../a5/RESULTS.md) finetuned the same trainable WM parts with 16-step autoregressive latent MSE.
MSE fell (h16 0.00439 -> 0.00405), but calibration regret did not improve at any checkpoint, and the
56k WM lost 0.30 final boxes in closed loop. Two properties of that objective explain the gap:

1. **Random (anchor, candidate) pairs per batch.** A batch almost never holds several candidates
   of one anchor, so the loss never sees the between-candidate differences that decide the pick.
2. **MSE weights every latent dimension and block equally.** The planner only uses each
   candidate's closest-approach distance to the goal.

## Design

- **Frozen as in A5.** Encoder, projector, normalizers, actor, goals and planner score do not
  change. Train `action_encoder`, `predictor` and `pred_proj` (BatchNorm running statistics
  fixed). Only the WM file differs at deployment.
- **Data: no new simulator collection.**
  - Branch-log **fit** split: 9,144 decisions x 32 candidates x 16 blocks. Each candidate has real
    latents, normalized actions, WM context and past actions, plus goal latents and thresholds.
  - Optionally A5's train anchors: 5,000 x 16 candidates (`dataset/onpolicy-a5` in
    `cis6280-v2-a5-20261105`).
  - Selection uses the branch-log **heldout** split (9,216 decisions, 32 scenes disjoint from fit),
    plus A5's 500 x 32 calibration anchors, which use the same scenes.
- **Batches grouped by decision.** For example 8 decisions x 32 candidates = 256 trajectories,
  A5's batch size.
- **Loss:** `L = MSE + lambda_rank * L_rank + lambda_anchor * L_anchor`.
  - `L_rank`: listwise cross-entropy between softmax(-c_true / tau) and softmax(-c_hat / tau)
    over a decision's candidates. `c` is the soft-min over 16 blocks of the squared distance to the
    active goal, divided by that decision's true-cost std. This is the normalization the selection
    regret uses.
  - `L_anchor`: L2 to the original weights, or distillation of the original WM's predictions, to
    limit drift.
  - MSE stays so the model remains a dynamics model; h1/h4/h8/h16 MSE is tracked.
- **Pre-registered selection:** heldout normalized regret every 1,000 steps. Step 0 takes part;
  ties keep the earlier checkpoint.
- **Small sweep:** lambda_rank in {0 (A5 recipe on the new data, a control), 1, 10}, about 1.5-2 h
  on one L40 each.
- **Closed loop:** A4-32 with the selected WM vs A4-32, 20 development scenes x seeds
  0/2/3/4/5/6 (120 episodes per group, about 1 h).

## Order of work

1. **Offline evaluator.** Replays any WM on branch-log decisions.
   - Check that step 0 reproduces the logged `wm_distance` exactly.
   - Then score A5's 56k WM on the heldout split as an extra data point.
2. **Trainer:** grouped batches, ranking loss, anchor regularizer and unit tests.
3. **Three-run sweep,** then the closed-loop check of the selected WM.

## Risks

- **An offline gain may not transfer to closed loop.** The ranking loss optimizes the selection
  metric directly, so an offline gain is expected; the closed loop is the test.
- **State-distribution shift.** The branch log follows A4-32's own trajectories, and a new WM
  changes the visited states. A second round could collect a branch log with the new WM and
  finetune again.
- **Overfitting.** There are only 32 fit scenes; heldout scenes are disjoint.
- **Ranking loss can distort the dynamics.** The MSE term, the anchor regularizer and MSE
  tracking guard against this.
