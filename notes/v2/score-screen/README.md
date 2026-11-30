# A4-32 score screen with real branches

Status: **collection running** (Slurm `1580531`, see [launch.json](launch.json)). No screen
results yet.

## Why

The [oracle decomposition](../oracle/README.md) showed that the A4-32 score loses towers even
with perfect predictions. The score is the minimum over 16 blocks of the squared latent distance
to the active goal. With real latents (ORACLE-LATENT) it loses 0.88 boxes from peak to final.
Ranking the same candidates by task outcome loses only 0.32.

The integration batch had already tried end-state terms (T1, T2, T1-L4, H8/H12 and the Shafaa
endpoint scores) under the WM, and none beat A4-32. Those runs cannot separate two explanations:
the end-state idea is wrong, or the WM's least accurate long-horizon predictions drown it out.

This screen separates the two cheaply, without closed-loop runs. Every candidate score is judged
by the real outcome of the candidate it picks, once on true distances and once on the WM's
predicted distances.

## Data: `A4-32-BRANCH-LOG`

`A4-32-BRANCH-LOG` is a collection mode, not a planner. It executes the unchanged A4-32 pick at
every decision, so the visited states follow the deployed distribution. At scheduled decisions it
also runs the ORACLE branches for the same 32 candidates, using the same snapshot/restore,
stopping rules and success counter.

Branches are scheduled at every third decision, and at every decision once the real tower holds
three or more boxes; that retention phase is what the screen targets. Each branched decision adds
one row to the episode's `branches.npz`, with these fields:

- Per candidate:
  - official success and its step;
  - executed steps;
  - end and minimum tower counts;
  - whether it is executable;
  - any physics error.
- Per candidate and block:
  - real latent (float16);
  - true squared distance to the active goal;
  - tower count at the block end;
  - whether the hands are free;
  - minimum count within the block.
- WM side: predicted latents (float16) and the exact distances A4-32 ranked.
- Normalized candidate actions (float16), plus the WM context and past actions. These let a later
  WM-ranking finetune reuse the data.
- The episode's goal latents and switch thresholds.

Scenes come from the official train split, so the development scenes stay clean for closed-loop
checks. The plan uses 32 A5 WM-train scenes (every 4th) as the **fit** split and the 32 A5
calibration scenes as the **heldout** split, with sample seeds 0 and 2: 128 episodes in all.
Goals are A5's scripted train references, every 80 steps. Weights are chosen on fit and reported
on heldout.

## Screen

[`screen_scores.py`](screen_scores.py) works on decisions with at least two executable
candidates. It is kept outside `assignment/training` so it is not part of the collection's
source snapshot.

Each pick is judged against the best executable candidate. Utility is 10 x official success plus
the tower count at the branch end, the same ordering ORACLE-TASK uses. The script reports:

- mean regret;
- best-pick rate on informative decisions;
- drop rate (the pick's end count falls below the count at decision time);
- missed successes;
- each of these within strata of tower count at decision time;
- a scene-bootstrap interval of the regret difference to `min`.

Scores, lower is better. Distances are normalized by the active goal's reference gap. Blocks
after a branch stops for success or the horizon hold the last real value.

| Score | Definition |
| --- | --- |
| `min` | A4-32: closest approach over 16 blocks |
| `end`, `late4` | distance at block 16 / mean over blocks 13-16 |
| `stay` | `min_t max_{s>=t} d_s`: the best distance the branch reaches **and keeps** to the end |
| `min+w end`, `min+w late4` | closest approach plus a weighted end-state term |
| `min+w leave` | closest approach plus `w x` the largest distance gained after any block (penalizes reaching then leaving) |
| `t1`, `t2`, `t1-l4` | the integration-batch trajectory variants, computed with the planner's own `select_candidate` |

Sanity check: on WM distances, `min` must reproduce the logged A4-32 pick at every decision.

### Learned drop-risk probe (`--probe`)

The probe answers whether a lost box is visible in latent space at all, and if so whether it
survives the WM's prediction of that latent.

- **Model:** a two-layer MLP, class-balanced logistic loss.
- **Input:** a block's latent minus the active goal, and minus the decision-time latent.
- **Label:** the real tower count at the block end is below the count at the decision.
- **Training data:** blocks 4/8/12/16 of executable candidates on fit decisions that have at
  least one box, using real latents.
- **Heldout AUC** is reported at two levels, each on real latents and on the WM-predicted
  latents of the same blocks:
  - block level;
  - candidate level (drop by the branch end, risk = the maximum over the four blocks).
- **Scores added:**
  - `risk` alone;
  - `min + w x risk` for w in {0.25, 0.5, 1, 2, 4}, chosen on fit.

  On WM distances, these scores use the probe's risk on the WM-predicted latents. That is the
  version a deployed planner could run.

## Run

```bash
W=/mnt/projects/ll/tianzizh/cis6280-v2-score-screen-20261130-01
sbatch --account=liu-account --partition=liu-compute --qos=ll-med --gres=gpu:l40:1 \
  --cpus-per-task=20 --mem=64G --time=1-00:00:00 --open-mode=append \
  --export=ALL,TASK_ROOT=$W,OUT=outputs/planning/v2/branch-log \
  --output=$W/logs/branch-log-%j.log scripts/collect_branch_log.sbatch
# smoke: --export=ALL,TASK_ROOT=$W,SMOKE=1
python notes/v2/score-screen/screen_scores.py outputs/planning/v2/branch-log \
  --plan notes/v2/score-screen/plan.json --out outputs/planning/v2/score-screen
```

Smoke job `1580525` checks:
- the BRANCH-LOG trajectory equals A4-32's exactly (same picks, identical goal distances);
- realized first-block error is at most 0.0025;
- the stored arrays are consistent with each other.

Each branched decision costs about 10 s on one worker and 535 KB on disk.
