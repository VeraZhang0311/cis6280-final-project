# Early stop: freeze the agent when the current frame says continuing will lose boxes

Status: **benchmark passed** (2026-12-06). On the benchmark (300 val scenes, sample seeds 0 2 3), the frozen rule
raises final boxes of control `final/` + D1-RANDOM by **+0.052 [+0.023, +0.084]** (2.380 → 2.432); peak falls by
0.036, success by 0.004. Count-dependent thresholds add nothing measurable (+0.003). The closed loop on held-out
training scenes gave +0.036 [+0.009, +0.063]. With the stop, this agent (2.43) is still below D-32-X4 (2.49). The same
procedure for D-32-X4 fails offline (held-out −0.015 [−0.039, +0.008]), so its benchmark run was not made.

## Idea (the user's, 2026-12-06)

Final boxes trail peak boxes by about 0.6 on the benchmark (D-32-XMIN: peak 3.03, final 2.40). The
[branch test](../wm-collapse/README.md#branch-ranking-test-does-imagination-rank-candidates-by-their-real-collapse) found
that most of these losses cannot be avoided by picking another candidate: 112 of the 180 drops of the planner's pick
come at decisions where all 32 candidates drop. The current frame, though, shows the risk well: an anchor-only
classifier on the real frame reaches AUC 0.93 for a drop within 16 decisions (0.87–0.90 before a release).

So the agent can stop: once a probe on the current frame says the tower is in danger, it sends no more actions for the
rest of the episode. The goal is a higher final count, with peak boxes about the same. **The criterion is final boxes.**

## What stopping does in this environment

- **Actions are increments on the joint targets** (`cube_pick/sharpa.py`: `targets += clip(a) * action_scale`). Zero
  actions hold the arm and hand where they are, including a box in the hand.
- **The benchmark count leaves out boxes the hand touches** (`tower()` in `data/signals.py`). A box held over the tower
  is not counted. A frozen hand holding the next box keeps the tower below at its count.
- **Success** needs 4 boxes for 10 control steps with no hand contact, and it ends the episode. Episodes that would
  succeed never reach a collapse after success.
- **When towers fall** ([official README](../official/README.md#why-final-boxes-fall-short-of-peak-boxes-d-32-xmin-replays-2026-12-05)):
  mostly 1–10 control steps after the top box is released; while the hand holds it the tower stands. A stop before
  the release can keep the tower; a stop after it cannot.

## The rule

At every decision (every 5 control steps) a scorer reads the agent's encoder latent of the current frame (control
`final/` WM encoder), the change from the previous decision's latent, and the time fraction. Once the score is above τ
for m decisions in a row, the agent is frozen for the rest of the episode. It never reads simulator state.

The user's version scores the collapse risk. A pure risk score ignores what continuing can still gain, so the screen
compares three scorers:

| Scorer | Target | Stops when |
|---|---|---|
| `gain` | regression of count_t − final (boxes continuing loses against stopping now) | expected loss > τ |
| `loss` | P(final < count_t) | probability > τ |
| `drop16` | P(persistent drop of `no_hand` within 16 decisions), the plain collapse probe | probability > τ |

`gain` is the textbook stopping rule: stop when the value of stopping (the current count) beats the expected final
of the base policy.

## Step 1: offline screen ([stop_screen.py](stop_screen.py))

- **Data.** The on-policy episodes of the [WM collapse diagnostic](../wm-collapse/README.md): control `final/` actor
  with D1-RANDOM, frames every decision, counts after every control step.
  - Training: `working-chunk-03..09`, sample seeds 0 and 1 (1,268 episodes).
  - Held out: `working-chunk-00..02`, sample seed 0 (259 episodes).
  - All are training-set scenes, none of the 300 benchmark val scenes.
- **Final count after a stop at decision t, without a simulator:**
  - optimistic: the count of the state at t (the tower stays as it is);
  - conservative: the minimum of that count and the counts of the next 10 control steps of the real episode. A
    collapse already under way is not stopped. A collapse the next release would cause is counted as well, so this
    underestimates a correct stop.
- **Selection, fixed before the held-out results.**
  - Two folds by scene over the training episodes. Each scorer is trained on one fold and the rule is applied to the
    other.
  - Grids: τ ∈ 0–2.0 for `gain`, 0.30–0.95 for the probabilities; m ∈ {1, 2}.
  - Chosen: the scorer, τ and m with the largest mean conservative final gain (ties: fewer stops).
  - The chosen scorer is retrained on all training episodes, frozen with its τ and m, and reported once on the
    held-out episodes. Every other rule's held-out numbers are listed for information only.
- **Go/no-go for step 2:** the chosen rule's held-out conservative final gain is above 0.

## Step 2: closed loop ([collect_stop.py](collect_stop.py), [compare.py](compare.py))

- The frozen rule wraps the agent (control `final/` actor, D1-RANDOM). Simulated stops replace the offline estimate.
- Scenes: `working-chunk-00..02` (259 held-out scenes), sample seeds 0, 1, 2, so 777 episodes per group. The base
  group is run fresh in a parallel job with the same code.
- **Primary, fixed before the run:** final boxes, stop − base, paired by scene and seed, scene bootstrap. Pass if the
  95% interval is above 0.
- Also reported: peak boxes, success, stops by box count, stops that helped or hurt, and whether each stopped episode
  matched its base episode up to the stop.
- A pass would justify a benchmark run (300 val scenes, sample seeds 0 2 3) of the same agent with and without the
  rule. τ is not retuned after the closed loop.

## Runs

| Slurm | Phase | State |
|---|---|---|
| `1594432` | screen smoke: 40 episodes per set, 100 training steps | failed after the selection: a key clash when writing the held-out details (`peak` twice); fixed |
| `1594433` | screen | cancelled (its dependency failed) |
| `1594434` | screen smoke | COMPLETED on `al-l40s-0`, no Traceback |
| `1594435` | screen: 1,268 training and 259 held-out episodes | COMPLETED 15:46–15:53 on `al-l40s-0`, no Traceback |
| `1594436` | loop smoke: 4 scenes, horizon 300, smoke scorer with τ forced to −100 | COMPLETED on `kd-l40-0`: all 4 episodes stopped at decision 1 (m = 2), stop records written |
| `1594437` | loop-stop: 777 episodes with the frozen rule | COMPLETED 15:53–16:55 on `al-l40s-0` (1:02:05), no Traceback |
| `1594438` | loop-base: the same 777 episodes without it | COMPLETED 15:53–16:58 on `kd-l40-0` (1:05:26), no Traceback |
| `1594440` | head check smoke (40 episodes) | COMPLETED on `kd-l40-0` |
| `1594441` | head check: loss curves, step budgets, calibration | COMPLETED 16:05–16:12 on `kd-l40-0`, no Traceback |

Frozen scorer: `outputs/planning/v3/early-stop/screen/scorer.pt`, sha256 `606ff3b9…`, `gain` with τ = 0.2, m = 2.

## Step 1 results (offline screen)

Base agent (control `final/` + D1-RANDOM): training episodes final 2.49, peak 2.97, success 0.29; held-out final 2.44,
peak 2.97, success 0.34.

**Headroom.** If every episode stopped at its best decision (an oracle), final would rise by:

| Set | Optimistic | Conservative |
|---|---|---|
| training | +0.36 | +0.19 |
| held out | +0.40 | +0.24 |

**Selection on the training folds** (best τ and m of each scorer, cross-fitted):

| Scorer | τ, m | Final (cons.) | Peak | Success | Stops | Helped / hurt |
|---|---|---|---|---|---|---|
| **`gain`** | **0.2, 2** | **+0.036** | −0.043 | −0.002 | 487 / 1,268 | 61 / 29 |
| `loss` | 0.4, 2 | +0.025 | −0.021 | −0.002 | 144 / 1,268 | |
| `drop16` | 0.75, 2 | +0.004 | 0.000 | 0.000 | 11 / 1,268 | |

- **The plain collapse probe barely helps.** `drop16` stops almost never at thresholds where it does no harm. A
  high collapse risk alone is not enough reason to stop: it also comes in states where continuing still gains
  more often than it loses.
- **`gain` wins**, the score that weighs the risk against what continuing can still add.

**Held-out result of the chosen rule (`gain`, τ = 0.2, m = 2), reported once:**

| | Difference [95% CI] |
|---|---|
| final (conservative = optimistic here) | **+0.081 [+0.035, +0.135]** |
| peak | −0.035 [−0.058, −0.015] |
| success | −0.004 [−0.012, 0.000] |

- 78 of 259 episodes stop, at decisions 144–341 (control steps 720–1,705).
- 15 stops help, 3 hurt (one box each), 60 change nothing (the base episode ends with the count it had at the
  stop).
- The biggest gains are stops at 3 boxes: 7 episodes keep 3 where the base fell to 0–1.
- Peak falls in 9 episodes (6 of them 3 → 2); one base success is lost.
- Other τ on the held-out set, for information: 0.1 gives +0.089 (128 stops), 0.3 gives +0.077 (40 stops), 0.5
  gives +0.046 (11 stops, peak unchanged).

**Go/no-go: passed** (+0.081 > 0). Step 2 runs the frozen rule in the simulator.

### Is the `gain` head trained well? ([check_head.py](check_head.py), Slurm `1594441`)

The screen trained each head for a fixed 2,000 steps and logged no loss. This check was added afterwards at the
user's request. It changes nothing in the frozen scorer, and its training-side parts use the training folds only.

**Loss curves of the frozen recipe** (MSE, training loss = mean of the last 100 batches; validation = the other
fold):

| Step | 1 | 200 | 600 | 1,000 | 1,400 | 2,000 |
|---|---|---|---|---|---|---|
| fold 0: train / val | 2.74 / 2.46 | 0.91 / 0.86 | 0.85 / 0.82 | 0.83 / 0.81 | 0.81 / 0.80 | 0.80 / 0.80 |
| fold 1: train / val | 2.63 / 2.57 | 0.86 / 0.91 | 0.80 / 0.88 | 0.78 / 0.86 | 0.77 / 0.85 | 0.76 / 0.84 |

A constant prediction has MSE 1.67, so the out-of-fold R² is 0.51. The rest of the variance is mostly the
randomness of the future: from the same frame, the episode can still end at 4 boxes or at 1.

**Step budgets** (each a full cosine schedule; out-of-fold, rule τ = 0.2, m = 2):

| Steps | Train loss | Val loss | Final (cons.) | Peak | Stops |
|---|---|---|---|---|---|
| 250 | 0.869 | 0.881 | +0.020 | −0.022 | 383 |
| 500 | 0.835 | 0.850 | +0.027 | −0.024 | 410 |
| 1,000 | 0.807 | 0.830 | +0.033 | −0.037 | 476 |
| **2,000** | 0.780 | 0.818 | +0.030 | −0.047 | 485 |
| 4,000 | 0.744 | **0.813** | +0.024 | −0.076 | 578 |
| 8,000 | 0.672 | 0.826 | −0.014 | −0.166 | 744 |

- **Converged.** The validation loss flattens by 1,400–2,000 steps. 4,000 steps lowers it by only 0.005, and 8,000
  steps overfits (training 0.67, validation back up to 0.83).
- **2,000 is near the best budget for the rule.** The rule does best at 1,000–2,000 steps. Longer training makes
  the high predictions more extreme: more stops, more peak lost, less final gained.
- The 2,000-step row gives +0.030 here against +0.036 in the screen; the only difference is the random
  initialization, so differences of about 0.01 are noise.

**Calibration** (mean real gain per bin of predicted gain):

| Predicted gain | Out-of-fold (training): n / predicted / real | Frozen scorer, held out: n / predicted / real |
|---|---|---|
| ≤ −1 | 192,171 / −1.89 / −1.89 | 39,462 / −1.90 / −1.85 |
| −1 to −0.5 | 86,994 / −0.75 / −0.77 | 18,905 / −0.75 / −0.70 |
| −0.5 to −0.2 | 44,884 / −0.35 / −0.31 | 9,457 / −0.35 / −0.28 |
| −0.2 to 0 | 43,816 / −0.08 / −0.06 | 8,213 / −0.08 / −0.05 |
| 0 to 0.2 | 51,878 / 0.08 / 0.06 | 9,363 / 0.07 / 0.11 |
| **0.2 to 0.5** (where it stops) | 10,380 / 0.29 / **0.17** | 1,831 / 0.28 / **0.53** |
| 0.5 to 1 | 996 / 0.62 / 0.14 | 87 / 0.62 / 0.72 |

- Below 0 the head is well calibrated.
- Where the rule stops (above 0.2), the real gain is positive in both sets, so the sign is right where it matters.
  Its size is noisy: lower than predicted on the training folds (0.17 against 0.29), higher on the held-out set
  (0.53 against 0.28).
- Even there, only 15–30% of the decisions have a positive gain. Most stops change nothing, and a few save 2–3
  boxes.
- Held-out R² of the frozen scorer: 0.46 (MSE 1.00 against 1.88 for a constant).

## Step 2 results (closed loop)

777 pairs (259 held-out scenes × sample seeds 0, 1, 2), control `final/` + D1-RANDOM with and without the frozen
rule (`gain`, τ = 0.2, m = 2). Intervals: scene bootstrap, 2,000 draws. Evidence:
[loop-report.json](evidence/loop-report.json) (every stopped episode), the two runs' summaries and manifests, the
250 stop records in [loop-stop-stops.json](evidence/loop-stop-stops.json), and the job logs.

| Group | Final | Peak | Success |
|---|---|---|---|
| base | 2.506 | 2.945 | 0.327 |
| stop | **2.542** | 2.903 | 0.324 |
| **stop − base** | **+0.036 [+0.009, +0.063]** | −0.041 [−0.058, −0.026] | −0.003 [−0.006, 0.000] |

**Primary rule: passed.** The interval for final boxes is above 0.

**Checks.**
- **Freezing keeps the tower.** 247 of 250 stopped episodes end with exactly the count they had at the stop. The
  exceptions: one tower lost a box (2 → 1), one fell (3 → 1), and one gained a box (1 → 2, a box released just
  before the stop).
- **The runs match until the stop.** 247 of 250 stopped episodes have the same tower counts as their base episode
  at every decision up to the stop. 523 of 527 episodes without a stop end with the same final count as the base;
  the other 4 are run-to-run nondeterminism.

**Where the stops land** (count at the stop × final change against the base):

| Count at stop | Stops | Helped | Hurt | No change | Net boxes |
|---|---|---|---|---|---|
| 0 | 5 | 0 | 0 | 5 | 0 |
| 1 | 60 | 3 (+1) | 1 (−1) | 56 | +2 |
| 2 | 95 | 15 (+1) | 13 (−1) | 67 | +2 |
| 3 | 90 | 15 (5 × +1, 6 × +2, 4 × +3) | 1 (−1, a lost success) | 74 | +28 |
| all | 250 | 33 | 15 | 202 | +32 |

- **The gain comes from stops at 3 boxes.** 15 of those 90 episodes keep 3 boxes where the base later lost 1–3 of
  them; only one stop at 3 cost a success.
- **Stops at 2 boxes are a wash.** 15 keep 2 where the base fell to 1, but 13 stop where the base would have gone
  on to 3.
- **Most stops change nothing** (202 of 250). They come late (median control step 1,300 of 1,795), in episodes that
  make no more progress anyway.
- **Peak** falls in 33 episodes (25 of them 3 → 2): the stop comes before a box the base placed and later lost.
- **Per sample seed**, net boxes +17, +14 and +1 for seeds 0, 1, 2. Seed 0 alone gives +0.066, close to the offline
  +0.081 on the same episodes.

**Interpretation.**
- The user's idea works: stopping when the current frame says continuing will lose boxes raises final boxes. The
  gain is about 8% of this agent's 0.44 peak–final gap, and about a sixth of the conservative offline oracle
  (+0.24, seed 0).
- The rule is best at 3 boxes. A count-dependent threshold (stricter at 2 boxes) might do better, but it would be
  chosen after seeing these scenes and would need new scenes to test.
- The scorer was trained on this agent's episodes (D1-RANDOM). Another agent, such as D-32-X4, needs its own
  episodes and a retrained head.

## Step 3: count-dependent thresholds ([stop_screen_count.py](stop_screen_count.py), Slurm `1594457`)

The closed loop suggested stopping at 2 boxes was a wash (15 helped, 13 hurt). Choosing a stricter threshold there
from those episodes would tune on the test, so the user chose (2026-12-06) to select per-count thresholds on the
training folds and test them on the benchmark next to the uniform rule.

- **The count is read from the frame,** not from the simulator. The box count is simulator state; the agent only
  gets frames, and since v2 no planner here reads simulator counts, reward or success. A count probe (MLP on the
  same normalized latent, 5 classes, benchmark count with hand-touched boxes left out) picks the threshold group:
  at most 1 box, 2 boxes, at least 3. The stop score is still the frozen `gain` head; m stays 2.
- **Selection** (fixed before the run): the two training folds of step 1, every combination of τ ∈ {0.1, 0.2, 0.3,
  0.4, 0.5, 0.6, 0.8, 1.0, never} for the three groups (729), the largest mean conservative final gain.

| | Count probe accuracy | Group accuracy |
|---|---|---|
| out-of-fold (training) | 0.960 (4 boxes: 0.58) | 0.968 |
| held out | 0.962 (4 boxes: 0.58) | 0.973 |

| Rule (out-of-fold) | τ (≤1, 2, ≥3 boxes) | Final (cons.) | Peak | Stops | Helped / hurt |
|---|---|---|---|---|---|
| uniform | 0.2, 0.2, 0.2 | +0.039 | −0.039 | 471 | 60 / 24 |
| **chosen** | **0.6, 0.2, 0.2** | **+0.048** | −0.029 | 361 | 56 / 13 |

- **The training folds keep 0.2 at 2 boxes.** The guess from the closed loop (a stricter threshold at 2 boxes) is
  not supported. The change is at 0–1 boxes, where most stops change nothing: stops there fall from 131 to 24, and
  stops that hurt fall from 24 to 13 overall.
- The gain over the uniform rule is small (+0.009, about the run-to-run noise of 0.01 seen in the head check).
  The next nine combinations are within 0.002 of it.
- Held out, for information: count rule +0.073 [+0.027, +0.127] with 59 stops, uniform +0.081 with 78 stops.
- Frozen: `outputs/planning/v3/early-stop/screen-count/scorer.pt`, sha256 `c56041fb…`: the uniform scorer plus the
  count probe and `tau_by_count`.

## Step 4: the benchmark

300 val scenes, sample seeds 0 2 3, target count 4, horizon 1795, `summarize` of `planning/evaluate.py`: the
benchmark protocol of [notes/v3/official](../official/README.md). Three groups of the same agent (control `final/`
actor and WM, D1-RANDOM), 900 episodes each:

| Group | Early stop | Scorer sha256 |
|---|---|---|
| base | none | |
| uniform | `gain`, τ = 0.2 at every count, m = 2 (step 1) | `606ff3b9…` |
| count | `gain`, τ = 0.6 / 0.2 / 0.2 for ≤1 / 2 / ≥3 boxes read from the frame, m = 2 (step 3) | `c56041fb…` |

- **Primary (fixed before the run):** uniform − base in final boxes, paired by scene and sample seed, scene
  bootstrap. Secondary: count − base, count − uniform. Also peak, success, stops.
- **Code change.** [`planning/early_stop.py`](../../../assignment/training/planning/early_stop.py) holds `StopAgent`
  (the same rule as [collect_stop.py](collect_stop.py), plus the count groups). In `planning/evaluate.py`, a config
  key `"early_stop": <scorer>` wraps the agent; the report name gets `.stop-<dir>-<stem>`, each episode records its
  stop, and the report records the scorer's sha256. Scenes, seeds, horizon, target count and the metric are
  unchanged. [`scripts/evaluate_official.sbatch`](../../../scripts/evaluate_official.sbatch) takes `EARLY_STOP` and
  `EARLY_STOP_SHA256`.
- **Tests.** [`tests/test_early_stop.py`](../../../tests/test_early_stop.py): the latch after m steps, zero blocks, the
  inner agent no longer called, reset, the count groups, and the evaluator wiring and report tag. 68/68 pass with
  `test_evaluate_kinds`, `test_goal_actor` and `test_distill_policy` on the GRASP login node.
- **Workspace.** `/mnt/projects/ll/tianzizh/cis6280-v3-early-stop-20261206-01`, a snapshot of the working tree
  (tree `8ee79217`, LF line endings, `*.docx` left out) with `assets/sharpa` linked as in the official workspace.
  sha256: `evaluate.py` `8d2abe55…`, `early_stop.py` `276824d8…`, `evaluate_official.sbatch` `206e4661…`. The scorers
  are copied to `checkpoints/early-stop/{uniform,count}/scorer.pt` (same sha256).
- **Reports:** `outputs/planning/v3/early-stop-val300/final.actor.D1-RANDOM.default[.stop-<uniform|count>-scorer]
  .val-t4.wm-final-wm.scripted-val300-every80.seed100000-n300-h1795[.sample<s>].json`.

| Slurm | Group | State |
|---|---|---|
| `1594459`, `1594460`, `1594461` | base, uniform, count | failed in the smoke: the new workspace had no `assets/sharpa` link |
| `1594462` | base | failed in the smoke on `al-l40s-0` right after the link was added (the node still saw the old missing path) |
| `1594463` | uniform | COMPLETED 19:36–20:51 on `kd-l40-0` (1:15:32), smoke passed, no Traceback |
| `1594464` | count | COMPLETED 19:36–20:49 on `al-l40s-0` (1:13:21), smoke passed, no Traceback |
| `1594465` | base | COMPLETED 19:37–20:52 on `kd-l40-0` (1:15:58), smoke passed, no Traceback |

### Step 4 results

900 pairs (300 scenes × sample seeds 0, 2, 3). Intervals: scene bootstrap, 2,000 draws, a scene's seeds kept
together. Evidence: [val300-compare.json](evidence/val300-compare.json) ([compare_val300.py](compare_val300.py)), the
nine reports in [val300-reports.tar.gz](evidence/val300-reports.tar.gz) (sha256 `e1578fc1…`), and the job logs.

| Group | Success | Mean peak | Mean final | placed>=3 | >=4 |
|---|---|---|---|---|---|
| base | 0.278 | 2.922 | 2.380 | 0.687 | 0.363 |
| uniform | 0.273 | 2.887 | **2.432** | 0.661 | 0.357 |
| count | 0.274 | 2.892 | **2.436** | 0.662 | 0.358 |

| Difference | Final | Peak | Success |
|---|---|---|---|
| **uniform − base (primary)** | **+0.052 [+0.023, +0.084]** | −0.036 [−0.051, −0.022] | −0.004 [−0.011, 0.000] |
| count − base | +0.056 [+0.030, +0.087] | −0.030 [−0.044, −0.018] | −0.003 [−0.009, 0.000] |
| count − uniform | +0.003 [−0.006, +0.013] | +0.006 [+0.001, +0.011] | +0.001 [0.000, +0.003] |

Per sample seed, final base / uniform / count: seed 0 2.500 / 2.533 / 2.537, seed 2 2.433 / 2.487 / 2.493, seed 3
2.207 / 2.277 / 2.277. The gain is positive on every seed.

**Stops** (final change against the base episode):

| Group | Stopped | Helped | Hurt | Net boxes | Base successes lost | Unstopped with the base's final |
|---|---|---|---|---|---|---|
| uniform | 322 / 900 | 48 | 12 | +52 | 4 | 573 / 578 |
| count | 239 / 900 | 45 | 10 | +51 | 4 | 657 / 661 |

Count group by the count read at the stop: 2 boxes 137 stops (23 helped, 7 hurt, +18), at least 3 boxes 95 stops
(22 helped, 3 hurt, +33), 1 box 7 stops (no change). Median stop at control step 1,285 (uniform) and 1,260 (count).

**Decision: the primary passes.** The early stop raises the benchmark's final boxes by +0.052 [+0.023, +0.084] for
control `final/` + D1-RANDOM, at a cost of 0.036 peak boxes and 0.004 success.

- **It is larger than in the closed loop** (+0.036 on the held-out training scenes), and it holds on all three
  seeds.
- **Stops at 2 boxes help on the benchmark** (23 helped, 7 hurt), so the wash at 2 boxes in the closed loop (15 /
  13) was noise, as the training folds suggested.
- **The count rule adds nothing measurable** over the uniform one (+0.003 [−0.006, +0.013]). It stops less (239
  against 322), at the same net gain, and loses slightly less peak (+0.006).
- **Against the other benchmark agents** (unpaired, [notes/v3/official](../official/README.md)): this base agent
  is the weakest by final (2.380, against D-32-X4 2.493, reference D1-RANDOM 2.448, D-32-XMIN 2.402). With the stop
  it reaches 2.432–2.436, still below D-32-X4. To raise the best agent, the head needs D-32-X4's own episodes:
  its value function belongs to the policy it was trained on.
- Both stop groups lose 4 base successes each; success differences stay within −0.011 to 0.

## Step 5: the same rule for D-32-X4 (the user's request, 2026-12-06)

The `gain` head predicts what its own agent would still gain, so it cannot be reused for another agent. D-32-X4 has
the highest benchmark final (2.493), so it gets its own head, with the same procedure:

1. **Episodes:** D-32-X4 (control `final/` actor and WM) with `notes/v3/wm-collapse/collect.py`, on
   `working-chunk-03..09` with sample seeds 0 and 1 (training) and `working-chunk-00..02` with seed 0 (held out).
2. **Screen:** `stop_screen.py` unchanged: three scorers, the same grids, two training folds, the largest mean
   conservative final gain. Go/no-go: the chosen rule's held-out conservative gain is above 0. The count rule is
   not repeated (it added nothing for D1-RANDOM).
3. **Benchmark:** D-32-X4 with and without the frozen rule, 300 val scenes, sample seeds 0 2 3, both fresh in the
   early-stop workspace on L40S. Primary (fixed before the run): stop − base in final boxes, scene bootstrap.
   The closed-loop step is skipped: it checked that a frozen agent keeps its tower (247 of 250), which does not
   depend on the agent, and the benchmark is the test.

| Slurm | Phase | State |
|---|---|---|
| `1594482` | collect training, seed 0 (634 episodes) | COMPLETED 21:04–21:41 on `kd-l40-0`, no Traceback |
| `1594483` | collect training, seed 1 (634 episodes) | COMPLETED 21:05–21:40 on `al-l40s-0`, no Traceback |
| `1594484` | collect held out, seed 0 (259 episodes) | COMPLETED 21:40–21:54 on `al-l40s-0`, no Traceback |
| `1594485` | screen | COMPLETED 21:54–22:00 on `al-l40s-0`, no Traceback |

### Step 5 results

Evidence: [x4-screen-report.json](evidence/x4-screen-report.json) and the four job logs.

D-32-X4 episodes: training final 2.478, peak 3.045, success 0.327 (seed 0: 2.552, seed 1: 2.404); held out final
2.486, peak 3.035, success 0.344. The headroom is about the same as for D1-RANDOM: an oracle stop would add +0.19
(conservative) / +0.41 (optimistic) on the training episodes, +0.17 / +0.40 held out.

| Selection on the training folds | D1-RANDOM (step 1) | D-32-X4 |
|---|---|---|
| chosen rule | `gain`, τ 0.2, m 2 | `gain`, τ 0.2, m 2 |
| final (cons.) | +0.036 | **+0.013** |
| peak | −0.043 | −0.061 |
| stops; helped / hurt | 487; 61 / 29 | 463; 50 / 38 |
| best `loss` / `drop16` | +0.025 / +0.004 | +0.011 / +0.004 |

**Held out, the chosen rule (reported once): final −0.015 [−0.039, +0.008]** (optimistic −0.012), peak −0.050
[−0.081, −0.023], success −0.008. 62 of 259 episodes stop: 3 help (+1 each), 7 hurt (−1 each), 52 change nothing.
No stop saves 2–3 boxes, which is where the D1-RANDOM rule earned most of its gain.

**Decision: no-go.** The held-out gain is not above 0, so under the rule fixed in advance the D-32-X4 benchmark run
is not made. On the training folds the rule is already weak: every threshold stays within +0.013, and peak falls
more than final rises.

- **Same headroom, much less of it readable from the frame.** For D-32-X4 the collapses are as costly as for
  D1-RANDOM, but the head separates them from safe states much less well (helped / hurt 50 / 38 against 61 / 29).
- Possible reasons, not tested: D-32-X4's WM selection and its 4-block open-loop chunks change which states lead to
  collapses, so the states that look risky in a frame are not the ones that fall; and its value has more spread
  between seeds (2.55 against 2.40 on the same training scenes).
- So the benchmark keeps D-32-X4 without the stop as the agent with the highest final (2.493). The early stop helps
  D1-RANDOM (+0.052 on the benchmark, to 2.432) but not enough to pass it.
