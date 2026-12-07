# Can the world models imagine the tower falling?

Status: **done** (2026-12-05, Slurm `1593827`, 25 min). **No WM passes: none of them imagines the tower falling.**
The imagined count stays up where the real one falls, so the drop-risk route on imagined latents and actor training
in imagination are not supported by these WMs. The current real frame, however, already predicts most collapses.

**Follow-up** ([below](#follow-up-finetune-the-wms-on-on-policy-collapses)): after finetuning on 1,268 on-policy episodes,
ref-ft and control-ft do imagine collapses (pre-release AUC 0.88). They still fail the rule's last condition, because
imagination along the executed actions is no better than the current frame's risk.

**Branch ranking test** ([below](#branch-ranking-test-does-imagination-rank-candidates-by-their-real-collapse)): from one
state, the finetuned WMs rank candidates by their real collapse only weakly (within-decision AUC 0.64–0.65 against
0.91 on the real branches), so the rule does not justify a closed-loop risk run.

## Question

In the Stage 5 benchmark, final boxes trail peak boxes by 0.5–0.6 for every agent
([`notes/v3/official`](../official/README.md)). The replays there show why: the boxes are stacked with growing
offsets, and the tower falls within about 1 s of the last release.

Two routes were discussed: a drop-risk head on imagined latents, and actor training in imagination. Both need the
WM to imagine the collapse.

The WMs' recorded errors are small on teacher validation episodes. The 16-block error is 0.0209 (smwm-c3), 0.0049
(control `final/`) and 0.0101 (intent `final/`) of the latent variance. But those episodes are all clean
four-box successes, and the joint WMs were finetuned only on them. This diagnostic measures the WMs on the agent's
own episodes, where towers do fall.

## Data: on-policy episodes

[collect.py](collect.py) runs the agent like `planning/evaluate.py` and saves, per decision:

- the 128 px frame;
- the executed raw block;
- the tower counts of that state;
- the agent's trace.

It also saves the counts after every control step.

- **Agent.** The control `final/` actor with D1-RANDOM: one sample per decision, no WM selection. This avoids
  biasing the trajectories toward actions that one of the WMs liked.
- **Scenes.** Working scenes of the self-imitation pool: `working-chunk-00..02`, 259 scenes. Their goals are checked
  against the pool's sha256.
  - No benchmark scene and no protected scene is used.
- **Sample seed.** 0.
- **Counts.**
  - `count`: the benchmark rule.
  - `no_hand`: hand contact ignored, so a box held on the tower or touched by the hand still counts.
  - `stack`: the goal zone also ignored.
  - The labels use `no_hand`, so hand-touch artifacts are not counted as drops.

## Evaluation

[evaluate_wm.py](evaluate_wm.py) compares three WMs:

- `ref`: smwm-c3 `model.pt`;
- `control`: `joint-intent0-s0/final/wm.pt`;
- `intent`: `joint-intent1-s0/final/wm.pt`.

For each WM:

1. **Rollout error.** From every anchor with a full context, it rolls out 16 blocks under the blocks the agent
   actually executed, exactly like `GoalActorAgent._plan`. The error is relative to the WM's latent variance on
   these frames. It is reported for all anchors, anchors whose next 16 blocks contain a drop, anchors without one,
   and pre-release anchors.
2. **Count probe.** An MLP is trained on real latents of the train scenes (70%, split by a scene hash) to read
   `no_hand` (0–4).
3. **Drop detection on test scenes.**
   - A persistent drop: `no_hand` falls and stays below its previous value for 3 decisions.
   - Label `drop(t, K)`: a persistent drop within K = 4 or 16 decisions after anchor t.
   - Scores:
     - **imagined**: the largest fall of the probe's expected count along the imagined latents. This is what a
       planner's risk head could see.
     - **real future**: the same along the real latents. This is the upper bound for this probe.
     - **anchor only**: an MLP on the real anchor latent. It measures the risk of the state, not of the actions,
       so it cannot rank candidates.
   - AUC and recall at 10% false-positive rate, on all test anchors and on pre-release anchors. A pre-release
     anchor has a box released onto the tower within the next 4 decisions; these are the decisions that matter.

## Decision rule (fixed before the results)

A WM counts as imagining collapses well enough to continue on the drop-risk route only if all of these hold:

- real-future AUC ≥ 0.85 for `drop(t, 16)` on all test anchors (the latents show the count);
- imagined AUC ≥ 0.75 for `drop(t, 16)` on pre-release test anchors;
- imagined AUC ≥ anchor-only AUC + 0.05 on pre-release anchors (the imagined actions add information).

**Limitation.** Passing is necessary, not sufficient. This checks imagination along the executed actions only. A
planner must also rank different candidates from the same state, which needs simulator branches (as in
`notes/v2/score-screen`).

## Runs

| Slurm | Phase | Partition | State |
|---|---|---|---|
| `1593824` | smoke: 4 scenes, horizon 300, 50 probe steps | `batch`, L40S | failed in the evaluation: all 4 scenes fell in the train split (collection was fine, 4 episodes in 12 s) |
| `1593825` | full | `batch`, L40S | cancelled (its dependency failed) |
| `1593826` | smoke: 6 scenes (3 train, 3 test), horizon 300, 50 probe steps | `batch`, L40S | passed: no Traceback; no drops within 300 steps, so detection is empty |
| `1593827` | full: 259 scenes (84 test), then evaluation | `batch`, L40S, `--requeue` | COMPLETED 13:43–14:09 on `kd-l40-0`, no restart, no Traceback |

Workspace: `cis6280-v3-official-20261204-01`. Outputs: `outputs/planning/v3/wm-collapse/control-d1-random`.

## Results

Evidence: [report.json](evidence/report.json), [summary.json](evidence/summary.json) (per-episode outcomes),
[manifest.json](evidence/manifest.json), [log](evidence/wm-collapse-1593827.log). The 1.2 GB of episodes stay in
the workspace (`outputs/planning/v3/wm-collapse/control-d1-random/episodes`).

**Data.** 259 episodes of the control actor with D1-RANDOM:

- success 0.336, mean peak 2.97, mean final 2.44, so final trails peak as on the benchmark;
- 96 episodes end below their peak;
- 120 persistent drops in 98 episodes;
- test split: 84 episodes and 26,553 anchors (424 with a drop within 16 decisions); 946 of them are pre-release
  anchors (64 with a drop).

### Rollout error on the agent's own episodes (relative to the latent variance)

| WM | Teacher val, 16 blocks (joint notes) | On-policy, all: 1 / 4 / 16 blocks | Drop windows: 1 / 4 / 16 | No-drop windows, 16 | Pre-release, 16 |
|---|---|---|---|---|---|
| ref (smwm-c3) | 0.0209 | 0.0063 / 0.0119 / **0.0268** | 0.0107 / 0.0374 / 0.123 | 0.0246 | 0.0588 |
| control | 0.0049 | 0.0070 / 0.0167 / **0.0417** | 0.0133 / 0.0635 / 0.225 | 0.0377 | 0.0529 |
| intent | 0.0101 | 0.0173 / 0.0382 / **0.0834** | 0.0251 / 0.1000 / 0.357 | 0.0773 | 0.0904 |

- **The order flips on the agent's own episodes.** On teacher data, control is 4.3× better than ref. On-policy, it
  is 1.6× worse at 16 blocks, and intent is 3.1× worse. Ref is the only one finetuned on on-policy rollouts (Stage 4).
  The joint WMs were finetuned on clean teacher successes only.
- **Windows with a drop are 4.6–6× worse than the rest** at 16 blocks, for every WM.

### Can the imagined latents show the drop? (test scenes)

The count probe reads `no_hand` from real latents with 96% accuracy for all three WMs (balanced 0.96–0.97), so the
latents do carry the count.

| WM | Window | AUC: imagined / real future / anchor only | Recall at 10% FPR: imagined / real / anchor |
|---|---|---|---|
| ref | all, K=4 | 0.744 / 0.969 / 0.969 | 0.47 / 0.90 / 0.91 |
| ref | all, K=16 | 0.688 / 0.964 / 0.934 | 0.25 / 0.94 / 0.83 |
| ref | pre-release, K=16 | **0.749** / 0.987 / 0.901 | 0.34 / 0.94 / 0.66 |
| control | all, K=4 | 0.663 / 0.966 / 0.960 | 0.30 / 0.92 / 0.90 |
| control | all, K=16 | 0.736 / 0.960 / 0.931 | 0.33 / 0.87 / 0.85 |
| control | pre-release, K=16 | **0.700** / 0.981 / 0.872 | 0.38 / 0.92 / 0.61 |
| intent | all, K=4 | 0.583 / 0.957 / 0.965 | 0.22 / 0.87 / 0.91 |
| intent | all, K=16 | 0.703 / 0.954 / 0.936 | 0.24 / 0.88 / 0.84 |
| intent | pre-release, K=16 | **0.746** / 0.976 / 0.898 | 0.28 / 0.94 / 0.67 |

Mean fall of the probe's expected count within 16 blocks, on anchors that do lose a box:

| WM | Real future | Imagined |
|---|---|---|
| ref | 0.77 | 0.10 |
| control | 0.81 | 0.04 |
| intent | 0.82 | 0.01 |

### Decision (rule above)

| WM | Real-future AUC ≥ 0.85 | Imagined pre-release AUC ≥ 0.75 | Imagined ≥ anchor only + 0.05 | Pass |
|---|---|---|---|---|
| ref | 0.964 ✓ | 0.749 ✗ | −0.152 ✗ | no |
| control | 0.960 ✓ | 0.700 ✗ | −0.172 ✗ | no |
| intent | 0.954 ✓ | 0.746 ✗ | −0.152 ✗ | no |

- **The WMs imagine the tower standing.** When the real count falls by about 0.8 boxes within 16 blocks, the
  imagined count falls by 0.01–0.10. At a 10% false-positive rate, imagination catches 24–33% of the drops within 16
  blocks; the real future catches 87–94%.
- **The state already shows the risk.** The anchor-only classifier, which sees only the current real frame, reaches
  AUC 0.87–0.90 on pre-release anchors. A leaning, offset tower is visible before the release. Imagination adds
  nothing on top of it here: it scores 0.15–0.17 below.
- **Caveats.**
  - The pre-release subset has only 64 positive anchors from a few dozen drops, so its AUCs carry roughly ±0.05.
  - The probe was trained on real latents; some of the imagined gap may be distribution shift. The size of the
    count gap (0.8 against ≤ 0.1) makes that an unlikely full explanation.
  - D1-RANDOM trajectories only; the planners' picks were not tested.
- **What follows.**
  - Neither the risk head on imagined latents nor actor training in imagination is supported by the current WMs.
  - Imagination could only help after finetuning a WM on on-policy data with collapses, then rerunning this
    diagnostic. Ref, the only on-policy-finetuned WM, is also the most accurate on-policy.
  - A risk signal from the real frame works without a WM. It could gate the release, or serve as a reward or critic
    for actor training on real rollouts.

## Follow-up: finetune the WMs on on-policy collapses

Status: **done** (2026-12-05, Slurm `1593835`–`1593844`, about 2.5 h). **Finetuning made the WMs imagine collapses (pre-release imagined AUC 0.66–0.72 → 0.88), but neither passes the rule:** on the executed trajectories, imagination is still no better than the risk read from the current real frame.

The diagnostic left one open route for imagination: the WMs never saw a collapse during training. Ref is the only WM
finetuned on on-policy data, and it is also the most accurate on-policy. This follow-up finetunes ref and control
on the agent's own episodes, which contain collapses, and reruns the same diagnostic.

### Data

- [collect.py](collect.py), with the same agent: the control `final/` actor with D1-RANDOM.
- Scenes: `working-chunk-03..09`, 634 scenes. `working-chunk-00..02` are excluded, so all 259 diagnostic episodes
  stay held out.
- Sample seeds 0 and 1, so 1,268 episodes, collected in two jobs into `control-d1-random-train-s0` and `-s1`.

### Training

[finetune_wm.py](finetune_wm.py) follows Stage 4 (`training/finetune_onpolicy.py`):

- **Trainable:** only `predictor.`, `pred_proj.` and `action_encoder.`. BatchNorm stays in eval mode. The encoder is
  frozen, so the actors and the subgoal latents stay compatible.
- **Loss:** the 16-block open-loop rollout MSE, backpropagated through all steps.
- **Optimizer:** AdamW (lr 1e-4, weight decay 1e-3), 1k warmup steps, cosine schedule, batch 256, 20k steps.
- **Anchors:** every decision with a full context in the executed trajectories, set up like the planner's
  imagination:
  - 3 context frames;
  - the 2 executed blocks between them;
  - the next 16 executed blocks;
  - targets: the real latents of the next 16 frames.
- **Oversampling:** anchors with a persistent `no_hand` drop within the next 16 decisions are about 2% of anchors.
  They make up 25% of each batch.
- **Validation:** 10% of the training scenes, chosen by a separate hash (`wm-collapse-ft-val/<scene>`), are left out
  of training.
  - The validation objective uses the training mixture: 0.75 × the all-anchor error + 0.25 × the drop-window error,
    each averaged over the 16 blocks.
  - `model.pt` keeps the best objective; step 0 counts, so the original can win.

Two WMs are finetuned:

- `ref-ft`, from smwm-c3 `model.pt`;
- `control-ft`, from `joint-intent0-s0/final/wm.pt`.

### Evaluation and decision rule (fixed before the results)

- `evaluate_wm.py` reruns on the held-out diagnostic episodes with all four WMs: `ref`, `control`, `ref-ft` and
  `control-ft`.
- A finetuned WM passes if it meets the **same three conditions** as above, on the same test anchors:
  - real-future AUC ≥ 0.85 for `drop(t, 16)`, all anchors;
  - imagined pre-release K16 AUC ≥ 0.75;
  - imagined ≥ anchor-only + 0.05 on pre-release anchors.
- **Sanity check:** its 16-block rollout error on the held-out on-policy episodes, all anchors, must not be worse
  than its original's. Otherwise the finetune failed, whatever the AUCs say.
- **Pass:** go on with a drop-risk head on imagined latents. Before any benchmark run, it must first show that it
  ranks candidates from the same state, using simulator branches (the limitation above).
- **Fail:** drop imagination. Go on with a risk signal from the real frame.

### Runs

| Slurm | Phase | Partition | State |
|---|---|---|---|
| `1593835` | collect, sample seed 0, 634 scenes → `control-d1-random-train-s0` | `batch`, L40S, `--requeue` | COMPLETED in 54 min: success 0.300, peak 2.99, final 2.49, 223 episodes below peak |
| `1593836` | collect, sample seed 1, 634 scenes → `control-d1-random-train-s1` | `batch`, L40S, `--requeue` | COMPLETED in 54 min: success 0.289, peak 2.95, final 2.49, 219 episodes below peak |
| `1593837` | finetune smoke: ref, the first 80 episodes of seed 0, 400 steps (checkpoint thrown away) | `batch`, L40S | passed: no Traceback. Step-0 validation error matches the diagnostic's ref figures (16 blocks: 0.026 all, 0.115 drop windows); 0.21 s per step |
| `1593842` | finetune `ref-ft` → `checkpoints/wm-collapse/ref-ft` | `batch`, L40S, `--requeue` | COMPLETED 15:15–16:18 on `kd-l40-0`, no Traceback; best objective at step 17,000 (`model.pt` sha256 `3b8d425f…`) |
| `1593843` | finetune `control-ft` → `checkpoints/wm-collapse/control-ft` | `batch`, L40S, `--requeue` | COMPLETED 15:15–16:18 on `kd-l40-0`, no Traceback; best objective at step 9,000 (`model.pt` sha256 `e938211e…`) |
| `1593844` | diagnostic with ref, control, ref-ft, control-ft → `control-d1-random/report-ft.json` | `batch`, L40S, `--requeue` | COMPLETED 16:18–16:21 on `kd-l40-0`, no Traceback |

Workspace: `cis6280-v3-official-20261204-01`. Checkpoints: `checkpoints/wm-collapse/{ref,control}-ft/model.pt`. The
action statistics in their `info` are unchanged, so the actors load them as before.

### Results

Evidence:

- [report-ft.json](evidence/report-ft.json) and the [diagnostic log](evidence/wm-collapse-ft-eval-1593844.log);
- training logs: [ref-ft](evidence/ref-ft-train-log.jsonl), [control-ft](evidence/control-ft-train-log.jsonl), and
  the Slurm logs `wm-collapse-ft-{ref,control,smoke}-*.log`;
- training data: `train-s{0,1}-summary.json` and `train-s{0,1}-manifest.json`.

**Training data.**

- 1,268 episodes: success 0.29–0.30, peak 2.95–2.99, final 2.49, so the same gap as the benchmark.
- Training split: 1,148 episodes, 474 persistent drops, 369,444 anchors, 7,189 of them in drop windows.
- Validation split: 120 episodes, 45 drops, 38,865 anchors, 718 in drop windows.

**Validation during training** (16-block error relative to the latent variance, all / drop windows):

| WM | Step 0 | Step 1,000 | Saved checkpoint |
|---|---|---|---|
| ref-ft | 0.026 / 0.129 | 0.019 / 0.047 | step 17,000: 0.012 / 0.036 |
| control-ft | 0.038 / 0.239 | 0.022 / 0.056 | step 9,000: 0.015 / 0.046 |

Most of the gain comes in the first 1,000 steps. For control-ft, the drop-window error rose again after step 9,000
(to 0.061 at the end) while the all-anchor error kept falling, so the selection rule kept step 9,000.

**Train against validation** (mean over the 16 blocks, relative to the latent variance; from the training logs):

- **Exposure.** 20k steps × 256 = 5.12M samples. That is about 10 passes over the 369k training anchors, and
  about 178 passes over each of the 7,189 drop-window anchors. Those windows come from only 474 collapses.
- **Drop windows overfit.**
  - Training error keeps falling, to 0.008.
  - Validation error is flat from about step 3,000 (ref-ft, 0.023–0.028) or rises (control-ft, 0.027 → 0.036).
  - At the end, validation is 3.2× (ref-ft) and 4.3× (control-ft) the training error.
  - More steps on these data will not help drop windows; more collapses would.
- **All anchors do not overfit.**
  - At the end, training is 0.0081 and validation 0.0087 (ref-ft) / 0.0098 (control-ft).
  - Validation was still falling slowly when the cosine schedule reached zero: −16% / −11% from step 10k to 20k.
- **The one-block error barely moves** (0.0059 → 0.0047 for ref). It sets a floor that longer training cannot
  remove.

#### Held-out diagnostic (`working-chunk-00..02`, the same 259 episodes and 84 test scenes)

Rollout error, relative to the latent variance:

| WM | All: 1 / 4 / 16 blocks | Drop windows: 1 / 4 / 16 | Pre-release, 16 |
|---|---|---|---|
| ref | 0.0063 / 0.0119 / 0.0268 | 0.0107 / 0.0374 / 0.123 | 0.0588 |
| ref-ft | 0.0050 / 0.0078 / **0.0128** | 0.0079 / 0.0208 / **0.0505** | 0.0231 |
| control | 0.0070 / 0.0167 / 0.0417 | 0.0133 / 0.0635 / 0.225 | 0.0529 |
| control-ft | 0.0055 / 0.0091 / **0.0158** | 0.0086 / 0.0239 / **0.0568** | 0.0308 |

Finetuning at least halves the all-anchor 16-block error and divides the drop-window error by 2.4 (ref) and 4 (control).

Drop detection on the test scenes. The originals were re-evaluated in the same run:

| WM | Window | AUC: imagined / real future / anchor only | Recall at 10% FPR: imagined / real / anchor |
|---|---|---|---|
| ref | all, K=16 | 0.675 / 0.964 / 0.931 | 0.29 / 0.94 / 0.83 |
| ref | pre-release, K=4 | 0.660 / 0.972 / 0.845 | 0.27 / 0.90 / 0.59 |
| ref | pre-release, K=16 | 0.724 / 0.984 / 0.892 | 0.31 / 0.94 / 0.67 |
| ref-ft | all, K=4 | 0.859 / 0.972 / 0.968 | 0.73 / 0.92 / 0.91 |
| ref-ft | all, K=16 | **0.906** / 0.966 / 0.934 | 0.77 / 0.94 / 0.83 |
| ref-ft | pre-release, K=4 | 0.800 / 0.978 / 0.847 | 0.63 / 0.90 / 0.56 |
| ref-ft | pre-release, K=16 | **0.877** / 0.987 / 0.902 | 0.66 / 0.94 / 0.73 |
| control | all, K=16 | 0.717 / 0.965 / 0.931 | 0.26 / 0.89 / 0.84 |
| control | pre-release, K=4 | 0.579 / 0.976 / 0.830 | 0.12 / 0.90 / 0.54 |
| control | pre-release, K=16 | 0.658 / 0.981 / 0.874 | 0.27 / 0.92 / 0.55 |
| control-ft | all, K=4 | 0.861 / 0.971 / 0.964 | 0.69 / 0.92 / 0.91 |
| control-ft | all, K=16 | **0.878** / 0.964 / 0.932 | 0.68 / 0.91 / 0.85 |
| control-ft | pre-release, K=4 | 0.785 / 0.975 / 0.824 | 0.54 / 0.93 / 0.49 |
| control-ft | pre-release, K=16 | **0.879** / 0.982 / 0.876 | 0.73 / 0.92 / 0.55 |

Mean fall of the probe's expected count within 16 blocks:

| WM | Drop anchors: real / imagined | No-drop anchors: real / imagined |
|---|---|---|
| ref | 0.78 / 0.09 | 0.04 / 0.06 |
| ref-ft | 0.77 / **0.40** | 0.04 / 0.04 |
| control | 0.81 / 0.02 | 0.04 / 0.01 |
| control-ft | 0.80 / **0.53** | 0.04 / 0.05 |

**Run-to-run noise.** The originals' pre-release K16 imagined AUC was 0.749 and 0.700 in the first run, against 0.724
and 0.658 here. The only differences are the random probe initializations. Differences below about 0.04 on this
subset are noise.

#### Decision (rule fixed before the results)

| WM | Real-future AUC ≥ 0.85 | Imagined pre-release AUC ≥ 0.75 | Imagined ≥ anchor only + 0.05 | 16-block error ≤ original | Pass |
|---|---|---|---|---|---|
| ref-ft | 0.966 ✓ | 0.877 ✓ | −0.024 ✗ | 0.0128 ≤ 0.0268 ✓ | no |
| control-ft | 0.964 ✓ | 0.879 ✓ | +0.003 ✗ | 0.0158 ≤ 0.0417 ✓ | no |

- **The finetune works.**
  - The WMs now imagine most collapses: pre-release K16 AUC rises from 0.66–0.72 to 0.88, and recall at 10% FPR
    from 0.27–0.31 to 0.66–0.73.
  - The imagined count falls by 0.40–0.53 where the real one falls by 0.8, against 0.02–0.09 before.
  - On anchors without a drop, the imagined fall stays as small as the real one (0.04–0.05), so there is no
    systematic false collapse.
  - Prediction error also improves everywhere, not only on drop windows.
- **But imagination still does not beat the current frame.**
  - On pre-release anchors, imagined AUC equals anchor-only AUC: 0.877 against 0.902 (ref-ft), 0.879 against 0.876
    (control-ft).
  - For the next 4 blocks, imagination is still below the anchor (0.80 / 0.79 against 0.85 / 0.82).
  - At 10% FPR, control-ft's imagination catches more drops than the anchor (0.73 against 0.55); ref-ft's catches
    fewer (0.66 against 0.73).
  - Under the rule, neither finetuned WM passes, so the pre-registered next step is the real-frame risk route.
- **What condition 3 does not decide.**
  - It compares imagination with the anchor along the executed trajectory, where both see the same state.
  - It does not test the planner's real use: ranking different candidate actions from the same state. The anchor
    cannot do that at all.
  - Whether the finetuned imagination ranks candidates by their real collapse outcome needs the simulator-branch
    test named under "Limitation" above. This diagnostic did not run it.

## Branch ranking test: does imagination rank candidates by their real collapse?

Status: **done** (2026-12-05, Slurm `1593888`, 1 h 47 min). **No WM passes. Within a decision, imagination ranks
the candidates only weakly: AUC 0.60 for the originals, 0.64–0.65 after finetuning, against 0.91 for the real
branches.** Under the rule, no closed-loop run with a risk term.

The follow-up's condition 3 compared imagination with the current frame along the executed actions. A planner needs
something else: from one state, put the candidates that make the tower fall below the ones that keep it. A
state-only score cannot do that: it gives every candidate of a decision the same value.

### Data

[branch_rank.py](branch_rank.py) runs the benchmark planner: the control `final/` actor and the control WM with
D-32-XMIN.

- **Scenes:** the 84 test scenes of the diagnostic (`working-chunk-00..02`, `split_of(scene, .3) == 'test'`), sample
  seeds 0, 1 and 2 (252 episodes), full horizon. No WM was finetuned on these scenes, and the count probe is trained
  on the other 175.
  - The smoke test had only 1 mixed decision among 21. Most dropping candidates sat in decisions where all 32
    candidates dropped. Three seeds instead of one were chosen before the full run, to reach 100 mixed decisions.
- **Branched decisions:** every planned decision whose state already holds a physical tower of at least 2 boxes
  (`no_hand ≥ 2`), up to 40 per episode.
- **Branches:** the 32 candidates the planner just sampled each run 16 blocks open loop from the restored
  simulator. The rules are the BranchOracle's: the same success hold rule, budget and physics-error handling. The
  episode then continues with the planner's own pick.
- **Saved per decision:**
  - `no_hand` and the benchmark count at each block end;
  - the real latents of the branch frames, from both encoders;
  - the 16-block imagination of every candidate by ref, ref-ft, control and control-ft. Each starts from the same
    context as `GoalActorAgent._plan`.

### Scoring

[rank_branches.py](rank_branches.py):

- **Label** (per executable candidate): a persistent `no_hand` drop within its 16 blocks, by the diagnostic's rule
  (`persistent_drops`, starting from the decision state).
- **Score:** the largest fall of the count probe's expected count, along the candidate's imagined latents (`imag`),
  or along its real branch latents (`real`, the upper bound for the probe). The probe is the diagnostic's: it reads
  `no_hand` from real latents and is trained on the 175 train scenes of the diagnostic data.
- **Ranking:** on mixed decisions (at least one dropping and one non-dropping candidate), the AUC among the
  decision's candidates.
  - It is averaged over decisions (primary) and also pooled over all within-decision pairs.
  - 95% intervals come from a scene bootstrap. The difference of each finetuned WM to its original is computed on
    the same decisions.
- **Selection** on all branched decisions, judged by the real branch of the picked candidate:
  - **D-32:** the planner's own pick;
  - **risk filter:** among candidates with a score below 0.5 boxes, the planner's order; if none, the lowest score;
  - **random**, and **best:** a non-dropping candidate in the planner's order.
  - Reported: drop rate, mean end count (benchmark rule), success inside the branch, and how often the pick
    changes.

### Decision rule (fixed before the results)

- **Informative** only with at least 100 mixed decisions, and for a family only if `real` reaches a mean
  within-decision AUC ≥ 0.85.
- **Ranking passes** for a finetuned WM if its mean within-decision AUC is ≥ 0.70 and at least 0.05 above its
  original's.
- **A closed-loop benchmark run with a risk term is justified** if a WM passes ranking and its risk-filter picks
  meet both conditions:
  - a lower drop rate than D-32's picks, with the 95% interval of the difference below 0;
  - a mean end count not lower than D-32's.

### Runs

| Slurm | Phase | Partition | State |
|---|---|---|---|
| `1593885` | smoke: 4 scenes, horizon 1200, `no_hand ≥ 1`, 2 branches per episode | `batch`, L40S | collection fine (8 decisions in 42 s); scoring failed on printing an empty result (no mixed decision). Fixed |
| `1593886` | smoke: 6 scenes, full horizon, 8 branches per episode, 50 probe steps | `batch`, L40S | passed, no Traceback: 21 decisions, 65 of 672 candidates drop, 1 mixed decision; 17 MB |
| `1593888` | full: 84 test scenes × seeds 0/1/2, then scoring | `batch`, L40S, `--requeue` | COMPLETED 16:48–18:36 on `kd-l40-0`, no restart, no Traceback; 3.6 GB of episodes stay in the workspace (`outputs/planning/v3/wm-collapse/branch-rank`) |

### Results

Evidence:

- [branch-report.json](evidence/branch-report.json) and the [log](evidence/wm-collapse-branch-1593888.log);
- per-episode outcomes: [branch-summary.json](evidence/branch-summary.json);
- [branch-manifest.json](evidence/branch-manifest.json).

**Episodes.** 252 episodes of the benchmark planner: success 0.313, peak 3.02, final 2.40, the same as its
benchmark result (0.314 / 3.03 / 2.40).

**Branched decisions.**

- 4,738 decisions in 209 episodes (83 scenes); 57 episodes hit the cap of 40.
- 3,037 decisions at `no_hand` 2, 1,371 at 3, 330 at 4.
- 151,616 executable candidates; 5,337 of them (3.5%) drop.
- **212 mixed decisions** (98 at `no_hand` 2, 107 at 3, 7 at 4), so the test is informative.
- 112 decisions are all-drop: all 32 candidates drop.

#### Ranking within a decision (212 mixed decisions; 95% scene bootstrap)

| Score | Mean within-decision AUC | Pooled pair AUC |
|---|---|---|
| real branch, ref encoder | **0.913** [0.866, 0.944] | 0.914 [0.865, 0.947] |
| real branch, control encoder | **0.905** [0.862, 0.936] | 0.902 [0.852, 0.937] |
| imagined, ref | 0.602 [0.537, 0.658] | 0.590 [0.512, 0.656] |
| imagined, ref-ft | **0.650** [0.596, 0.694] | 0.628 [0.564, 0.678] |
| imagined, control | 0.598 [0.521, 0.659] | 0.586 [0.498, 0.650] |
| imagined, control-ft | **0.635** [0.579, 0.681] | 0.626 [0.560, 0.685] |
| ref-ft − ref | +0.048 [−0.006, +0.112] | |
| control-ft − control | +0.038 [−0.031, +0.107] | |

#### Selection on all 4,738 decisions (judged by the picked candidate's real branch)

| Rule | Drop rate | Δ drop vs D-32 [95%] | End count | Δ end count vs D-32 [95%] | Pick changed |
|---|---|---|---|---|---|
| D-32 (the planner) | 3.80% | | 2.401 | | |
| random candidate | 3.52% | | 2.406 | | |
| best (non-dropping, D-32 order) | 2.36% | −1.44 pp | 2.417 | +0.016 | 1.4% |
| risk < 0.5, real branch (ref) | 2.60% | −1.20 pp [−1.87, −0.68] | 2.418 | +0.017 [+0.009, +0.028] | 24% |
| risk < 0.5, imagined ref | 3.48% | −0.32 pp [−0.74, −0.02] | 2.408 | +0.007 [+0.002, +0.013] | 26% |
| risk < 0.5, imagined ref-ft | 3.38% | −0.42 pp [−0.77, −0.16] | 2.407 | +0.006 [+0.002, +0.010] | 26% |
| risk < 0.5, imagined control | 3.67% | −0.13 pp [−0.40, +0.09] | 2.403 | +0.002 [−0.001, +0.006] | 19% |
| risk < 0.5, imagined control-ft | 3.42% | −0.38 pp [−0.73, −0.08] | 2.408 | +0.007 [+0.002, +0.014] | 36% |

Success inside the branch stays at 6.6–6.8% for every rule.

#### Decision (rule above)

| WM | Informative (≥ 100 mixed, real ≥ 0.85) | Within-decision AUC ≥ 0.70 | ≥ original + 0.05 | Ranking passes |
|---|---|---|---|---|
| ref-ft | ✓ (212; 0.913) | 0.650 ✗ | +0.048 ✗ | no |
| control-ft | ✓ (212; 0.905) | 0.635 ✗ | +0.038 ✗ | no |

No WM passes ranking, so the rule does not justify a closed-loop run with a risk term.

- **The probe and the labels work.**
  - On the real branch frames, the same probe ranks a decision's candidates with AUC 0.91.
  - A filter on it removes 83% of the avoidable drops (−1.20 of −1.44 pp) and raises the end count.
- **Imagination is the bottleneck.**
  - The originals rank at 0.60. Finetuning on collapses adds +0.04–0.05; the intervals include 0.
  - Across states, the finetuned WMs detect drops with AUC 0.88 (follow-up above). Within a state they reach only
    0.64–0.65.
  - So they learned mostly *which towers are precarious*, much less *which action makes it fall*.
  - A filter on ref-ft or control-ft removes 0.38–0.42 of the 1.44 avoidable points (26–29%). The changes are
    significant but small: +0.006–0.007 boxes per branched decision.
- **The room for candidate selection is small at these decisions.**
  - The planner's picks drop slightly more often than a random candidate (3.80% against 3.52%). This agrees with
    the D-32 attribution ([notes/v3/d32](../d32/README.md)): the score is blind to stability.
  - But even the best candidate drops in 2.36% of decisions: in 112 decisions all 32 candidates fall.
  - The planner's dropping picks break down as follows:
    - 112 of its 180 dropping picks are in all-drop decisions. There, the collapse is already decided by the
      state, for example a tower already leaning from earlier placements.
    - Only 68 of them had a non-dropping alternative.

