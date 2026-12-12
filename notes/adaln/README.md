# AdaLN goal actor on the 300-scene benchmark

Emoo's AdaLN subgoal-conditioned actor (`goal-adaln-policy-v1`, commit `ba674bb`) trained with the A4 recipe and
evaluated with the official `planning/evaluate.py` on the 300 val scenes, sample seeds 0 2 3 (900 episodes per
agent, target count 4, horizon 1795). The reference is the v2 A4 actor (public release `v2.0-a4-120k`) under
A4-32, which generates and scores candidates the same way. Only the actor and how it reads the subgoal differ.

## Results

| Agent | Mean boxes | Final | Success | Reach 3 | Reach 4 |
|---|---|---|---|---|---|
| **AdaLN, G-32** | **2.889** | **2.237** | **0.284** | 0.673 | 0.370 |
| A4 adapter, A4-32 | 2.807 | 2.104 | 0.238 | 0.647 | 0.302 |

Paired by scene (mean over the three sample seeds, 10,000 scene bootstrap resamples, 95% interval):

| G-32 − A4-32 | Difference |
|---|---|
| Mean boxes | +0.082 [−0.008, +0.172] |
| Final boxes | +0.132 [+0.022, +0.244] |
| Success | +0.047 [+0.010, +0.083] |

- AdaLN conditioning raises final boxes and success; the gain in mean boxes (the official metric) is within noise.
- Compute is the same: on the same GPU type (sample seeds 2 and 3, both on an L40S) both agents take about
  141 agent seconds per episode. The A4-32 seed-0 report ran on an A40 (242 s), so its 900-episode mean
  agent_s is not comparable.
- For context, the submitted agent of the final report (joint-finetuned actor and WM, D-32-X4, branch
  `tianzi/final-submission`, `report/results/val300/main`) scores 3.032 / 2.480 / 0.316. G-32 minus it:
  mean boxes −0.143 [−0.246, −0.040], final −0.243 [−0.368, −0.119], success −0.031 [−0.076, +0.013].
- Performance score of G-32: 10 + 10 × (2.889 − 1.41) = 24.8, clipped to 20.

## Training

[train_goal_actor_adaln.sbatch](../../scripts/train_goal_actor_adaln.sbatch) is
[train_goal_actor_adaln_vm.sh](../../scripts/train_goal_actor_adaln_vm.sh) with cluster paths and the same flags:

1. stage 1: 50k steps from the official actor (`df-smwm-c1-sigma04`), `--architecture adaln`, LR 3e-5;
2. stage 2: 50k steps from the stage-1 EMA and training state, LR 1e-4;
3. tail: `--include-tail`, 50k-step schedule, LR 1e-4, stopped after its step-020000 EMA (cumulative 120k), the
   checkpoint that was evaluated, as for A4.

Slurm job 1606178 was preempted and requeued 12 times. Each restart resumed from the last `train-state.pt`
(written every 1,000 steps, with optimizer, EMA and RNG state). [training/summary.json](training/summary.json)
records the checkpoint hashes: each stage starts from the previous stage's checkpoint, and the evaluated one is
step 20,000 of the tail, cumulative 120,000, with tail coverage. The train logs and Slurm logs are in
[training/](training/).

## Reproduce

```bash
sbatch ... --export=ALL,TASK_ROOT=$PWD scripts/train_goal_actor_adaln.sbatch
TASK_ROOT=$PWD POLICY=checkpoints/goal-actor-adaln-s0/tail/step-020000.pt KIND=G-32 OUT=outputs/val300/adaln-g32 \
  sbatch ... --export=ALL scripts/evaluate_val300.sbatch
TASK_ROOT=$PWD POLICY=<goal-actor-a4-120k-ema.pt> KIND=A4-32 CONFIGS='{"a4_cumulative_step": 120000}' \
  OUT=outputs/val300/a4-32 sbatch ... --export=ALL scripts/evaluate_val300.sbatch
python scripts/compare_val300.py G-32=notes/adaln/val300/adaln-g32 A4-32=notes/adaln/val300/a4-32
```

Each `val300/<agent>/commands.jsonl` records the exact evaluate.py command, Slurm job, node, GPU and commit.

## Code changes for this run

- `planning/evaluate.py` accepts `--kind G-16` and `G-32` and builds `GoalActorAgent` for them like the A* kinds.
- The two Slurm scripts above, and `scripts/compare_val300.py`.

## Test status

49 of 50 tests in `test_goal_adaln_policy.py`, `test_goal_actor.py` and `test_goal_policy.py` pass.
`test_goal_actor.py::ReportingTests::test_censoring_and_scene_grouped_pairs` fails since `8496cc1` (t1-test): the
`hold` summary of `evaluate_goal_actor.py` gained `mean_action_effort`, and the expected dict does not have it.
Neither training nor `evaluate.py` uses that code.
