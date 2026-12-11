# Four-box stacking with a distilled goal actor and a jointly finetuned world model

CIS 6280 final project, **training track**. We replace the course policy with a goal-conditioned flow actor
distilled from complete-success demonstrations, finetune the encoder, world model (WM) and actor together, and plan
with the WM: 32 sampled action chunks are ranked by imagined distance to the active subgoal, and the best chunk runs
open loop for 4 blocks (2 s) before the next sample.

- **Submitted config:** the final actor and WM with `--kind D-32-X4` (below).
- **Results:** [report/results/tables.md](report/results/tables.md), built from the `evaluate.py` JSON files in
  [report/results/val300/](report/results/val300/) (one folder per run, one JSON per sample seed).
- **Report:** [report/final/report.pdf](report/final/report.pdf) (LaTeX source and figure script in
  [report/final/](report/final/)).
- **Evidence for every number in the report:** [report/EVIDENCE.md](report/EVIDENCE.md).

## Results

300 val scenes × sample seeds 0, 2, 3 (900 episodes per row), official `planning/evaluate.py`. All three rows ran in
one Slurm job on one NVIDIA A40 (commit `4b35450`).

| Agent | Mean boxes | Final boxes | Success | ≥3 boxes | 4 boxes | `agent_s` / episode |
|---|---|---|---|---|---|---|
| Course policy, `--kind df` (course: 1.27) | 1.264 | 1.024 | 0.012 | 0.079 | 0.018 | 63.4 |
| Course planner, `--kind goal` (course: 1.41) | 1.384 | 1.140 | 0.013 | 0.108 | 0.019 | 239.0 |
| **Ours, `--kind D-32-X4`** | **3.032** | **2.480** | **0.316** | **0.722** | **0.386** | **58.0** |

- Ours − course planner: +1.648 Mean boxes [+1.549, +1.748] (95% scene bootstrap, paired by scene and seed).
- Compute ratio: 58.0 / 239.0 = **0.24** of the baseline planner's `agent_s` (limit 3), same GPU.

The task, simulator and the five-stage course pipeline are described in [assignment/README.md](assignment/README.md)
and [assignment/training/README.md](assignment/training/README.md).

## Submitted configuration

| Part | What | File (sha256) |
|---|---|---|
| Actor | v3-FH goal actor after the joint finetune (`joint-intent0-s0/final/actor.pt`) | `a00401f0…` |
| Encoder and WM | smwm-c3 after the joint finetune (`joint-intent0-s0/final/wm.pt`) | `8309fdb1…` |
| Subgoals | the course's scripted subgoals, one every 80 control steps | `scripted-val300-every80/goals.npz` (`806baf20…`) |
| Planner | `GoalActorAgent`, mode `D-32-X4` | [goal_actor.py](assignment/training/planning/goal_actor.py), [variants.py](assignment/training/planning/variants.py) |

Full hashes and cluster paths: [report/runs.json](report/runs.json). The command is the Stage 5 command; only the
agent differs:

```bash
python -m assignment.training.planning.evaluate checkpoints/joint-intent0-s0/final/actor.pt \
  --world-model checkpoints/joint-intent0-s0/final/wm.pt --kind D-32-X4 \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 --gpus 0 --workers 16
```

`evaluate.py` builds the agent from `--kind` (`make_agent`); scenes, seeds, horizon, target count and metric are
unchanged.

### What the agent does at each step

Every 5 control steps the evaluator passes the tiled 128 px front/side frame; the agent returns 5 actions.

1. **Encode** the frame with the finetuned encoder.
2. **Advance the subgoal** with the course rule: move from subgoal *g_m* to *g_m+1* once
   ‖z − g_m‖² < 0.25 ‖g_m − g_m−1‖² (for the first subgoal, the episode's first frame takes the role of g_m−1).
3. **Every 4 blocks, sample and rank.**
   - The actor draws 32 chunks of 16 blocks (5 × 25 actions each) from Gaussian noise, 10 Euler steps of its
     rectified flow.
   - It is conditioned on the current latent, the active subgoal latent, the latents of its last 3 decisions and
     its last 8 executed blocks.
   - The WM rolls every chunk out for 16 blocks from the last 3 frames and the 2 blocks between them.
   - The chunk whose imagined latents come closest to the active subgoal (minimum over the 16 blocks of the squared
     distance, earliest on ties) is kept.
4. **Execute** blocks 1–4 of that chunk, one per call. Every frame in between is still encoded: it advances the
   subgoal and fills the actor's history and the WM context.

The agent never reads simulator state: only the frames, the subgoal images and its own past actions.

## How the models were made

| Stage | What changed | Code | Command | Notes |
|---|---|---|---|---|
| 1. Data | No new collection. The released teacher episodes (`bc-noise-4cube-20k`), filtered to train/val episodes with σ ≤ 0.04 that placed all four boxes: 3,652 train, 484 val. | [cache.py](assignment/training/data/cache.py), [distill_policy.py](assignment/training/training/distill_policy.py) | (filter inside the trainer) | [v3 distill](notes/v3/distill/README.md) |
| 3. Actor | Goal-conditioned rectified-flow actor trained from scratch: one observation token `[z, g−z, z⊙(g−z)]`, 3 past-frame tokens, 8 past-action tokens; 40.1M parameters. Goal = a latent 1..R blocks ahead in the same episode. 60k steps, batch 1,024, AdamW 3e-4; the EMA with the lowest validation loss (step 42k) is kept. | [distill_policy.py](assignment/training/training/distill_policy.py), [train_distill_policy.py](assignment/training/training/train_distill_policy.py) | `sbatch --export=ALL,TASK_ROOT=$PWD,ACTOR=v3fh,SELECT=val_loss,RUN_NAME=v3fh-s0 scripts/train_distill_actor.sbatch` | [frame history](notes/v3/frame-history/README.md) |
| 2/4. Encoder and WM | Joint finetune of the smwm-c3 encoder, WM and the actor above on the pixels of the same episodes. Losses: actor flow matching, a 4-block open-loop WM rollout from the full context, and SMWM inverse dynamics (an intent probe also trains, on detached latents). 20k steps, batch 256, LRs 3e-5 (encoder), 1e-4 (WM), 3e-4 (actor). | [joint_finetune.py](assignment/training/training/joint_finetune.py), [extract_frames.py](assignment/training/data/extract_frames.py) | `sbatch scripts/extract_v3_frames.sbatch`, then `sbatch --export=ALL,TASK_ROOT=$PWD,INTENT=0 scripts/train_joint.sbatch` | [joint](notes/v3/joint/README.md) |
| 5. Planner | D-32-X4 as above. | [goal_actor.py](assignment/training/planning/goal_actor.py), [evaluate.py](assignment/training/planning/evaluate.py) | the command above | [chunk](notes/v3/chunk/README.md), [benchmark](notes/v3/official/README.md) |

The sbatch scripts also need `--account/--partition/--gres`; their headers list the inputs (dataset cache, latent
cache, starting checkpoints) by cluster path.

## Disclosure: privileged information and extra data

- **Test time:** none. The agent reads only the rendered frames, the course subgoal images and its own actions. It
  does not read simulator state, rebuild the scene from the seed, or use a scripted controller.
- **Training data:** only the course's released dataset. The actor's episode filter uses the dataset's own
  per-episode labels (`placed == 4`, the injected noise level σ), which the scripted teacher recorded. The joint
  finetune re-reads the raw frames of the same episodes from the released Hugging Face shards
  (`YongYong/cis6280-stack-datasets-v2`), because the derived cache holds only latents.
- **Subgoals:** the course's `scripted-val300-every80/goals.npz`, the same file the baseline planner uses.
- **Selection on the benchmark scenes:** the course calls the 300 val scenes a development set, and we used parts
  of them to choose. The v2 and early v3 runs used 20 of them (100035 … 100186); the joint-finetune arm (control vs
  intent loss) and the chunk length (4 blocks) were chosen on the first 100. No model was trained on any of the 300
  scenes. The reported numbers cover all 300.
- **Experiments that are not part of the submitted config** used extra simulator rollouts and scenes:
  - simulator branching to collect WM training data on train-split scenes (v2 A5, branch logs);
  - simulator branching as a non-deployable upper bound on the 20 development scenes (v2 oracle decomposition);
  - new val-split scenes from seed 600000 with scripted reference goals (self-imitation, collapse diagnostics,
    early stop). Self-imitation also collected on 93 of the first 100 benchmark scenes; its actor was not kept.

## Reproducing the report

- [report/runs.json](report/runs.json) lists every benchmark run (model paths, sha256, `--kind`, configs).
- [report/run_benchmark.py](report/run_benchmark.py) runs them with the official evaluator, one sample seed at a
  time; [scripts/evaluate_report.sbatch](scripts/evaluate_report.sbatch) is its Slurm wrapper. Each run folder has a
  `commands.jsonl` with the exact command, commit, node and GPU.
- [report/make_tables.py](report/make_tables.py) turns the JSON files into the tables, paired scene-bootstrap
  intervals, the compute ratio against the baseline planner, and the Performance points.

```bash
python report/run_benchmark.py --job official --out report/results/val300
python report/make_tables.py --dir report/results/val300 --out report/results/tables
```

## Repository map

- [assignment/training/planning/](assignment/training/planning/): the evaluator, the course agents (`agent.py`) and
  our `GoalActorAgent` (`goal_actor.py`, modes in `variants.py`).
- [assignment/training/training/](assignment/training/training/): the course trainers, the v3 actor
  (`distill_policy.py`, `train_distill_policy.py`) and the joint finetune (`joint_finetune.py`). `goal_policy.py`,
  `train_goal_policy.py` and the A5 files are the earlier v2 actor and WM finetune.
- [notes/](notes/): one folder per experiment with its design, plan, results and evidence. v3 is the line that led
  to the submission; [notes/v2/README.md](notes/v2/README.md) covers the earlier v2 line (A-series actor, teammates'
  planners, oracle decomposition, drop-risk scores).
- [tests/](tests/): unit tests (`python -m unittest discover -s tests`).
