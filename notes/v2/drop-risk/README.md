# A4-32 + learned drop risk: closed-loop check

Status: **complete, primary result negative**. See [RESULTS.md](RESULTS.md). `A4-32-RISK4 - A4-32`
in final boxes is -0.092 [-0.408, +0.225], and peak boxes fall by 0.258 [-0.483, -0.025]. The probe
cuts drops but overrides the WM's pick even when no box can be lost, so fewer episodes reach three or
four boxes. RISK1 is +0.183 [-0.108, +0.467], not significant and not the pre-registered weight.

Run: Slurm `1581570`, 480/480 episodes in 1:30:52 (see [launch.json](launch.json)). Evidence:
[summary.json](evidence/summary.json), [run.json](evidence/run.json), the
[480-episode bundle](evidence/drop-risk-evidence-480.tar.gz) (episode records, report, diagnostic and
job log; steps.jsonl, counts.jsonl and videos stay on GRASP). The first smoke (`1581338`) stopped
before any episode because the evaluator also handed the probe to the A4-32 group. That is fixed and
covered by a test.

## Why

The [offline score screen](../score-screen/README.md) judged each candidate score by the real
outcome of the candidate it picks, on 18,360 logged A4-32 decisions. Hand-designed end-state
terms helped on true distances but lost to A4-32's `min` on WM distances. A small learned probe
did better: trained on real latents to flag blocks where the tower has lost a box, it still ranks
drops on the WM's imagined latents (heldout AUC 0.84 per block, 0.89 per candidate). Under WM
distances, `min + 4 x risk` (weight chosen on fit scenes) cut heldout regret from 0.186 to 0.157
(-0.030 [-0.066, -0.004]) and the drop rate from 2.3% to 1.2%.

That screen judges each decision open loop, and its outcome only counts boxes and success at the
end of a 16-block branch. It cannot see compounding over a whole episode, or a planner that stops
making progress to avoid risk. This experiment runs the score as a planner.

## Planner modes

`A4-32-RISK<w>` keeps everything in A4-32 (same actor, 32 candidates, 16 imagined blocks, goal
switching, one executed block per decision) and changes only the score:

```
cost = min_b d_b / reference_gap + w x max_{b in 4,8,12,16} P_drop(imagined latent_b)
```

- `d_b` is the WM's squared distance to the active goal at block `b`. Dividing by the active
  goal's reference gap is a constant per decision, so `w = 0` is exactly A4-32.
- `P_drop` is the probe ([drop_risk.py](../../../assignment/training/planning/drop_risk.py)).
  Its input is the float16-rounded imagined latent minus the active goal, and minus the current
  observation latent, as in training.
- Ties keep the earliest candidate.

Weights: 4 (chosen on fit scenes offline, primary), 1, and 16. 16 tests the risk-dominant end of
the range, where the offline screen did best but a planner may become passive.

The probe checkpoint is trained by `screen_scores.py --probe --save-probe` on the score-screen
branch-log data (fit split only). It is frozen before any closed-loop episode runs.

## Evaluation

- Same 20 development scenes as A4-32 and the oracle run. Sample seeds 0/2/3 (as before) plus
  4/5/6 for power: 120 episodes per group, 480 in all, with a fresh A4-32 in the same job.
- Primary: `A4-32-RISK4 - A4-32` in mean final boxes, paired by scene and seed, scene bootstrap.
- Also reported: peak boxes, official success, four-box retention, peak-to-final loss, the share
  of decisions where the risk term changed the A4-32 pick, and decision time. The 0/2/3 subset is
  reported separately for comparison with earlier runs.
- Check: A4-32 on seeds 0/2/3 should reproduce the oracle run's A4-32 episodes.

This is development-scene evidence with three weights tried. A result here would justify a run
on the reserved scenes, not a claim of generalization.
