# Encoder and Complete-Success Data Experiment

## Question

Does the released 20K dataset contain a cleaner subset that improves the goal actor, and does
success-only SMWM adaptation improve the visual representation independently of that data choice?

This is a representation experiment, not a replacement for the locked A4 integration result.
The locked A4 result remains the external reference and is never overwritten.

## Locked cohort

An episode is a complete success only when both cache fields agree:

```text
outcome == "full_stack" AND placed == 4
```

Selection is episode-level. Frames are never selected independently. Existing scene-disjoint
train/validation splits remain unchanged. Run `scripts/audit_encoder_cohorts.py` first and retain
its output as evidence; it records the cache index SHA256 and every selected episode ID.

## Experimental factors

The downstream test is a 2 x 2 factorial design:

| Cell | Encoder | Actor training episodes |
| --- | --- | --- |
| E0-D0 | released SMWM-C3 | all eligible 20K episodes |
| E0-D1 | released SMWM-C3 | complete-success episodes |
| E1-D0 | success-adapted SMWM-C3 | all eligible 20K episodes |
| E1-D1 | success-adapted SMWM-C3 | complete-success episodes |

E1 starts from the exact released E0 checkpoint. It is adapted on raw image/action windows from
complete-success training episodes. Encoder validation always uses the common unfiltered validation
split, so improvement cannot be created by evaluating only easy successes.

Because E1 changes the latent coordinate system, copying the released actor weights into E1 would
confound encoder quality with a representation mismatch. Therefore all four factorial cells use a
fresh `GoalDFPolicy` initialized with the same seed and the same architecture via
`--random-init-from-policy`. This is a controlled encoder readout test. The production A4 warm-start
is reported separately as a reference, not included in the factorial estimate.

## Locked training recipe

1. Audit the cache before any GPU job.
2. Adapt E1 from E0 for 25,000 optimizer steps, SMWM context 3, global batch 256, learning rate
   `3e-5`, weight decay `1e-3`, warmup 1,000, seed 0. Use the final-step checkpoint; do not select
   a checkpoint on downstream rollout results.
3. Encode the entire cache with E0 and E1 separately. Latent normalization statistics are computed
   from each encoder's train split and stored with that latent cache.
4. Train the four fresh actor readouts for 50,000 optimizer steps with identical architecture,
   initialization seed, effective batch 256, microbatch 64, learning rate `1e-4`, tail coverage,
   EMA `0.999`, and final-step selection. Only `--latents`, `--encoder`, and
   `--train-episode-filter` may differ.
5. Run a 500-step smoke version of all cells first. It must demonstrate finite losses, nonzero
   encoder/readout gradients, correct cohort counts, and deterministic repeated sampling.

Run `scripts/evaluate_encoder.py` on both E0 and E1 with identical arguments to obtain the common
offline encoder metrics. Run `assignment.training.data.encode` separately for E0 and E1; the encoder
checkpoint SHA256 is embedded in each new `latents.json` and checked by actor training.

Fixed optimizer steps, rather than epochs, prevent the smaller success cohort from receiving less
optimization. Record both sampled anchors and unique episodes because success-only training will
necessarily revisit episodes more often.

## Evaluation

Use the same frozen 20 scenes and policy seeds `0, 2, 3` for every cell (60 paired episodes per
cell). Do not tune on these results. Primary metrics are official success, mean final boxes, and
four-box retention. Secondary metrics are mean peak boxes, third-to-fourth conversion, peak-to-final
loss, encoder normalized rollout error at horizons 1/2/4/8/16, effective rank, decision latency,
and inference call counts.

Report paired scene-level differences with a scene bootstrap confidence interval. The claims are:

- data effect: average of `(E0-D1 - E0-D0)` and `(E1-D1 - E1-D0)`;
- encoder effect: average of `(E1-D0 - E0-D0)` and `(E1-D1 - E0-D1)`;
- interaction: `(E1-D1 - E1-D0) - (E0-D1 - E0-D0)`.

With 20 scenes, treat this as a screen. Promote a result only if it improves official success or
final boxes without materially reducing retention, and then confirm on a larger untouched scene set.

## Interpretation guardrails

- Better offline JEPA loss alone does not establish a better control encoder.
- Better success-only validation alone is not admissible; common unfiltered validation is required.
- E1-D1 winning while E1-D0 loses indicates specialization to successful demonstrations, not a
  generally better encoder.
- D1 winning for both encoders supports data quality as the main effect.
- E1 winning for both data cohorts supports representation adaptation as the main effect.
- No cell should replace A4 unless the larger paired confirmation also passes latency and retention
  checks.

## Evidence layout

```text
outputs/encoder-success/<run-id>/
  cohort-audit.json
  encoder-e1/run.json
  encoder-e1/train-log.jsonl
  latents-e0/latents.json
  latents-e1/latents.json
  actors/E0-D0/{run.json,train-log.jsonl,policy.pt}
  actors/E0-D1/{run.json,train-log.jsonl,policy.pt}
  actors/E1-D0/{run.json,train-log.jsonl,policy.pt}
  actors/E1-D1/{run.json,train-log.jsonl,policy.pt}
  evaluation/{plan.json,summary.json,paired.json}
```
