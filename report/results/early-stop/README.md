# Early stop on the 300-scene benchmark

The `evaluate.py` reports behind the early-stop row of Table 4 in the report ("What did not work"). Both groups use
the joint actor and world model with D1-RANDOM; 300 val scenes, sample seeds 0, 2, 3, target count 4, horizon 1795
(no suffix = seed 0, `.sample2`, `.sample3`).

| Folder | Agent |
|---|---|
| `base/` | no early stop |
| `uniform-stop/` | early stop: freeze the hand once the scorer on the current frame predicts that continuing loses more than 0.2 boxes, two decisions in a row |

uniform-stop − base over the 900 paired episodes: final boxes +0.052 [+0.023, +0.084], Mean boxes −0.036
[−0.051, −0.022]. Plan, commands and the full analysis: [notes/v3/early-stop](../../../notes/v3/early-stop/README.md).

These runs were made from a snapshot of the working tree (tree `8ee79217`) rather than a commit, so the reports'
`code` field is empty. The rule is [early_stop.py](../../../assignment/training/planning/early_stop.py).
