"""Frozen planner variants; experiment plans choose which groups to evaluate."""

PLANNING_HORIZONS = {
    'A4-32-SHAFAA-2S': 4,
    'A4-32-SHAFAA-4S': 8,
    'A4-32-SHAFAA-8S': 16,
}
CANDIDATES = {
    'A1': 1, 'A2': 16, 'A3': 16, 'A4-16': 16, 'A4-32': 32,
    'A4-32-HOLD': 32, 'A4-32-LOCAL-HOLD': 32,
    'A4-16-RUIMING': 16,
    'A4-32-T1': 32, 'A4-32-T2': 32, 'A4-32-T1-L4': 32,
    'A4-32-T1-H8': 32, 'A4-32-T1-H12': 32, 'A4-32-T1-L4-HOLD': 32,
    **{mode: 32 for mode in PLANNING_HORIZONS},
    'A5-16': 16, 'A5-32': 32,
}
# Diagnostic upper bounds, not deployable planners: the same 32 actor candidates
# are executed in a restored simulator copy and ranked by real outcomes.
ORACLE_MODES = ('A4-32-ORACLE-LATENT', 'A4-32-ORACLE-TASK')
CANDIDATES.update({mode: 32 for mode in ORACLE_MODES})
# Data collection for offline score screening, not a planner: executes the unchanged A4-32
# pick and, at a subset of decisions, also branches and logs the same 32 candidates.
BRANCH_LOG_MODE = 'A4-32-BRANCH-LOG'
CANDIDATES[BRANCH_LOG_MODE] = 32
BRANCH_MODES = ORACLE_MODES+(BRANCH_LOG_MODE,)
# Learned drop-risk scores screened offline in notes/v2/score-screen: the A4-32 minimum distance,
# normalized by the active goal's reference gap, plus w x the probe's maximum drop probability over
# imagined blocks 4/8/12/16 (assignment/training/planning/drop_risk.py).
# mode -> (weight, gate, probe). Gate 'final': the risk term counts only while the episode's final
# goal is active, and the pick is exactly A4-32's otherwise. Probe 'v1' is the evaluator's
# --risk-probe (real latents, decisions with a box); 'v2' is --risk-probe-v2 (real latents, empty
# tables as negatives, prior-corrected output). The v2 weights were chosen on the fit scenes offline.
RISK_MODES = {
    'A4-32-RISK1': (1., 'always', 'v1'), 'A4-32-RISK4': (4., 'always', 'v1'), 'A4-32-RISK16': (16., 'always', 'v1'),
    'A4-32-FRISK4': (4., 'final', 'v1'), 'A4-32-FRISK16': (16., 'final', 'v1'),
    'A4-32-RISK16-V2': (16., 'always', 'v2'), 'A4-32-FRISK4-V2': (4., 'final', 'v2'),
}
RISK_WEIGHTS = {mode: spec[0] for mode, spec in RISK_MODES.items()}
FINAL_GATED_RISK = frozenset(mode for mode, spec in RISK_MODES.items() if spec[1] == 'final')
RISK_PROBE_SLOT = {mode: spec[2] for mode, spec in RISK_MODES.items()}
CANDIDATES.update({mode: 32 for mode in RISK_WEIGHTS})
# v3 distilled actor. The actor also sees its last three executed blocks.
# mode -> sampling init ('random' Gaussian or fixed 'zero').
#   D1-*: actor alone (no WM, like A1): one sample per decision, first block executed.
#   D-32: 32 Gaussian-noise samples ranked by the frozen WM exactly as A4-32 ranks its candidates
#         (minimum imagined distance to the active goal over blocks 1..16).
#   D-32-BRANCH-LOG: data collection, not a planner: executes the unchanged D-32 pick and, on the BRANCH-LOG
#         schedule, also branches and logs the same 32 candidates (as A4-32-BRANCH-LOG).
#   D-32-END: the same 32 samples ranked like the course baseline planner (GoalPlanningAgent): the smallest
#         imagined distance to the active goal at the last block (16), earliest tie.
# The modes work with either v3 actor type (three action blocks, or v3-FH frames + eight action blocks).
DISTILL_DIRECT_MODES = ('D1-RANDOM', 'D1-ZERO')
D_BRANCH_LOG_MODE = 'D-32-BRANCH-LOG'
D_END_MODE = 'D-32-END'
DISTILL_MODES = {'D1-RANDOM': 'random', 'D1-ZERO': 'zero', 'D-32': 'random', D_BRANCH_LOG_MODE: 'random',
                 D_END_MODE: 'random'}
CANDIDATES.update({mode: 1 for mode in DISTILL_DIRECT_MODES})
CANDIDATES.update({'D-32': 32, D_BRANCH_LOG_MODE: 32, D_END_MODE: 32})
BRANCH_LOG_MODES = (BRANCH_LOG_MODE, D_BRANCH_LOG_MODE)
BRANCH_MODES = BRANCH_MODES+(D_BRANCH_LOG_MODE,)
MODES = tuple(CANDIDATES)
TRAJECTORY_SPECS = {
    'A4-16-RUIMING': ('block16', .25),
    'A4-32-T1': ('block16', .25),
    'A4-32-T2': ('block16', .50),
    'A4-32-T1-L4': ('late4_mean', .25),
    'A4-32-T1-H8': ('block8', .25),
    'A4-32-T1-H12': ('block12', .25),
    'A4-32-T1-L4-HOLD': ('late4_mean', .25),
}
