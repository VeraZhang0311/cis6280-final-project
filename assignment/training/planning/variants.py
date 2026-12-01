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
RISK_WEIGHTS = {'A4-32-RISK1': 1., 'A4-32-RISK4': 4., 'A4-32-RISK16': 16.}
CANDIDATES.update({mode: 32 for mode in RISK_WEIGHTS})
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
