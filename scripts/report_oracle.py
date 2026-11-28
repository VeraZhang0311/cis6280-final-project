"""Write RESULTS.md for an oracle decomposition run from its summary.json.

Usage: python scripts/report_oracle.py outputs/planning/v2/oracle
"""
import json
from pathlib import Path
import sys

GROUPS = ('A4-32', 'A4-32-ORACLE-LATENT', 'A4-32-ORACLE-TASK')
PAIRS = ('A4-32-ORACLE-LATENT_minus_A4-32', 'A4-32-ORACLE-TASK_minus_A4-32',
         'A4-32-ORACLE-TASK_minus_A4-32-ORACLE-LATENT')


def number(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def interval(metric, scale=1., digits=3):
    low, high = metric['ci95'] or (None, None)
    value = metric['difference']*scale
    if low is None:
        return number(value, digits)
    return f'{value:+.{digits}f} [{low*scale:+.{digits}f}, {high*scale:+.{digits}f}]'


def main(folder):
    folder = Path(folder)
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    groups, pairs = summary['groups'], summary['paired_comparisons']
    lines = ['# Oracle decomposition results', '',
             f'Source: `{folder}/summary.json`. Development scenes; see plan for scope.', '',
             '| Group | Episodes | Mean peak | Mean final | Success | Peak->final loss | 4-box retention |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in GROUPS:
        if name not in groups:
            continue
        g = groups[name]
        retention = g['target_retention']
        lines.append(f"| {name} | {g['episodes']} | {number(g['mean_peak_boxes'])} | {number(g['mean_final_boxes'])} | "
                     f"{round(g['success']*g['episodes'])}/{g['episodes']} | {number(g['mean_peak_to_final_loss'])} | "
                     f"{retention['retained']}/{retention['at_risk']} |")
    lines += ['', '## Paired differences (scene bootstrap, 95% interval)', '',
              '| Comparison | Peak | Final | Success (pp) |', '| --- | ---: | ---: | ---: |']
    for key in PAIRS:
        if key in pairs:
            m = pairs[key]['metrics']
            lines.append(f"| {key.replace('_minus_', ' − ')} | {interval(m['peak_boxes'])} | "
                         f"{interval(m['final_boxes'])} | {interval(m['success'], 100, 1)} |")
    lines += ['', '## Oracle traces (pooled over decisions)', '',
              '| Statistic | ORACLE-LATENT | ORACLE-TASK |', '| --- | ---: | ---: |']
    rows = (('Decisions', 'decisions', 0), ('WM pick = latent-oracle pick', 'wm_agrees_latent', 3),
            ('WM pick = task-oracle pick', 'wm_agrees_task', 3), ('Latent pick = task pick', 'latent_agrees_task', 3),
            ('Decisions where candidates differ in task outcome', 'task_informative', 3),
            ('WM pick loses a box within 8 s', 'wm_pick_drop_rate', 3),
            ('Latent-oracle pick loses a box', 'latent_pick_drop_rate', 3),
            ('Task-oracle pick loses a box', 'task_pick_drop_rate', 3),
            ('Mean tower-count gap, task pick − WM pick', 'mean_wm_task_count_gap', 3),
            ('Mean normalized latent regret of the WM pick', 'mean_wm_latent_regret', 3),
            ('Decisions where WM pick misses an available success', 'wm_pick_misses_success', 0),
            ('Non-executable candidates', 'non_executable_candidates', 0), ('Branch physics errors', 'branch_errors', 0),
            ('Max realized first-block latent error', 'max_realized_block1_error', 6),
            ('Oracle compute hours', 'oracle_hours', 2))
    for label, key, digits in rows:
        values = [groups.get(name, {}).get('oracle', {}).get(key) for name in GROUPS[1:]]
        lines.append(f'| {label} | ' + ' | '.join(number(v, digits) if isinstance(v, float) else
                                                   ('—' if v is None else str(v)) for v in values) + ' |')
    (folder/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
