"""Why does D-32 lose boxes? Split the effect of WM ranking into the score's part and the WM's part.

Every logged decision of D-32-BRANCH-LOG holds the 32 v3 actor candidates D-32 ranked, each executed open loop
for up to 16 blocks in a restored simulator. Each candidate is judged by its real outcome at the branch end
(tower count, official success). Per decision, four pick rules are compared:

- RANDOM: the average outcome over the executable candidates (what one actor sample gets, as D1 does);
- TRUE-MIN: the D-32 score (minimum distance to the active goal over the 16 blocks) on the true latents, i.e.
  the D-32 pick with a perfect WM;
- WM-MIN: the actual D-32 pick (the same score on the WM's predicted distances);
- TASK-BEST: the candidate with the best real outcome (upper bound).

Effect of the score with perfect predictions = TRUE-MIN - RANDOM. Effect of WM error = WM-MIN - TRUE-MIN. Their
sum is the total effect of D-32's ranking, WM-MIN - RANDOM. Other scores (end, late4, stay, min + w x end ...) are
also judged on true and on WM distances, as in notes/v2/score-screen/screen_scores.py, whose helpers this uses.

    python notes/v3/d32/attribute_drop.py --part fit outputs/planning/v3/d32-branch-log-fit \
        --part heldout outputs/planning/v3/d32-branch-log-heldout \
        [--v2 <v2 branch-log folder> --v2-plan notes/v2/score-screen/plan.json] --out <file.json>

--v2 adds the same analysis of the v2 A4-32 branch log on the same scenes, for comparison.
Caveat: branches run a candidate's 16 blocks open loop; the planner executes one block and replans.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location('screen_scores', ROOT/'notes/v2/score-screen/screen_scores.py')
screen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(screen)

STRATA = (('all', 0, 99), ('0-1 boxes', 0, 1), ('2 boxes', 2, 2), ('3+ boxes', 3, 99))
OUTCOMES = ('drop', 'gain', 'success', 'utility')
DRAWS = 2000


def outcome(row, index):
    """Real outcome of candidate(s) at the branch end; index is an int or a boolean mask (mean over it)."""
    end, success = row['end_count'], row['success'].astype(float)
    values = dict(drop=(end < row['count_before']).astype(float), gain=(end-row['count_before']).astype(float),
                  success=success, utility=screen.utility(row['success'], end).astype(float))
    if isinstance(index, (int, np.integer)):
        return {k: float(v[index]) for k, v in values.items()}
    return {k: float(v[index].mean()) for k, v in values.items()}


def rows_from(folder, mode, split, scenes=None):
    rows = []
    for path in sorted(Path(folder).glob(f'{mode}/episodes/*/branches.npz')):
        if not (path.parent/'episode.json').is_file():   # episode still being written (episode.json is last)
            continue
        info = json.loads((path.parent/'episode.json').read_text(encoding='utf-8'))
        if scenes is not None and info['scene_seed'] not in scenes:
            continue
        with np.load(path) as data:
            arrays = {key: data[key] for key in screen.SMALL}
        for i in range(len(arrays['decision'])):
            executable = arrays['executable'][i]
            if executable.sum() < 2:
                continue
            available, threshold = arrays['available'][i], float(arrays['goal_threshold'][i])
            true = screen.fill_forward(arrays['true_distance'][i], available)
            wm = np.asarray(arrays['wm_distance'][i], np.float64)
            row = dict(scene=info['scene_seed'], sample=info['sample_seed'], split=split,
                       count_before=int(arrays['count_before'][i]), executable=executable,
                       end_count=arrays['end_count'][i].astype(int), success=arrays['success'][i].astype(bool),
                       wm_logged=int(arrays['wm_pick'][i]), picks={})
            for source, distances in (('true', true), ('wm', wm)):
                scores = screen.base_scores(distances, threshold)
                row['picks'][source] = {name: screen.pick(score, executable) for name, score in scores.items()}
            u = screen.utility(row['success'], row['end_count'])
            row['picks']['task'] = int(np.argmax(np.where(executable, u, -np.inf)))
            # Ranking quality of the D-32 score: WM vs true, among executable candidates.
            t, w = true.min(1)[executable], wm.min(1)[executable]
            spread = t.std(ddof=1)+1e-8
            row['rank'] = dict(agree=float(np.argmin(w) == np.argmin(t)), top4=float(np.argmin(t) in np.argsort(w)[:4]),
                               regret=float((t[np.argmin(w)]-t.min())/spread),
                               spearman=float(np.corrcoef(np.argsort(np.argsort(t)), np.argsort(np.argsort(w)))[0, 1]))
            rows.append(row)
    return rows


def rule_outcomes(row):
    """Outcome of each pick rule at one decision."""
    out = dict(RANDOM=outcome(row, row['executable']), TASK_BEST=outcome(row, row['picks']['task']))
    for source in ('true', 'wm'):
        for name, index in row['picks'][source].items():
            out[f'{source}:{name}'] = outcome(row, index)
    out['TRUE_MIN'], out['WM_MIN'] = out['true:min'], out['wm:min']
    return out


def bootstrap(rows, left, right, key, seed=0):
    """Scene-resampled mean of outcome[left] - outcome[right] over the decisions, with a 95% interval."""
    if not rows:
        return None
    scenes = sorted({(r['scene']) for r in rows})
    sums, counts = {s: 0. for s in scenes}, {s: 0 for s in scenes}
    for r in rows:
        o = r['outcomes']
        sums[r['scene']] += o[left][key]-o[right][key]
        counts[r['scene']] += 1
    s = np.array([sums[x] for x in scenes])
    c = np.array([counts[x] for x in scenes], float)
    index = np.random.default_rng(seed).integers(len(scenes), size=(DRAWS, len(scenes)))
    means = s[index].sum(1)/c[index].sum(1)
    return dict(difference=float(s.sum()/c.sum()), ci95=[float(v) for v in np.quantile(means, [.025, .975])])


def summarize(rows):
    for r in rows:
        r['outcomes'] = rule_outcomes(r)
    names = list(rows[0]['outcomes']) if rows else []
    result = {}
    for label, lo, hi in STRATA:
        part = [r for r in rows if lo <= r['count_before'] <= hi]
        if not part:
            continue
        entry = dict(decisions=len(part), scenes=len({r['scene'] for r in part}),
                     ranking={k: float(np.nanmean([r['rank'][k] for r in part]))
                              for k in ('agree', 'top4', 'regret', 'spearman')},
                     rules={n: {k: float(np.mean([r['outcomes'][n][k] for r in part])) for k in OUTCOMES} for n in names})
        entry['decomposition'] = {
            key: dict(total_WM_MIN_minus_RANDOM=bootstrap(part, 'WM_MIN', 'RANDOM', key),
                      score_TRUE_MIN_minus_RANDOM=bootstrap(part, 'TRUE_MIN', 'RANDOM', key),
                      wm_error_WM_MIN_minus_TRUE_MIN=bootstrap(part, 'WM_MIN', 'TRUE_MIN', key),
                      headroom_TASK_BEST_minus_RANDOM=bootstrap(part, 'TASK_BEST', 'RANDOM', key))
            for key in ('drop', 'gain', 'utility')}
        # Best alternative score under each source, by mean utility (reported, not selected on held-out data).
        for source in ('true', 'wm'):
            options = [n for n in names if n.startswith(source+':')]
            best = max(options, key=lambda n: entry['rules'][n]['utility'])
            entry[f'best_{source}_score'] = dict(name=best, utility_minus_RANDOM=bootstrap(part, best, 'RANDOM', 'utility'),
                                                 drop_minus_RANDOM=bootstrap(part, best, 'RANDOM', 'drop'))
        result[label] = entry
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--part', nargs=2, action='append', metavar=('SPLIT', 'FOLDER'), required=True)
    p.add_argument('--v2', type=Path, help='v2 A4-32 branch-log folder (same scenes), for comparison')
    p.add_argument('--v2-plan', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    report = dict(schema='v3-d32-attribution-v1', v3={})
    v3_rows = []
    for split, folder in args.part:
        rows = rows_from(folder, 'D-32-BRANCH-LOG', split)
        wm_check = float(np.mean([r['picks']['wm']['min'] == r['wm_logged'] for r in rows])) if rows else None
        report['v3'][split] = dict(summarize(rows), wm_pick_reproduced=wm_check)
        v3_rows += rows
    report['v3']['pooled'] = summarize(v3_rows)
    if args.v2:
        plan = json.loads(args.v2_plan.read_text(encoding='utf-8'))
        report['v2'] = {}
        v2_rows = []
        for split in ('fit', 'heldout'):
            rows = rows_from(args.v2, 'A4-32-BRANCH-LOG', split, set(plan['scene_splits'][split]))
            report['v2'][split] = summarize(rows)
            v2_rows += rows
        report['v2']['pooled'] = summarize(v2_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1)+'\n', encoding='utf-8')
    for actor in [k for k in ('v3', 'v2') if k in report]:
        for split, table in report[actor].items():
            for label, e in table.items():
                if not isinstance(e, dict) or 'decomposition' not in e:
                    continue
                d = e['decomposition']['drop']
                fmt = lambda b: f"{b['difference']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"
                r = e['rules']
                print(f"{actor} {split:8s} {label:10s} n={e['decisions']:5d} drop: RANDOM {r['RANDOM']['drop']:.3f} "
                      f"TRUE-MIN {r['TRUE_MIN']['drop']:.3f} WM-MIN {r['WM_MIN']['drop']:.3f} TASK {r['TASK_BEST']['drop']:.3f} | "
                      f"score {fmt(d['score_TRUE_MIN_minus_RANDOM'])} wm {fmt(d['wm_error_WM_MIN_minus_TRUE_MIN'])} | "
                      f"agree {e['ranking']['agree']:.3f} spearman {e['ranking']['spearman']:.3f} | "
                      f"best true {e['best_true_score']['name']} best wm {e['best_wm_score']['name']}")
                for key in ('gain', 'utility'):
                    d = e['decomposition'][key]
                    print(f"{'':31s}{key}: RANDOM {r['RANDOM'][key]:+.3f} TRUE-MIN {r['TRUE_MIN'][key]:+.3f} "
                          f"WM-MIN {r['WM_MIN'][key]:+.3f} TASK {r['TASK_BEST'][key]:+.3f} | "
                          f"score {fmt(d['score_TRUE_MIN_minus_RANDOM'])} wm {fmt(d['wm_error_WM_MIN_minus_TRUE_MIN'])}")


if __name__ == '__main__':
    main()
