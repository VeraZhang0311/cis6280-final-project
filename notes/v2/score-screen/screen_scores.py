"""Offline screen of A4-32 candidate scores on A4-32-BRANCH-LOG data.

Every logged decision holds the same 32 candidates A4-32 ranked, each executed open loop in a
restored simulator: per-block true squared distances to the active goal, real tower counts and
official success, plus the WM's predicted distances. A score picks one candidate per decision;
the pick is judged by its real outcome. Scores are evaluated on true distances (is the score
right when predictions are perfect?) and on WM distances (does it survive the WM?).

    python notes/v2/score-screen/screen_scores.py outputs/planning/v2/branch-log \
        --plan notes/v2/score-screen/plan.json --out outputs/planning/v2/score-screen

Run from the repository root with it on PYTHONPATH. The script lives outside assignment/training
so the collection job's recorded source snapshot stays the same when the analysis changes.

Weights are chosen on the plan's fit scenes and reported on its heldout scenes.

--probe also trains the learned drop-risk probe; --save-probe PATH writes it as the checkpoint the
A4-32-RISK* planner modes load (assignment/training/planning/drop_risk.py). By default the probe is
trained on real latents of decisions with at least one box (v1); --probe-source imagined trains it on
the WM's predicted latents, --probe-min-count 0 also keeps decisions with no box as negatives, and
--probe-calibrate applies the prior correction for the class-balanced loss (logit - log(pos_weight)),
which is saved with the checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SMALL = ('decision', 'active_index', 'goal_threshold', 'count_before', 'wm_pick', 'latent_pick', 'task_pick',
         'executable', 'success', 'end_count', 'min_count', 'available', 'block_count', 'true_distance',
         'wm_distance')
STRATA = (('all', 0, 99), ('count0-1', 0, 1), ('count2', 2, 2), ('count3+', 3, 99))
SUCCESS_UTILITY = 10       # official success outranks any tower count, as in ORACLE-TASK
WEIGHTS = (.1, .25, .5, 1., 2.)


def fill_forward(distances, available):
    """Blocks after a branch stopped (success or horizon) keep its last real value; [N,B] -> [N,B]."""
    out = np.array(distances, np.float64)
    for b in range(1, out.shape[1]):
        missing = ~available[:, b]
        out[missing, b] = out[missing, b-1]
    return out


def normalized(distances, threshold, switch_tau=.25):
    """Distances in units of the active goal's reference gap, as the T1 family uses."""
    return distances/max(threshold/switch_tau, 1e-8)


def suffix_max(values):
    return np.maximum.accumulate(values[:, ::-1], axis=1)[:, ::-1]


def base_scores(distances, threshold):
    """Hand-designed scores, lower is better; distances [N,B] already filled forward."""
    d = normalized(distances, threshold)
    stay = suffix_max(d)
    scores = {'min': d.min(1), 'end': d[:, -1], 'late4': d[:, -4:].mean(1),
              'stay': stay.min(1)}
    for w in WEIGHTS:
        scores[f'min+{w:g}end'] = d.min(1)+w*d[:, -1]
        scores[f'min+{w:g}late4'] = d.min(1)+w*d[:, -4:].mean(1)
        # Regret of leaving: the closest approach plus how far the branch moves away afterwards.
        scores[f'min+{w:g}leave'] = d.min(1)+w*(stay-d).max(1)
    return scores


def variant_scores(distances, threshold):
    """The integration-batch trajectory variants, through the planner's own selector."""
    import torch
    from assignment.training.planning.goal_actor import select_candidate
    tensor = torch.as_tensor(distances, dtype=torch.float32)
    return {name.lower(): select_candidate(tensor, mode, threshold).cost.numpy().astype(np.float64)
            for name, mode in (('T1', 'A4-32-T1'), ('T2', 'A4-32-T2'), ('T1-L4', 'A4-32-T1-L4'))}


def utility(success, end_count):
    return np.where(success, SUCCESS_UTILITY, 0)+end_count


def pick(score, executable):
    """Earliest minimum among executable candidates, like every planner selector."""
    return int(np.argmin(np.where(executable, score, np.inf)))


def decision_rows(path, scene, sample, split, variants=True, probe=False):
    """One dict per usable logged decision: outcomes plus the pick of every score under each source.

    probe=True also keeps the latents of PROBE_BLOCKS (float16) for the learned drop-risk probe.
    """
    rows = []
    with np.load(path) as data:
        arrays = {key: data[key] for key in SMALL}
        if probe:
            arrays.update(real=data['real'][:, :, PROBE_BLOCKS], imagined=data['imagined'][:, :, PROBE_BLOCKS],
                          current=data['current'], goals=data['goals'])
    for i in range(len(arrays['decision'])):
        executable = arrays['executable'][i]
        if executable.sum() < 2:
            continue
        available, threshold = arrays['available'][i], float(arrays['goal_threshold'][i])
        u = utility(arrays['success'][i], arrays['end_count'][i].astype(int))
        row = dict(scene=scene, sample=sample, split=split, decision=int(arrays['decision'][i]),
                   count_before=int(arrays['count_before'][i]), utility=u, executable=executable,
                   end_count=arrays['end_count'][i].astype(int), success=arrays['success'][i],
                   wm_pick=int(arrays['wm_pick'][i]), task_pick=int(arrays['task_pick'][i]), picks={}, nmin={})
        for source, key in (('true', 'true_distance'), ('wm', 'wm_distance')):
            values = arrays[key][i]
            filled = fill_forward(values, available) if source == 'true' else np.asarray(values, np.float64)
            scores = base_scores(filled, threshold)
            if variants:
                scores.update(variant_scores(filled, threshold))
            row['picks'][source] = {name: pick(score, executable) for name, score in scores.items()}
            row['nmin'][source] = scores['min']
        if probe:
            goal = arrays['goals'][int(arrays['active_index'][i])]
            row['probe'] = dict(real=arrays['real'][i], imagined=arrays['imagined'][i],
                                available=available[:, PROBE_BLOCKS],
                                label=arrays['block_count'][i][:, PROBE_BLOCKS] < row['count_before'],
                                goal=goal.astype(np.float16), current=arrays['current'][i].astype(np.float16),
                                final_goal=int(arrays['active_index'][i]) == len(arrays['goals'])-1)
        rows.append(row)
    return rows


# ---- learned drop-risk probe -------------------------------------------------------------------
# Is "the tower is lower than at decision time" visible in a block's latent, and does it survive
# the WM's prediction of that latent? A small MLP is trained on fit decisions, on real (v1) or on
# WM-predicted latents. final+<w>risk adds the risk only while the episode's final goal is active.
PROBE_BLOCKS = (3, 7, 11, 15)      # blocks 4, 8, 12 and 16
RISK_WEIGHTS = (.25, .5, 1., 2., 4., 8., 16.)
PROFILE_STRATA = (('0', 0, 0), ('1', 1, 1), ('2', 2, 2), ('3+', 3, 99))
PROFILE_WEIGHTS = (1., 4., 16.)


def probe_features(latents, goal, current):
    """[..., D] latents -> [..., 2D]: offset from the active goal and change since the decision."""
    latents = np.asarray(latents, np.float32)
    return np.concatenate([latents-np.asarray(goal, np.float32), latents-np.asarray(current, np.float32)], -1)


def probe_examples(rows, source='real', min_count=1):
    """Block-level examples from executable candidates at decisions with at least min_count boxes.

    With min_count=0, decisions with no box (where no drop is possible) add negatives.
    """
    features, labels = [], []
    for row in rows:
        p = row.get('probe')
        if p is None or row['count_before'] < min_count:
            continue
        keep = p['available'] & row['executable'][:, None]
        if keep.any():
            features.append(probe_features(p[source][keep], p['goal'], p['current']))
            labels.append(p['label'][keep])
    if not features:
        return np.zeros((0, 1), np.float32), np.zeros(0, bool)
    return np.concatenate(features), np.concatenate(labels)


def auc(scores, labels):
    """Mann-Whitney AUC with average ranks for ties; None when one class is missing."""
    scores, labels = np.asarray(scores, np.float64), np.asarray(labels, bool)
    positives, negatives = labels.sum(), (~labels).sum()
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores), np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j+1 < len(scores) and sorted_scores[j+1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j+1]] = (i+j)/2+1
        i = j+1
    return float((ranks[labels].sum()-positives*(positives+1)/2)/(positives*negatives))


def train_probe(features, labels, epochs=6, hidden=256, seed=0, batch=4096, min_steps=400):
    """Standardized two-layer MLP, class-balanced logistic loss. Returns predict(features) -> P(drop).

    Runs `epochs` passes, but at least `min_steps` minibatches so small datasets still converge.
    """
    import torch
    torch.manual_seed(seed)
    mean, std = features.mean(0), features.std(0)+1e-6
    x = torch.as_tensor((features-mean)/std, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.float32)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    positive = max(float(y.sum()), 1.)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y)-positive)/positive))
    generator = torch.Generator().manual_seed(seed)
    steps, done = max(min_steps, epochs*-(-len(x)//batch)), 0
    while done < steps:
        for index in torch.randperm(len(x), generator=generator).split(batch):
            optimizer.zero_grad()
            loss_fn(model(x[index])[:, 0], y[index]).backward()
            optimizer.step()
            done += 1
            if done >= steps:
                break
    model.eval()
    return probe_predictor(model, mean, std, hidden)


def probe_predictor(model, mean, std, hidden, logit_shift=0.):
    """predict(features) -> sigmoid(logit - logit_shift); logit_shift = log(pos_weight) calibrates a
    probe trained with the class-balanced loss."""
    import torch

    def predict(values):
        with torch.no_grad():
            logit = model(torch.as_tensor((values-mean)/std, dtype=torch.float32))[:, 0]
            return torch.sigmoid(logit-logit_shift).numpy()
    # Kept for --save-probe: the planner's DropRiskProbe rebuilds the same model from these.
    predict.model, predict.mean, predict.std, predict.hidden = model, mean, std, hidden
    predict.logit_shift = float(logit_shift)
    return predict


def save_probe(path, predict, meta):
    """Checkpoint for assignment/training/planning/drop_risk.py (A4-32-RISK* planner modes)."""
    from assignment.training.planning.drop_risk import save_probe as write
    write(path, predict.model.state_dict(), predict.mean, predict.std, predict.hidden, meta,
          logit_shift=getattr(predict, 'logit_shift', 0.))


def candidate_risk(row, predict, source):
    """Max predicted drop probability over the probe blocks; unreached real blocks hold the last value."""
    p = row['probe']
    n, blocks, dim = p[source].shape
    risk = predict(probe_features(p[source].reshape(-1, dim), p['goal'], p['current'])).reshape(n, blocks)
    if source == 'real':
        risk = fill_forward(np.where(p['available'], risk, np.nan), p['available'])
    return np.nan_to_num(risk, nan=0.).max(1)


def add_probe_scores(rows, predict):
    """min + w x risk under both sources: real latents with true distances, imagined with WM distances.

    final+<w>risk adds the risk only at decisions whose active goal is the episode's final goal.
    """
    for row in rows:
        if row.get('probe') is None:
            continue
        gate = bool(row['probe'].get('final_goal', False))
        row['probe']['risk'] = {}
        for source, latents in (('true', 'real'), ('wm', 'imagined')):
            risk = candidate_risk(row, predict, latents)
            row['probe']['risk'][source] = risk
            row['picks'][source]['risk'] = pick(risk, row['executable'])
            for w in RISK_WEIGHTS:
                row['picks'][source][f'min+{w:g}risk'] = pick(row['nmin'][source]+w*risk, row['executable'])
                row['picks'][source][f'final+{w:g}risk'] = pick(row['nmin'][source]+(w*risk if gate else 0.),
                                                                row['executable'])


def risk_profile(rows):
    """Per box-count stratum, on WM distances: the risk the WM's own pick carries (a false alarm where
    no box can be lost) and how often each weight overrides that pick, ungated and final-gated."""
    out = {}
    for label, lo, hi in PROFILE_STRATA:
        part = [r for r in rows if r.get('probe') is not None and 'risk' in r['probe']
                and lo <= r['count_before'] <= hi]
        if not part:
            continue
        mins = [r['picks']['wm']['min'] for r in part]
        out[label] = dict(
            decisions=len(part),
            final_goal_share=float(np.mean([bool(r['probe'].get('final_goal', False)) for r in part])),
            min_pick_risk=float(np.mean([r['probe']['risk']['wm'][m] for r, m in zip(part, mins)])),
            min_pick_drop_rate=float(np.mean([r['end_count'][m] < r['count_before'] for r, m in zip(part, mins)])),
            override={f'{prefix}+{w:g}risk': float(np.mean([r['picks']['wm'][f'{prefix}+{w:g}risk'] != m
                                                             for r, m in zip(part, mins)]))
                      for prefix in ('min', 'final') for w in PROFILE_WEIGHTS})
    return out


def probe_stage(rows, train_source='real', min_count=1, calibrate=False):
    """Train on fit, report block- and candidate-level AUC on heldout, then add risk scores to every row.

    The heldout AUCs always use decisions with at least one box, whatever the training population.
    calibrate=True shifts the logit by log(pos_weight) of the fit set (AUCs are unchanged).
    """
    fit = [r for r in rows if r['split'] == 'fit']
    held = [r for r in rows if r['split'] == 'heldout']
    x, y = probe_examples(fit, train_source, min_count)
    if len(y) == 0 or y.all() or not y.any():
        return dict(trained=False, reason='fit split lacks both drop and no-drop blocks')
    predict = train_probe(x, y)
    shift = float(np.log((len(y)-y.sum())/y.sum())) if calibrate else 0.
    if calibrate:
        predict = probe_predictor(predict.model, predict.mean, predict.std, predict.hidden, shift)
    result = dict(trained=True, train_source=train_source, min_count=min_count, logit_shift=shift,
                  fit_blocks=int(len(y)), fit_positive_rate=float(y.mean()))
    for source in ('real', 'imagined'):
        hx, hy = probe_examples(held, source)
        result[f'heldout_block_auc_{source}'] = auc(predict(hx), hy) if len(hy) else None
        scores, labels = [], []
        for row in held:
            if row.get('probe') is None or row['count_before'] < 1:
                continue
            risk = candidate_risk(row, predict, source)
            keep = row['executable']
            scores += risk[keep].tolist()
            labels += (row['end_count'][keep] < row['count_before']).tolist()
        result[f'heldout_candidate_drop_auc_{source}'] = auc(scores, labels) if labels else None
    result['heldout_blocks'] = int(len(probe_examples(held)[1]))
    add_probe_scores(rows, predict)
    result['heldout_risk_profile'] = risk_profile(held)
    result['_predict'] = predict
    return result


def metrics(rows, source, name):
    """Outcome of each score's pick, relative to the best executable candidate."""
    if not rows:
        return None
    regret, best, drop, miss, final = [], [], [], [], []
    for row in rows:
        u, chosen = row['utility'], row['picks'][source][name]
        top = u[row['executable']].max()
        regret.append(top-u[chosen])
        best.append(u[chosen] == top)
        drop.append(row['end_count'][chosen] < row['count_before'])
        miss.append(bool(row['success'][row['executable']].any()) and not row['success'][chosen])
        final.append(row['end_count'][chosen])
    informative = [len(set(r['utility'][r['executable']].tolist())) > 1 for r in rows]
    picked = [g for g, keep in zip(best, informative) if keep]
    return dict(decisions=len(rows), informative=int(sum(informative)), mean_regret=float(np.mean(regret)),
                best_rate_informative=float(np.mean(picked)) if picked else None,
                drop_rate=float(np.mean(drop)), success_misses=int(sum(miss)), mean_end_count=float(np.mean(final)))


def paired_scene_bootstrap(rows, source, name, reference, draws=2000, seed=0):
    """Scene-resampled 95% interval of mean regret(name) - regret(reference) on the same decisions."""
    scenes = sorted({r['scene'] for r in rows})
    if len(scenes) < 2:
        return None
    per = {s: [] for s in scenes}
    for row in rows:
        u, top = row['utility'], row['utility'][row['executable']].max()
        per[row['scene']].append((top-u[row['picks'][source][name]])-(top-u[row['picks'][source][reference]]))
    sums = np.array([sum(per[s]) for s in scenes], np.float64)
    counts = np.array([len(per[s]) for s in scenes], np.float64)
    index = np.random.default_rng(seed).integers(len(scenes), size=(draws, len(scenes)))
    means = sums[index].sum(1)/counts[index].sum(1)
    return dict(difference=float(sums.sum()/counts.sum()), ci95=np.quantile(means, [.025, .975]).tolist())


def screen(rows, sources=('true', 'wm')):
    names = list(rows[0]['picks']['true']) if rows else []
    result = {}
    for split in ('fit', 'heldout'):
        part = [r for r in rows if r['split'] == split]
        result[split] = {}
        for source in sources:
            table = {}
            for name in names:
                table[name] = {label: metrics([r for r in part if lo <= r['count_before'] <= hi], source, name)
                               for label, lo, hi in STRATA}
                table[name]['vs_min'] = paired_scene_bootstrap(part, source, name, 'min')
            result[split][source] = table
    # Each weighted family's weight is chosen on fit (lowest mean regret), reported on heldout. The
    # true-distance choice is the original rule; the WM-distance choice is what a planner would face.
    families = {family: [f'min+{w:g}{family}' for w in WEIGHTS] for family in ('end', 'late4', 'leave')}
    families.update(risk=[f'min+{w:g}risk' for w in RISK_WEIGHTS],
                    final_risk=[f'final+{w:g}risk' for w in RISK_WEIGHTS])
    for key, source in (('chosen_on_fit', 'true'), ('chosen_on_fit_wm', 'wm')):
        chosen = {}
        for family, candidates in families.items():
            fit = {name: result['fit'][source][name]['all']['mean_regret'] for name in candidates
                   if result['fit'][source].get(name, {}).get('all')}
            if fit:
                chosen[family] = min(fit, key=fit.get)
        result[key] = chosen
    return result


def load(folder, plan, probe=False):
    folder = Path(folder)
    split_of = {scene: split for split in ('fit', 'heldout') for scene in plan['scene_splits'][split]}
    rows, episodes = [], []
    for episode in sorted(folder.glob('A4-32-BRANCH-LOG/episodes/*/episode.json')):
        info = json.loads(episode.read_text(encoding='utf-8'))
        scene, sample = info['scene_seed'], info['sample_seed']
        episodes.append(dict(scene=scene, sample=sample, split=split_of.get(scene), success=info['success'],
                             peak=info['peak_boxes'], final=info['final_boxes']))
        rows += decision_rows(episode.parent/'branches.npz', scene, sample, split_of.get(scene), probe=probe)
    return rows, episodes


def sanity(rows):
    """The WM min score must reproduce the logged A4-32 pick at every decision."""
    mismatched = [(r['scene'], r['sample'], r['decision']) for r in rows if r['picks']['wm']['min'] != r['wm_pick']]
    return dict(decisions=len(rows), wm_min_reproduces_a4_32_pick=not mismatched, mismatches=mismatched[:20])


def report(result, check, episodes, probe=None):
    lines = ['# Score screen on A4-32-BRANCH-LOG decisions', '',
             f"Episodes: {len(episodes)}; decisions with at least two executable candidates: {check['decisions']}. "
             f"WM `min` reproduces the logged A4-32 pick: {check['wm_min_reproduces_a4_32_pick']}.", '',
             'Regret = utility of the best executable candidate minus that of the pick '
             f'(utility = {SUCCESS_UTILITY} x success + tower count at branch end). '
             'Intervals: scene bootstrap of the regret difference to `min` on the same decisions.', '',
             f"Weights chosen on fit (true distances): {result['chosen_on_fit']}", '',
             f"Weights chosen on fit (WM distances): {result.get('chosen_on_fit_wm')}", '']
    if probe:
        source = probe.get('train_source', 'real')
        population = 'all decisions' if probe.get('min_count', 1) == 0 else 'decisions with at least one box'
        shift = probe.get('logit_shift') or 0.
        calibration = f' Outputs calibrated: logit - {shift:.3f}.' if shift else ''
        lines += ['## Drop-risk probe', '', f'Trained on fit {source} latents (blocks 4/8/12/16 of executable '
                  f'candidates at {population}); label: tower count at the block end below the count at the '
                  f'decision.{calibration} Heldout AUC (decisions with at least one box):', '',
                  '| Level | Real latents | WM-predicted latents |', '| --- | ---: | ---: |']
        for level, key in (('block', 'heldout_block_auc'), ('candidate (drop by branch end)', 'heldout_candidate_drop_auc')):
            values = [probe.get(f'{key}_{s}') for s in ('real', 'imagined')]
            lines.append(f'| {level} | ' + ' | '.join('n/a' if v is None else f'{v:.3f}' for v in values) + ' |')
        lines += ['', f"Fit blocks {probe.get('fit_blocks')}, positive rate {probe.get('fit_positive_rate')}; "
                  f"heldout blocks {probe.get('heldout_blocks')}." if probe.get('trained') else
                  f"Probe not trained: {probe.get('reason')}", '']
        profile = probe.get('heldout_risk_profile') or {}
        if profile:
            names = [f'{p}+{w:g}risk' for p in ('min', 'final') for w in PROFILE_WEIGHTS]
            lines += ['Heldout risk profile by boxes down (WM distances): the risk the probe gives the WM min '
                      'pick, how often that pick really drops, and how often each score overrides it.', '',
                      '| Boxes | Decisions | Final goal | Min-pick risk | Min-pick drop | '
                      + ' | '.join(f'`{n}`' for n in names) + ' |',
                      '| --- |' + ' ---: |'*(4+len(names))]
            for label, s in profile.items():
                lines.append(f"| {label} | {s['decisions']} | {s['final_goal_share']:.2f} | {s['min_pick_risk']:.3f} | "
                             f"{s['min_pick_drop_rate']:.3f} | "
                             + ' | '.join(f"{s['override'][n]:.2f}" for n in names) + ' |')
            lines.append('')
    for source in ('true', 'wm'):
        table = result['heldout'][source]
        lines += [f'## Heldout scenes, {source} distances', '',
                  '| Score | Mean regret | vs min [95% CI] | Best (informative) | Drop rate | Count 3+ regret | Count 3+ drop |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for name, row in sorted(table.items(), key=lambda item: item[1]['all']['mean_regret'] if item[1]['all'] else 9e9):
            if not row['all']:
                continue
            vs = row['vs_min']
            late = row['count3+'] or {}
            interval = f"{vs['difference']:+.3f} [{vs['ci95'][0]:+.3f}, {vs['ci95'][1]:+.3f}]" if vs else 'n/a'
            best = row['all']['best_rate_informative']
            lines.append(f"| `{name}` | {row['all']['mean_regret']:.3f} | {interval} | "
                         f"{best:.3f} | {row['all']['drop_rate']:.3f} | "
                         f"{late.get('mean_regret', float('nan')):.3f} | {late.get('drop_rate', float('nan')):.3f} |"
                         if best is not None else
                         f"| `{name}` | {row['all']['mean_regret']:.3f} | {interval} | n/a | {row['all']['drop_rate']:.3f} | | |")
        lines.append('')
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--probe', action='store_true', help='Also train and screen the learned drop-risk probe')
    parser.add_argument('--save-probe', type=Path, help='With --probe: write the trained probe checkpoint here')
    parser.add_argument('--probe-source', choices=('real', 'imagined'), default='real',
                        help='Latents the probe is trained on (default real, as v1)')
    parser.add_argument('--probe-min-count', type=int, choices=(0, 1), default=1,
                        help='Train on decisions with at least this many boxes (default 1, as v1)')
    parser.add_argument('--probe-calibrate', action='store_true',
                        help='Prior-correct the probe output for its class-balanced loss (not in v1)')
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    rows, episodes = load(args.folder, plan, probe=args.probe)
    if not rows:
        raise SystemExit('No BRANCH-LOG decisions found')
    check = sanity(rows)
    probe = probe_stage(rows, args.probe_source, args.probe_min_count, args.probe_calibrate) if args.probe else None
    predict = probe.pop('_predict', None) if probe else None
    if args.save_probe:
        if predict is None:
            raise SystemExit('--save-probe needs a trained probe')
        args.save_probe.parent.mkdir(parents=True, exist_ok=True)
        save_probe(args.save_probe, predict, dict(
            trained_on=(f'fit split {args.probe_source} latents (blocks 4/8/12/16, executable candidates, '
                        f'decisions with >={args.probe_min_count} boxes)'
                        + (', prior-corrected output' if args.probe_calibrate else '')),
            branch_log=str(args.folder.resolve()), plan=str(args.plan.resolve()),
            plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
            seed=0, epochs=6, hidden=predict.hidden, **probe))
    result = screen(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'screen.json').write_text(json.dumps(dict(sanity=check, episodes=episodes, probe=probe, result=result),
                                                   indent=1, allow_nan=False)+'\n', encoding='utf-8')
    text = report(result, check, episodes, probe)
    (args.out/'SCREEN.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
