"""Branch ranking test, scoring: does a WM's imagination rank a decision's candidates by their real collapse?

Input: branch_rank.py episodes. For each family (WMs sharing one encoder) a count probe (MLP, real latent -> `no_hand`
0..4, as in evaluate_wm.py) is trained on the real latents of the diagnostic episodes of the train split
(--probe-data, split_of(scene, .3) == 'train'); the branch scenes are the test split, so no scene is shared.

Per executable candidate (no physics error before its first block ends):
- label: a persistent `no_hand` drop (evaluate_wm.persistent_drops) in the sequence decision state, block 1..16
  ends (blocks after a branch stopped at official success or the budget keep the last value);
- score: drop_score(E(anchor), E(latents of blocks 1..16)), the largest fall of the probe's expected count, along
  - imag_<wm>: that WM's imagination of the candidate,
  - real_<family>: the real branch frames (upper bound for the probe);
  a state-only score gives every candidate of a decision the same value, i.e. within-decision AUC 0.5.

Metrics:
1. Within-decision AUC on mixed decisions (at least one dropping and one non-dropping candidate): the AUC among the
   decision's candidates, averaged over decisions (primary), and pooled over all within-decision pairs. 95% scene
   bootstrap intervals, also for the difference of each finetuned WM to its original (same decisions).
2. Selection on all branched decisions, judged by the picked candidate's real branch:
   - D-32: the planner's own pick (minimum imagined goal distance);
   - risk filter (pre-registered): among candidates with score < --risk-threshold boxes, the D-32 order; if none,
     the lowest score;
   - random (mean over candidates) and best (a non-dropping candidate if any, D-32 order).
   Reported: drop rate, mean end count (benchmark rule), mean end `no_hand`, official success inside the branch,
   and how often the pick changes.

  python notes/v3/wm-collapse/rank_branches.py <branch dir> --probe-data <control-d1-random> \
      --family ref=<smwm-c3> --family control=<wm.pt> --pairs ref:ref-ft control:control-ft --out <report.json>
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from evaluate_wm import H, drop_score, mlp, persistent_drops, split_of, train


def fill_forward(values):
    """[N, H] with -1 where unreached -> last reached value (the first block is reached for executable rows)."""
    out = values.astype(np.int64).copy()
    for b in range(1, out.shape[1]):
        missing = out[:, b] < 0
        out[missing, b] = out[missing, b-1]
    return out


def within_auc(score, label):
    """AUC among one decision's candidates; None unless both classes are present."""
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None, 0, 0.
    diff = pos[:, None]-neg[None, :]
    correct = (diff > 0).sum()+.5*(diff == 0).sum()
    return float(correct/diff.size), diff.size, float(correct)


def train_probe(family, model_path, data, steps, device):
    from assignment.training.training.jepa import amp_dtype, load_model
    model, _ = load_model(model_path, device)
    zs, ys = [], []
    for f in sorted((data/'episodes').glob('*.npz')):
        with np.load(f) as d:
            if split_of(json.loads(str(d['summary']))['scene_seed'], .3) != 'train':
                continue
            frames = torch.from_numpy(d['frames']).to(device)
            ys.append(d['dec_no_hand'].astype(int).clip(0, 4))
        with torch.inference_mode(), torch.autocast('cuda', amp_dtype()):
            zs.append(torch.cat([model.encode(frames[j:j+256, None])[:, 0].float()
                                 for j in range(0, len(frames), 256)]).clone())
    z = torch.cat(zs)
    mu, sd = z.mean(0), z.std(0)+1e-6
    y = torch.from_numpy(np.concatenate(ys)).to(device)
    probe = train(mlp(z.size(1), 5).to(device), (z-mu)/sd, y, nn.functional.cross_entropy, steps, device)
    values = torch.arange(5, device=device, dtype=torch.float32)

    def expected(latents):
        x = torch.from_numpy(np.asarray(latents, np.float32)).to(device)
        shape = x.shape[:-1]
        with torch.no_grad():
            e = (probe((x.reshape(-1, x.size(-1))-mu)/sd).softmax(-1)*values).sum(-1)
        return e.reshape(shape).cpu().numpy()
    print(f'probe {family}: {len(z)} train frames from {len(zs)} episodes', flush=True)
    return expected


def family_of(name, families):
    """WM names are '<family>' or '<family>-<suffix>' (branch_rank.py --family)."""
    for family in families:
        if name == family or name.startswith(family+'-'):
            return family
    raise ValueError(f'WM {name} belongs to no probe family')


def bootstrap(per_scene, fn, n=2000, seed=0):
    """per_scene: list of per-scene items; fn(items) -> value. 95% percentile interval."""
    rng = np.random.default_rng(seed)
    values = [fn([per_scene[i] for i in rng.integers(len(per_scene), size=len(per_scene))]) for _ in range(n)]
    values = [v for v in values if v is not None and np.isfinite(v)]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', type=Path)
    p.add_argument('--probe-data', type=Path, required=True)
    p.add_argument('--family', action='append', required=True, help='family=<WM path whose encoder it uses>')
    p.add_argument('--pairs', nargs='*', default=[], help='original:finetuned WM names to difference')
    p.add_argument('--probe-steps', type=int, default=3000)
    p.add_argument('--risk-threshold', type=float, default=.5)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    device = torch.device('cuda')
    torch.manual_seed(0)
    probes = {}
    for item in args.family:
        family, path = item.split('=', 1)
        probes[family] = train_probe(family, path, args.probe_data, args.probe_steps, device)

    decisions = []   # one dict per branched decision
    t0 = time.time()
    files = sorted(f for f in (args.data/'episodes').glob('*.npz') if '.tmp' not in f.name)
    for f in files:
        with np.load(f) as d:
            summary = json.loads(str(d['summary']))
            if 'decision' not in d.files:
                continue
            fields = {k: d[k] for k in d.files if k != 'summary'}
        names = [k[5:] for k in fields if k.startswith('imag_')]
        for b in range(len(fields['decision'])):
            executable = (fields['block_no_hand'][b, :, 0] >= 0) & ~(fields['error'][b] & (fields['executed'][b] < 5))
            no_hand = fill_forward(fields['block_no_hand'][b])
            count = fill_forward(fields['block_count'][b])
            seq = np.concatenate([np.full((len(no_hand), 1), int(fields['dec_no_hand'][b])), no_hand], 1)
            label = np.array([persistent_drops(s)[1:].any() for s in seq])
            row = dict(scene=summary['scene_seed'], executable=executable, label=label, end_no_hand=no_hand[:, -1],
                       end_count=count[:, -1], success=fields['success'][b], pick=int(fields['pick'][b]),
                       distance=fields['wm_min_distance'][b], dec_no_hand=int(fields['dec_no_hand'][b]), score={})
            for family, expected in probes.items():
                e0 = float(expected(fields[f'anchor_{family}'][b][None])[0])
                real = fields[f'real_{family}'][b].astype(np.float32)
                filled = real.copy()
                for blk in range(1, H):
                    missing = np.isnan(filled[:, blk, 0])
                    filled[missing, blk] = filled[missing, blk-1]
                ok = ~np.isnan(filled[:, 0, 0])
                er = np.zeros((len(real), H), np.float32)
                er[ok] = expected(filled[ok])
                row['score'][f'real_{family}'] = drop_score(np.full(len(er), e0), er)
                row['e0_'+family] = e0
            for name in names:
                family = family_of(name, probes)
                ei = probes[family](fields[f'imag_{name}'][b].astype(np.float32))
                row['score'][f'imag_{name}'] = drop_score(np.full(len(ei), row['e0_'+family]), ei)
            decisions.append(row)
        print(f'scored {f.name}: {len(decisions)} decisions, {time.time()-t0:.0f} s', flush=True)
    if not decisions:
        raise ValueError('No branched decisions')
    sources = list(decisions[0]['score'])
    scenes = sorted({d['scene'] for d in decisions})

    # 1. Within-decision ranking on mixed decisions.
    mixed = [d for d in decisions if d['label'][d['executable']].any() and (~d['label'][d['executable']]).any()]
    report = dict(data=str(args.data), episodes=len(files), scenes=len(scenes), decisions=len(decisions),
                  executable_candidates=int(sum(d['executable'].sum() for d in decisions)),
                  dropping_candidates=int(sum((d['label'] & d['executable']).sum() for d in decisions)),
                  mixed_decisions=len(mixed),
                  decisions_by_no_hand={str(k): sum(d['dec_no_hand'] == k for d in decisions) for k in range(5)},
                  mixed_by_no_hand={str(k): sum(d['dec_no_hand'] == k for d in mixed) for k in range(5)},
                  ranking={}, selection={})
    for d in mixed:
        m = d['executable']
        d['auc'] = {s: within_auc(d['score'][s][m], d['label'][m]) for s in sources}
    by_scene = {s: [d for d in mixed if d['scene'] == s] for s in scenes}
    groups = [g for g in by_scene.values() if g]

    def mean_auc(source):
        return lambda items: (float(np.mean([d['auc'][source][0] for g in items for d in g]))
                              if any(items) else None)

    def pooled(source):
        return lambda items: (sum(d['auc'][source][2] for g in items for d in g) /
                              max(sum(d['auc'][source][1] for g in items for d in g), 1))
    for s in sources:
        report['ranking'][s] = dict(mean_within_auc=mean_auc(s)(groups), mean_ci=bootstrap(groups, mean_auc(s)),
                                    pooled_pair_auc=pooled(s)(groups), pooled_ci=bootstrap(groups, pooled(s)))
    for pair in args.pairs:
        a, b = pair.split(':')
        fn = (lambda items, a=a, b=b: float(np.mean([d['auc'][f'imag_{b}'][0]-d['auc'][f'imag_{a}'][0]
                                                     for g in items for d in g])) if any(items) else None)
        report['ranking'][f'imag_{b} - imag_{a}'] = dict(mean_within_auc=fn(groups), mean_ci=bootstrap(groups, fn))

    # 2. Selection on all decisions with an executable candidate.
    def judge(rule):
        rows = []
        for d in decisions:
            m = d['executable']
            if not m.any():
                continue
            pick = rule(d, m)
            rows.append(None if pick is None else dict(
                scene=d['scene'], drop=bool(d['label'][pick]), end_count=int(d['end_count'][pick]),
                end_no_hand=int(d['end_no_hand'][pick]), success=bool(d['success'][pick]), changed=pick != d['pick']))
        kept = [r for r in rows if r is not None]
        out = {k: float(np.mean([r[k] for r in kept])) for k in ('drop', 'end_count', 'end_no_hand', 'success',
                                                                    'changed')}
        out['decisions'] = len(kept)
        return out, rows   # rows stay aligned with the decisions (None where the rule has no pick)

    def d32(d, m):
        return d['pick'] if m[d['pick']] else None

    def ordered(d, m):
        return [int(i) for i in np.argsort(np.where(m, d['distance'], np.inf), kind='stable') if m[i]]

    def best(d, m):
        safe = [i for i in ordered(d, m) if not d['label'][i]]
        return safe[0] if safe else ordered(d, m)[0]

    def risk_rule(source):
        def rule(d, m):
            score = d['score'][source]
            eligible = [i for i in ordered(d, m) if score[i] < args.risk_threshold]
            return eligible[0] if eligible else int(np.argmin(np.where(m, score, np.inf)))
        return rule
    base, base_rows = judge(d32)
    report['selection']['D-32'] = base
    report['selection']['best'] = judge(best)[0]
    report['selection']['random'] = dict(
        drop=float(np.mean([d['label'][d['executable']].mean() for d in decisions if d['executable'].any()])),
        end_count=float(np.mean([d['end_count'][d['executable']].mean() for d in decisions if d['executable'].any()])))
    for s in sources:
        out, rows = judge(risk_rule(s))
        paired = {sc: [] for sc in scenes}
        for r0, r1 in zip(base_rows, rows):
            if r0 is None or r1 is None:
                continue
            paired[r0['scene']].append((r1['drop']-r0['drop'], r1['end_count']-r0['end_count']))
        items = [v for v in paired.values() if v]
        out['drop_minus_d32'] = out['drop']-base['drop']
        out['drop_minus_d32_ci'] = bootstrap(items, lambda it: np.mean([x[0] for g in it for x in g]))
        out['end_count_minus_d32'] = out['end_count']-base['end_count']
        out['end_count_minus_d32_ci'] = bootstrap(items, lambda it: np.mean([x[1] for g in it for x in g]))
        report['selection'][f'risk<{args.risk_threshold}:{s}'] = out

    print(json.dumps({k: v for k, v in report.items() if k not in ('ranking', 'selection')}), flush=True)
    def fmt(x):
        return 'n/a' if x is None or not np.isfinite(x) else f'{x:.3f}'
    for s, v in report['ranking'].items():
        print(f'ranking {s:28s} mean within-decision AUC {fmt(v["mean_within_auc"])} {v["mean_ci"]}'
              + (f' | pooled {fmt(v["pooled_pair_auc"])} {v["pooled_ci"]}' if 'pooled_pair_auc' in v else ''))
    for s, v in report['selection'].items():
        print(f'selection {s:34s} ' + json.dumps({k: (round(x, 4) if isinstance(x, float) else x)
                                                  for k, x in v.items()}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
