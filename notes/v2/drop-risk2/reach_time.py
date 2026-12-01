"""When is four boxes first reached, and how many steps are left to hold it? Read from the evidence bundles.

    python notes/v2/drop-risk2/reach_time.py notes/v2/drop-risk2/evidence/drop-risk2-evidence-600.tar.gz \
        notes/v2/drop-risk/evidence/drop-risk-evidence-480.tar.gz
"""
import json
import sys
import tarfile
from statistics import mean

HORIZON = 1795


def load(bundle, root):
    out = {}
    with tarfile.open(bundle) as t:
        for m in t.getmembers():
            if m.name.endswith('/episode.json'):
                parts = m.name.split('/')
                g = parts[parts.index(root)+1]
                e = json.loads(t.extractfile(m).read())
                out.setdefault(g, {})[(e['scene_seed'], e['sample_seed'])] = e
    return out


now = load(sys.argv[1], 'drop-risk2')
prev = load(sys.argv[2], 'drop-risk')
for g, runs in [('A4-32-FRISK4', now), ('A4-32-FRISK16', now), ('A4-32-RISK16-V2', now), ('A4-32-FRISK4-V2', now),
                ('A4-32-RISK4', prev), ('A4-32-RISK16', prev)]:
    b, e = runs['A4-32'], runs[g]
    both = [k for k in b if b[k]['peak_boxes'] == 4 and e[k]['peak_boxes'] == 4]
    tb = [b[k]['first_reach_step']['4'] for k in both]
    te = [e[k]['first_reach_step']['4'] for k in both]
    later = sum(y > x for x, y in zip(tb, te))
    print(f'{g:16s} both {len(both):2d}: first reach 4 at step A4-32 {mean(tb):6.0f}, group {mean(te):6.0f} '
          f'(group later in {later}/{len(both)}); steps left A4-32 {mean(HORIZON-x for x in tb):5.0f}, group {mean(HORIZON-x for x in te):5.0f}')
    for label, d in (('A4-32', b), (g, e)):
        ks = [k for k in d if d[k]['peak_boxes'] == 4]
        kept = [k for k in ks if d[k]['final_boxes'] == 4]
        lost = [k for k in ks if d[k]['final_boxes'] < 4]
        f = lambda xs: f"{mean(HORIZON-d[k]['first_reach_step']['4'] for k in xs):5.0f}" if xs else '  -  '
        print(f'    {label:16s} reached 4 in {len(ks):2d}: kept {len(kept):2d} (steps left {f(kept)}), lost {len(lost):2d} (steps left {f(lost)})')
