"""Per-seed and paired episode breakdown of the oracle run, read from the evidence bundle.

    python notes/v2/oracle/analyze_episodes.py notes/v2/oracle/evidence/oracle-r3-evidence-180.tar.gz

Uses only the 180 episode.json records in the bundle; the group aggregates and bootstrap intervals
are in RESULTS.md (scripts/report_oracle.py on summary.json).
"""
import collections
import json
import sys
import tarfile

GROUPS = ('A4-32', 'A4-32-ORACLE-LATENT', 'A4-32-ORACLE-TASK')
SEEDS = (0, 2, 3)


def load(bundle):
    episodes = {}
    with tarfile.open(bundle) as tar:
        for member in tar.getmembers():
            if member.name.endswith('/episode.json'):
                e = json.load(tar.extractfile(member))
                episodes[(e['mode'], e['scene_seed'], e['sample_seed'])] = e
    return episodes


def main(bundle):
    ep = load(bundle)
    pairs = sorted({(scene, seed) for _, scene, seed in ep})
    scenes = sorted({scene for scene, _ in pairs})
    assert all((g,)+k in ep for g in GROUPS for k in pairs), 'every group must cover every scene/seed'
    print(f'{len(ep)} episodes, {len(pairs)} scene/seed pairs, {len(scenes)} scenes')

    print('\nPer seed: success, mean peak, mean final')
    for g in GROUPS:
        cells = []
        for seed in SEEDS:
            es = [ep[(g, s, k)] for s, k in pairs if k == seed]
            cells.append(f"seed {seed}: {sum(e['success'] for e in es)}/{len(es)}, "
                         f"{sum(e['peak_boxes'] for e in es)/len(es):.2f}, {sum(e['final_boxes'] for e in es)/len(es):.2f}")
        print(f'  {g}: ' + ' | '.join(cells))

    print('\nPaired episodes, first group vs second: (better, tie, worse)')
    for a, b in ((GROUPS[1], GROUPS[0]), (GROUPS[2], GROUPS[0]), (GROUPS[2], GROUPS[1])):
        row = []
        for field in ('peak_boxes', 'final_boxes', 'success'):
            d = [ep[(a,)+k][field] - ep[(b,)+k][field] for k in pairs]
            row.append(f'{field} {(sum(x > 0 for x in d), sum(x == 0 for x in d), sum(x < 0 for x in d))}')
        scene_sum = [sum(ep[(a, s, k)]['final_boxes'] - ep[(b, s, k)]['final_boxes'] for k in SEEDS) for s in scenes]
        row.append(f'scenes by summed final {(sum(x > 0 for x in scene_sum), sum(x == 0 for x in scene_sum), sum(x < 0 for x in scene_sum))}')
        print(f'  {a} vs {b}: ' + '; '.join(row))

    print('\nReached four boxes without official success: count and final-box distribution')
    for g in GROUPS:
        es = [ep[(g,)+k] for k in pairs if ep[(g,)+k]['peak_boxes'] == 4 and not ep[(g,)+k]['success']]
        print(f'  {g}: {len(es)} {dict(sorted(collections.Counter(e["final_boxes"] for e in es).items()))}')

    print('\nOracle episodes: wall hours per episode (mean, max), full-length episodes')
    for g in GROUPS[1:]:
        es = [ep[(g,)+k] for k in pairs]
        print(f"  {g}: {sum(e['seconds'] for e in es)/len(es)/3600:.2f}, {max(e['seconds'] for e in es)/3600:.2f}, "
              f"{sum(e['steps'] >= 1795 for e in es)}/{len(es)}")


if __name__ == '__main__':
    main(sys.argv[1])
