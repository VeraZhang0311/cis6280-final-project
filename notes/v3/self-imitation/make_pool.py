"""v3 self-imitation scene pool: new reference-goal scenes, the official val scenes, and a protected 10%.

    python notes/v3/self-imitation/make_pool.py candidates --out <dir>     # chunk seed lists for goals.py
    python notes/v3/self-imitation/make_pool.py pool --goals-dir <dir> --official-goals <goals.npz> --out <dir>

Candidates are the first CANDIDATES val-split seeds from START_SEED, in chunks of CHUNK. This range is disjoint
from the teacher data (400000-419999), A5 (0-197) and the official benchmark seeds (100000-101075). Test-split
seeds are never used.

Pool: the official val scenes plus the first NEW candidates whose scripted reference reached all four stages
(all of them if fewer reach four stages).

Protected scenes (PROTECTED_FRACTION of the pool) are drawn by a fixed hash from the clean scenes. Clean means
every pool scene except the 20 development and 20 earlier v1.1-validation scenes, which earlier work used.
Protected scenes are never collected on, trained on or used to tune anything; they are evaluated at the end.
Every other pool scene is a working scene.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

START_SEED = 600000
CANDIDATES = 1040
CHUNK = 104
NEW = 1000
PROTECTED_FRACTION = .1
SALT = 'v3-protected-v1'
ROOT = Path(__file__).resolve().parents[3]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidates(out):
    from assignment.training.data.signals import scene_split
    seeds, seed = [], START_SEED
    while len(seeds) < CANDIDATES:
        if scene_split(seed) == 'val':
            seeds.append(seed)
        seed += 1
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(0, CANDIDATES, CHUNK):
        name = f'chunk-{i//CHUNK:02d}'
        (out/f'{name}.json').write_text(json.dumps(dict(scene_seeds=seeds[i:i+CHUNK]))+'\n')
        names.append(name)
    print(json.dumps(dict(candidates=len(seeds), first=seeds[0], last=seeds[-1], chunks=names)))


def protected_order(seed):
    return hashlib.sha256(f'{SALT}/{int(seed)}'.encode()).hexdigest()


def pool(goals_dir, official_goals, out):
    used_meta = json.loads((ROOT/'notes/v2/a5/reserved-scenes-provenance.json').read_text(encoding='utf-8'))
    development = used_meta['excluded_development']
    v11 = used_meta['excluded_previous_v11_validation']
    reserved_v2 = used_meta['scene_seeds']
    with np.load(official_goals) as f:
        official = f['seeds'].tolist()
    if not set(development+v11+reserved_v2) <= set(official):
        raise ValueError('Development, v1.1 and v2 reserved scenes must be official val scenes')
    sources, reached, failed = {}, [], []
    for path in sorted(Path(goals_dir).glob('chunk-*/goals.npz')):
        with np.load(path) as f:
            seeds, steps = f['seeds'].tolist(), f['steps']
        for seed, ok in zip(seeds, steps[:, -1] >= 0):
            sources[seed] = path
            (reached if ok else failed).append(seed)
    reached.sort()
    # Up to NEW scenes; when fewer candidates reach four stages, all of them are used (recorded below).
    new = reached[:NEW]
    for seed in official:
        sources[seed] = Path(official_goals)
    scenes = sorted(official+new)
    clean = [s for s in scenes if s not in set(development+v11)]
    count = round(PROTECTED_FRACTION*len(scenes))
    protected = sorted(sorted(clean, key=protected_order)[:count])
    working = [s for s in scenes if s not in set(protected)]
    out.mkdir(parents=True, exist_ok=True)
    units = {}
    for kind, members in (('working', working), ('protected', protected)):
        by_file = {}
        for seed in members:
            by_file.setdefault(sources[seed], []).append(seed)
        for path, seeds in sorted(by_file.items(), key=lambda item: str(item[0])):
            name = f'{kind}-{"official" if path == Path(official_goals) else path.parent.name}'
            (out/f'{name}.json').write_text(json.dumps(dict(scene_seeds=sorted(seeds), goals=str(path.resolve()),
                                                            goals_sha256=sha256(path)))+'\n')
            units.setdefault(kind, []).append(dict(name=name, scenes=len(seeds)))
    summary = dict(
        schema='v3-self-imitation-pool-v1', salt=SALT, start_seed=START_SEED, candidates=CANDIDATES,
        candidates_reaching_four=len(reached), candidates_failing=sorted(failed), new_target=NEW, new_scenes=len(new),
        official_scenes=len(official), pool=len(scenes), clean=len(clean), protected_count=len(protected),
        working_count=len(working), protected=protected, working=working,
        protected_by_origin=dict(new=sum(s in set(new) for s in protected),
                                 official_v2_reserved=sum(s in set(reserved_v2) for s in protected),
                                 official_other=sum(s in set(official) and s not in set(reserved_v2) for s in protected)),
        working_includes=dict(development=len(development), v11_validation=len(v11)),
        rule=('protected = the first round(0.1 * pool) clean scenes ordered by sha256("v3-protected-v1/<seed>"); '
              'clean = pool minus development and v1.1 validation scenes'),
        units=units)
    (out/'pool.json').write_text(json.dumps(summary, indent=1)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('protected', 'working', 'candidates_failing')}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('candidates')
    c.add_argument('--out', type=Path, required=True)
    q = sub.add_parser('pool')
    q.add_argument('--goals-dir', type=Path, required=True)
    q.add_argument('--official-goals', type=Path, required=True)
    q.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'candidates':
        candidates(args.out)
    else:
        pool(args.goals_dir, args.official_goals, args.out)


if __name__ == '__main__':
    main()
