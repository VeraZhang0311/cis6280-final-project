"""Merge full-stack teacher episodes and successful self-imitation episodes into one latent cache.

    python -m assignment.training.data.self_cache --teacher-cache <jepa-cache-4cube-20k> \
        --teacher-latents <latents-smwm-c3> --collection <round dir> [...] --label self-r1 \
        --protected notes/v3/self-imitation/pool.json --out <new dir>

The output has the latent-cache layout (index.json, actions.f32, latents.f16, latents.json), so
SuccessHistoryData reads it unchanged. Normalization statistics are copied from the teacher cache and latents
because the actor's normalization is fixed. Teacher episodes (sigma <= 0.04, four boxes placed) keep their
train/val split; self episodes are train. A self episode counts if the official success flag is set and four
boxes remain at the end. Episodes from protected scenes are refused.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from assignment.training.data.cache import BLOCK_ACTION_DIM

MAX_SIGMA = .04
FULL_STACK = 4


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def teacher_episodes(index):
    keep = []
    for e in index['episodes']:
        sigma = 0. if e['sigma'] is None else e['sigma']
        if e['split'] in ('train', 'val') and sigma <= MAX_SIGMA and e.get('placed') == FULL_STACK:
            keep.append(e)
    return keep


def self_episodes(collections, protected):
    """Successful D1-RANDOM episodes with a trajectory record, in sorted path order.

    Each episode is tagged with its collection folder's name (e.g. self-r1), so a merge of several rounds keeps
    every episode's round."""
    rows = []
    names = [Path(root).name for root in collections]
    if len(set(names)) != len(names):
        raise ValueError(f'Collection folder names must be distinct: {names}')
    for root in collections:
        for path in sorted(Path(root).glob('**/D1-RANDOM/episodes/*/trajectory.npz')):
            episode = json.loads((path.parent/'episode.json').read_text(encoding='utf-8'))
            with np.load(path) as f:
                record = {key: f[key] for key in f.files}
            if (int(record['scene_seed']) != episode['scene_seed'] or int(record['sample_seed']) != episode['sample_seed']
                    or int(record['executed_steps']) != episode['steps'] or bool(record['success']) != episode['success']
                    or int(record['final_boxes']) != episode['final_boxes']):
                raise ValueError(f'Trajectory record disagrees with its episode: {path}')
            if episode['scene_seed'] in protected:
                raise ValueError(f'Protected scene {episode["scene_seed"]} found in a collection: {path}')
            if not (episode['success'] and episode['final_boxes'] == FULL_STACK):
                continue
            latents, actions = record['latents'], record['actions']
            n = int(record['executed_steps'])//5
            if latents.shape[0] != n+1 or actions.shape != (n, BLOCK_ACTION_DIM) or n < 1:
                raise ValueError(f'Malformed trajectory record: {path}')
            if not (np.isfinite(latents.astype(np.float32)).all() and np.isfinite(actions).all()
                    and np.abs(actions).max() <= 1):
                raise ValueError(f'Nonfinite or out-of-range trajectory values: {path}')
            rows.append(dict(path=path, episode=episode, latents=latents, actions=actions,
                             sha256=sha256(path), source=Path(root).name))
    return rows


def build(teacher_cache, teacher_latents, collections, label, out, protected=()):
    teacher_cache, teacher_latents, out = Path(teacher_cache), Path(teacher_latents), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Refusing to overwrite a nonempty directory: {out}')
    index = json.loads((teacher_cache/'index.json').read_text())
    stats = json.loads((teacher_latents/'latents.json').read_text())
    total, dim = index['frames'], stats['dim']
    z = np.memmap(teacher_latents/'latents.f16', np.float16, 'r', shape=(total, dim))
    a = np.memmap(teacher_cache/'actions.f32', np.float32, 'r', shape=(total, BLOCK_ACTION_DIM))
    teacher = teacher_episodes(index)
    mine = self_episodes(collections, set(protected))
    frames = sum(e['length'] for e in teacher)+sum(len(r['latents']) for r in mine)
    out.mkdir(parents=True, exist_ok=True)
    z_out = np.memmap(out/'latents.f16', np.float16, 'w+', shape=(frames, dim))
    a_out = np.memmap(out/'actions.f32', np.float32, 'w+', shape=(frames, BLOCK_ACTION_DIM))
    episodes, start = [], 0
    for e in teacher:
        s, n = e['start'], e['length']
        z_out[start:start+n], a_out[start:start+n] = z[s:s+n], a[s:s+n]
        episodes.append(dict({k: e[k] for k in ('episode_id', 'scene_seed', 'split', 'length', 'control_steps',
                                                 'sigma', 'placed', 'outcome')}, start=start, source='teacher'))
        start += n
    for r in mine:
        e, n = r['episode'], len(r['latents'])
        z_out[start:start+n] = r['latents']
        a_out[start:start+n-1] = r['actions']
        a_out[start+n-1] = 0.  # final-frame placeholder, as in the teacher cache
        episodes.append(dict(episode_id=f'{r["source"]}/{r["path"].parent.name}', scene_seed=e['scene_seed'],
                             split='train', length=n, control_steps=e['steps'], sigma=0., placed=e['final_boxes'],
                             outcome='success', start=start, source=r['source'], sample_seed=e['sample_seed'],
                             record=str(r['path'].resolve()), record_sha256=r['sha256']))
        start += n
    z_out.flush()
    a_out.flush()
    ids = [e['episode_id'] for e in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate episode ids in the merged cache')
    by_source = {}
    for r in mine:
        by_source.setdefault(r['source'], []).append(r['episode']['scene_seed'])
    splits = {}
    for e in episodes:
        if splits.setdefault(e['scene_seed'], e['split']) != e['split']:
            raise ValueError(f'Scene {e["scene_seed"]} would appear in two splits')
    merged = {key: value for key, value in index.items() if key != 'episodes'}
    merged.update(frames=frames, episodes=episodes, schema='v3-self-imitation-cache-v1',
                  sources=dict(teacher=dict(index=str((teacher_cache/'index.json').resolve()),
                                            index_sha256=sha256(teacher_cache/'index.json'),
                                            episodes=len(teacher)),
                               self=dict(label=label, collections=[str(Path(c).resolve()) for c in collections],
                                         episodes=len(mine), scenes=len({r['episode']['scene_seed'] for r in mine}),
                                         by_source={k: dict(episodes=len(v), scenes=len(set(v)))
                                                    for k, v in by_source.items()})))
    (out/'index.json').write_text(json.dumps(merged))
    latent_stats = dict(stats, frames=frames, source_latents=str((teacher_latents/'latents.json').resolve()),
                        source_latents_sha256=sha256(teacher_latents/'latents.json'))
    (out/'latents.json').write_text(json.dumps(latent_stats))
    summary = dict(frames=frames, teacher_episodes=len(teacher), self_episodes=len(mine),
                   self_scenes=merged['sources']['self']['scenes'],
                   self_by_source=merged['sources']['self']['by_source'],
                   train_episodes=sum(e['split'] == 'train' for e in episodes),
                   val_episodes=sum(e['split'] == 'val' for e in episodes))
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def protected_scenes(path):
    if path is None:
        return []
    return json.loads(Path(path).read_text(encoding='utf-8'))['protected']


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--teacher-cache', type=Path, required=True)
    p.add_argument('--teacher-latents', type=Path, required=True)
    p.add_argument('--collection', type=Path, nargs='+', required=True, help='Collection output folders')
    p.add_argument('--label', required=True)
    p.add_argument('--protected', type=Path, help='pool.json whose "protected" scenes must never appear')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(build(args.teacher_cache, args.teacher_latents, args.collection, args.label, args.out,
                           protected_scenes(args.protected))), flush=True)


if __name__ == '__main__':
    main()
