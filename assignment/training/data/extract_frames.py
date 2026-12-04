"""Rebuild the uint8 frames of the v3 episodes from the raw Hugging Face shards.

The derived cache on the cluster keeps index.json and actions.f32 but not frames.u8. Joint training of the
encoder needs pixels, so this script downloads the raw shards one at a time, decodes only the eligible
episodes (train/val, sigma <= MAX_SIGMA, all four boxes placed: the v3 actor data), and writes their
pre-stop frames into a compact memmap:

    out/frames.u8    uint8 (frames, 128, 256, 3), front|side tiled along the width like data/cache.py
    out/frames.json  per episode: episode_id, split, derived_start, compact_start, count (= n+1)
    out/done/<shard>.json   one marker per finished shard (the job can be restarted)

Episode e keeps frames 0..n with n = min(control_steps//STRIDE, length-1): every frame a v3 anchor
(0..n-1) or its goal (up to n) can touch. Compact frame compact_start+k is derived frame derived_start+k.

Checks per episode, against the derived cache: the RGB steps are 0, STRIDE, 2*STRIDE, ..., the frame count
equals the derived length, and the raw actions of blocks 0..n-1 equal actions.f32 exactly. Each shard is
deleted after it is read. Tar members are read in memory; nothing from a shard is extracted to disk.

    python -m assignment.training.data.extract_frames --cache <derived jepa cache> --out <dir> \
        --tmp <download dir> [--workers 4] [--shards 0 1]
"""
import argparse
import io
import json
import os
import re
import shutil
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO, FOLDER, SHARDS = 'YongYong/cis6280-stack-datasets-v2', 'bc-noise-4cube-20k', 40
STRIDE, ACTION_DIM, FULL_STACK, MAX_SIGMA = 5, 125, 4, .04
SCHEMA = 'stack-v3-frames-v0.1'
MEMBER = re.compile(r'(?:^|/)([^/]+)/observations\.npz$')


def shard_name(i):
    return f'{FOLDER}/episodes-{i:05d}-of-{SHARDS:05d}.tar'


def eligible(e):
    sigma = 0. if e['sigma'] is None else e['sigma']
    return e['split'] in ('train', 'val') and sigma <= MAX_SIGMA and e.get('placed') == FULL_STACK


def plan(index):
    """Compact layout: eligible episodes in derived-index order, frames 0..n each."""
    rows, offset = [], 0
    for e in index['episodes']:
        if not eligible(e):
            continue
        n = min(e['control_steps']//STRIDE, e['length']-1)
        rows.append(dict(episode_id=e['episode_id'], split=e['split'], scene_seed=e['scene_seed'],
                         derived_start=e['start'], length=e['length'], compact_start=offset, count=n+1))
        offset += n+1
    return rows, offset


def memmap(out, total, mode):
    return np.memmap(Path(out)/'frames.u8', np.uint8, mode, shape=(total, 128, 256, 3))


def write_episode(frames, actions, row, data):
    with np.load(io.BytesIO(data)) as f:
        rgb, raw = f['rgb'], f['actions']
        steps = f['rgb_steps'] if 'rgb_steps' in f.files else np.arange(len(rgb))
    keep = steps % STRIDE == 0
    if not np.array_equal(steps[keep], np.arange(keep.sum())*STRIDE) or keep.sum() != row['length']:
        raise ValueError(f'Unexpected RGB steps in {row["episode_id"]}')
    rgb = rgb[keep][:row['count']]
    if rgb.shape[1:] != (2, 128, 128, 3) or rgb.dtype != np.uint8:
        raise ValueError(f'Unexpected RGB layout {rgb.shape} {rgb.dtype} in {row["episode_id"]}')
    n = row['count']-1
    blocks = raw[:n*STRIDE].reshape(n, ACTION_DIM).astype(np.float32)
    if not np.array_equal(blocks, actions[row['derived_start']:row['derived_start']+n]):
        raise ValueError(f'Actions disagree with the derived cache in {row["episode_id"]}')
    s = row['compact_start']
    frames[s:s+row['count']] = np.concatenate(list(rgb.transpose(1, 0, 2, 3, 4)), axis=2)


def run_shard(job):
    from huggingface_hub import hf_hub_download
    i, cache, out, tmp, total, rows = job
    done = Path(out)/'done'/f'{i:05d}.json'
    if done.exists():
        return json.loads(done.read_text())
    want = {r['episode_id']: r for r in rows}
    t0 = time.time()
    local = Path(tmp)/f'{i:05d}'
    path = Path(hf_hub_download(REPO, shard_name(i), repo_type='dataset', local_dir=local))
    size, t1 = path.stat().st_size, time.time()
    frames = memmap(out, total, 'r+')
    actions = np.memmap(Path(cache)/'actions.f32', np.float32, 'r').reshape(-1, ACTION_DIM)
    written, members = [], 0
    with tarfile.open(path, 'r:') as tar:
        for m in tar:
            members += 1
            match = MEMBER.search(m.name)
            if not m.isfile() or not match or match.group(1) not in want:
                continue
            write_episode(frames, actions, want[match.group(1)], tar.extractfile(m).read())
            written.append(match.group(1))
    frames.flush()
    del frames
    shutil.rmtree(local)
    info = dict(shard=i, bytes=size, members=members, episodes=written, download_s=t1-t0,
                read_s=time.time()-t1)
    done.write_text(json.dumps(info)+'\n')
    print(f'shard {i:02d}: {len(written)} episodes, {size/1e9:.2f} GB, download {t1-t0:.0f} s '
          f'({size/1e6/max(t1-t0, 1e-9):.0f} MB/s), read {time.time()-t1:.0f} s', flush=True)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', type=Path, required=True, help='derived jepa cache (index.json, actions.f32)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tmp', type=Path, required=True, help='download folder for one shard per worker')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--shards', type=int, nargs='*', default=list(range(SHARDS)))
    args = p.parse_args()
    index = json.loads((args.cache/'index.json').read_text())
    if index['stride'] != STRIDE or index['frame_shape'] != [128, 256, 3]:
        raise ValueError('Unexpected derived cache layout')
    rows, total = plan(index)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'done').mkdir(exist_ok=True)
    meta = dict(schema=SCHEMA, source=dict(repo=REPO, folder=FOLDER, shards=SHARDS), cache=str(args.cache),
                stride=STRIDE, frame_shape=[128, 256, 3], views='front|side tiled along width', frames=total,
                rule=f'split in train/val, sigma <= {MAX_SIGMA}, placed == {FULL_STACK}; frames 0..n, '
                     'n = min(control_steps//stride, length-1)',
                episodes=rows)
    target = args.out/'frames.json'
    if target.exists():
        if json.loads(target.read_text())['episodes'] != rows:
            raise ValueError('An existing frames.json has a different layout')
    else:
        memmap(args.out, total, 'w+').flush()
        target.write_text(json.dumps(meta)+'\n')
    print(f'{len(rows)} episodes, {total} frames ({total*128*256*3/1e9:.1f} GB) -> {args.out}', flush=True)
    os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
    jobs = [(i, str(args.cache), str(args.out), str(args.tmp), total, rows) for i in args.shards]
    with Pool(args.workers) as pool:
        infos = pool.map(run_shard, jobs, chunksize=1)
    found = {e for info in infos for e in info['episodes']}
    if len(args.shards) == SHARDS:
        missing = [r['episode_id'] for r in rows if r['episode_id'] not in found]
        if missing:
            raise ValueError(f'{len(missing)} eligible episodes were not in any shard, e.g. {missing[:3]}')
        (args.out/'COMPLETE').write_text(json.dumps(dict(episodes=len(rows), frames=total))+'\n')
        print('all eligible episodes written', flush=True)


if __name__ == '__main__':
    main()
