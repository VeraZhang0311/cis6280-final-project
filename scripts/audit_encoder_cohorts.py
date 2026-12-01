#!/usr/bin/env python3
"""Audit and lock the all-episode and complete-success encoder cohorts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from assignment.training.data.cache import episode_matches


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit(index):
    scenes = {}
    reached_but_not_retained, retained_without_success = [], []
    cohorts = {name: defaultdict(int) for name in ('all', 'full_stack')}
    outcomes, placed = Counter(), Counter()
    selected_ids = []
    for episode in index['episodes']:
        required = {'episode_id', 'split', 'scene_seed', 'start', 'length', 'control_steps',
                    'outcome', 'placed'}
        missing = sorted(required - episode.keys())
        if missing:
            raise ValueError(f'{episode.get("episode_id", "unknown")} missing {missing}')
        scene, split = episode['scene_seed'], episode['split']
        if scene in scenes and scenes[scene] != split:
            raise ValueError(f'scene {scene} leaks across {scenes[scene]} and {split}')
        scenes[scene] = split
        outcomes[episode['outcome']] += 1
        placed[str(episode['placed'])] += 1
        # These fields answer different questions in the released cache.  A
        # full_stack outcome can subsequently collapse before the final scored
        # frame, so disagreement is a retention label, not corrupt metadata.
        if episode['outcome'] == 'full_stack' and episode['placed'] != 4:
            reached_but_not_retained.append(episode['episode_id'])
        elif episode['outcome'] != 'full_stack' and episode['placed'] == 4:
            retained_without_success.append(episode['episode_id'])
        for name in cohorts:
            if episode_matches(episode, name):
                prefix = f'{split}_'
                cohorts[name][prefix + 'episodes'] += 1
                cohorts[name][prefix + 'frames'] += episode['length']
                cohorts[name][prefix + 'control_steps'] += episode['control_steps']
        if episode_matches(episode, 'full_stack'):
            selected_ids.append(episode['episode_id'])
    return dict(definition='outcome == full_stack AND placed == 4',
                cohorts={name: dict(sorted(values.items())) for name, values in cohorts.items()},
                outcome_counts=dict(sorted(outcomes.items())), placed_counts=dict(sorted(placed.items())),
                scene_split_check='passed',
                label_disagreement=dict(
                    interpretation='reach/final-retention disagreement; excluded from complete-success cohort',
                    reached_full_stack_but_final_below_four=len(reached_but_not_retained),
                    final_four_without_full_stack_outcome=len(retained_without_success),
                    reached_not_retained_episode_ids=reached_but_not_retained,
                    retained_without_success_episode_ids=retained_without_success),
                selected_episode_ids=selected_ids)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    index_path = args.cache / 'index.json'
    report = dict(cache=str(args.cache.resolve()), index_sha256=sha256(index_path),
                  **audit(json.loads(index_path.read_text())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items()
                      if key != 'selected_episode_ids'}, indent=2))


if __name__ == '__main__':
    main()
