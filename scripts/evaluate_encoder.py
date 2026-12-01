#!/usr/bin/env python3
"""Evaluate one frozen JEPA encoder on the common unfiltered validation windows."""
import argparse
import json
from pathlib import Path

import torch

from assignment.training.training.jepa import load_model
from assignment.training.training.train_jepa import eval_windows, evaluate, sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--windows', type=int, default=256)
    parser.add_argument('--eval-context', type=int, default=80)
    parser.add_argument('--horizon', type=int, default=16)
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    model, info = load_model(args.model, device)
    length = max(args.eval_context, model.cfg.context) + args.horizon
    frames, actions = eval_windows(args.cache, length, args.windows, False, args.seed)
    metrics = evaluate(model, frames, actions, None, args.eval_context, args.horizon,
                       device, args.chunk)
    report = dict(model=str(args.model.resolve()), model_sha256=sha256(args.model),
                  cache=str(args.cache.resolve()), validation_episode_filter='all',
                  windows=args.windows, seed=args.seed, checkpoint_info=info, metrics=metrics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
