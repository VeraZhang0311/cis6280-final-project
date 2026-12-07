"""Closed-loop early stop: run notes/v3/wm-collapse/collect.py with the agent wrapped by an early-stop rule.

StopAgent reads every frame the agent gets (every STRIDE control steps) with the scorer from stop_screen.py
(scorer.pt: the MLP, the latent normalization, kind, tau and m). Once the score is above tau for m decisions in a
row it latches: the inner agent is no longer called and every later block is zeros. Actions are increments on the
joint targets, so this holds the arm and hand still. The stop never reads simulator state.

Episodes are saved exactly as collect.py saves them. Each stop also writes <out>/stops/<episode seed>.json with the
decision, the control step and the scores up to it.

  python notes/v3/early-stop/collect_stop.py --scorer <scorer.pt> [--tau <smoke override>] <collect.py arguments>
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'wm-collapse'))
import collect  # noqa: E402

HORIZON = 1795
_agents = {}


class StopAgent:
    def __init__(self, inner, scorer_path, out):
        import torch
        from assignment.training.training.jepa import load_model
        from evaluate_wm import mlp
        ck = torch.load(scorer_path, map_location='cpu', weights_only=False)
        self.inner, self.out = inner, Path(out)
        self.kind, self.tau, self.m = ck['kind'], float(ck['tau']), int(ck['m'])
        if os.environ.get('EARLY_STOP_TAU'):  # smoke tests only: force early stops
            self.tau = float(os.environ['EARLY_STOP_TAU'])
        self.model = mlp(ck['din'], 1).cuda().eval()
        self.model.load_state_dict(ck['state_dict'])
        self.mu, self.sd = ck['mu'].cuda(), ck['sd'].cuda()
        self.encoder, _ = load_model(ck['encoder'], 'cuda')
        self.encoder.requires_grad_(False)

    @property
    def index(self):
        return self.inner.index

    def reset(self, *args):
        self.inner.reset(*args)
        self.episode_seed = int(args[-1])
        self.stopped, self.run, self.t, self.prev, self.scores = False, 0, 0, None, []
        self.last_trace = None

    def score(self, frame):
        import torch
        from assignment.training.data.cache import STRIDE
        with torch.inference_mode():
            with torch.autocast('cuda', torch.bfloat16):
                z = self.encoder.encode(torch.from_numpy(np.ascontiguousarray(frame)).cuda()[None, None])[:, 0]
            z = (z.float()-self.mu)/self.sd
            dz = torch.zeros_like(z) if self.prev is None else z-self.prev
            tf = torch.full((1, 1), self.t*STRIDE/HORIZON, device=z.device)
            s = self.model(torch.cat([z, dz, tf], 1))[0, 0]
            if self.kind != 'gain':
                s = s.sigmoid()
        self.prev = z
        return float(s)

    def step(self, frame):
        from assignment.training.data.cache import STRIDE
        s = self.score(frame)
        self.scores.append(round(s, 4))
        if not self.stopped:
            self.run = self.run+1 if s > self.tau else 0
            if self.run >= self.m:
                self.stopped = True
                path = self.out/'stops'/f'{self.episode_seed}.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(episode_seed=self.episode_seed, decision=self.t,
                                                step=self.t*STRIDE, score=s, scores=self.scores)))
        self.t += 1
        if self.stopped:
            self.last_trace = dict(execute_blocks=1, chunk_block=0, planned=False)
            return np.zeros((STRIDE, 25), np.float32)
        block = self.inner.step(frame)
        self.last_trace = self.inner.last_trace
        return block


def init_worker(counter, gpus):
    from assignment.training.planning import evaluate
    evaluate.init_worker(counter, gpus)
    original = evaluate.make_agent

    def make_agent(kind, checkpoint, world_model, config):
        key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
        if key not in _agents:
            _agents[key] = StopAgent(original(kind, checkpoint, world_model, config),
                                     os.environ['EARLY_STOP_SCORER'], os.environ['EARLY_STOP_OUT'])
        return _agents[key]
    evaluate.make_agent = make_agent


def main():
    argv = sys.argv[1:]
    i = argv.index('--scorer')
    scorer = Path(argv[i+1]).resolve()
    del argv[i:i+2]
    if '--tau' in argv:
        i = argv.index('--tau')
        os.environ['EARLY_STOP_TAU'] = argv[i+1]
        del argv[i:i+2]
    out = Path(argv[argv.index('--out')+1]).resolve()
    os.environ['EARLY_STOP_SCORER'], os.environ['EARLY_STOP_OUT'] = str(scorer), str(out)
    collect.init_worker = init_worker
    sys.argv = [sys.argv[0]]+argv
    collect.main()
    stops = sorted((out/'stops').glob('*.json')) if (out/'stops').exists() else []
    print(json.dumps(dict(scorer=str(scorer), stopped_episodes=len(stops))), flush=True)


if __name__ == '__main__':
    main()
