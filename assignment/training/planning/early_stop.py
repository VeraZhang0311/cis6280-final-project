"""Early stop for a planning agent: freeze once the current frame says continuing will lose boxes.

StopAgent wraps any agent with reset(...) and step(frame). At every step it reads the frame with a frozen WM encoder
and a small head (notes/v3/early-stop/stop_screen.py) that predicts count_t - final, the boxes the inner agent would
lose by continuing instead of stopping now. Once the prediction is above the threshold for m steps in a row, the
agent latches: the inner agent is no longer called and every later block is zeros. Actions are increments on the
joint targets, so zero actions hold the arm and hand still, a box in the hand included.

The threshold is either one value (`tau`) or one per box count (`tau_by_count`, groups '1' = at most 1, '2', '3' =
at least 3; None = never stop), with the count read from the frame by a probe in the scorer file. The rule only
sees frames and the step number, never simulator state.

Scorer file (torch.save dict): state_dict, din, mu, sd, kind ('gain'), tau, m, horizon, encoder, and for the count
rule count_probe and tau_by_count.
"""
import contextlib

import numpy as np
import torch
from torch import nn

from assignment.training.data.cache import STRIDE

ACTION_DIM = 25


def head(din, dout):
    return nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, dout))


class StopAgent:
    def __init__(self, inner, path, device='cuda', encoder=None):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if ck['kind'] != 'gain':
            raise ValueError(f"Unsupported scorer kind {ck['kind']}")
        self.inner, self.path, self.device = inner, str(path), str(device)
        self.tau, self.m, self.horizon = float(ck['tau']), int(ck['m']), int(ck['horizon'])
        self.model = head(int(ck['din']), 1).to(device).eval()
        self.model.load_state_dict(ck['state_dict'])
        self.mu, self.sd = ck['mu'].to(device), ck['sd'].to(device)
        self.tau_by_count, self.count_probe = ck.get('tau_by_count'), None
        if self.tau_by_count is not None:
            self.count_probe = head(self.mu.numel(), 5).to(device).eval()
            self.count_probe.load_state_dict(ck['count_probe'])
        if encoder is None:
            from assignment.training.training.jepa import load_model
            encoder, _ = load_model(ck['encoder'], device)
        encoder.requires_grad_(False)
        self.encoder = encoder
        self.last_trace = None
        self.reset_state()

    @property
    def index(self):
        return self.inner.index

    def reset_state(self):
        self.stopped, self.run, self.t, self.prev = False, 0, 0, None
        self.stop_record = None

    def reset(self, *args, **kwargs):
        self.inner.reset(*args, **kwargs)
        self.reset_state()

    def read(self, frame):
        """(score, threshold, read count or None) for the current frame."""
        autocast = (torch.autocast('cuda', torch.bfloat16) if self.device.startswith('cuda')
                    else contextlib.nullcontext())
        with torch.inference_mode():
            with autocast:
                z = self.encoder.encode(torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None])[:, 0]
            z = (z.float()-self.mu)/self.sd
            dz = torch.zeros_like(z) if self.prev is None else z-self.prev
            tf = torch.full((1, 1), self.t*STRIDE/self.horizon, device=z.device)
            score = float(self.model(torch.cat([z, dz, tf], 1))[0, 0])
            count, tau = None, self.tau
            if self.count_probe is not None:
                count = int(self.count_probe(z).argmax(-1)[0])
                tau = self.tau_by_count[str(min(max(count, 1), 3))]
                tau = float('inf') if tau is None else float(tau)
        self.prev = z
        return score, tau, count

    def step(self, frame):
        if not self.stopped:
            score, tau, count = self.read(frame)
            self.run = self.run+1 if score > tau else 0
            if self.run >= self.m:
                self.stopped = True
                self.stop_record = dict(decision=self.t, step=self.t*STRIDE, score=round(score, 4), tau=tau,
                                        read_count=count)
        self.t += 1
        if self.stopped:
            self.last_trace = dict(execute_blocks=1, chunk_block=0, planned=False, stopped=True)
            return np.zeros((STRIDE, ACTION_DIM), np.float32)
        block = self.inner.step(frame)
        self.last_trace = getattr(self.inner, 'last_trace', None)
        return block
