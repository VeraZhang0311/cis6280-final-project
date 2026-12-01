"""Learned drop-risk probe for the A4-32-RISK* candidate scores.

The probe is trained offline by notes/v2/score-screen/screen_scores.py (--save-probe) on real
latents of A4-32-BRANCH-LOG branches. Its input is one block latent minus the active goal and
minus the decision-time latent. Its output is P(the real tower count at the block end is below
the count at the decision). The planner applies it to the WM-imagined latents of blocks
4/8/12/16 and uses the maximum over those blocks as a candidate's drop risk.

The latents are rounded to float16 before the features are formed, so the probe sees the same
numbers at deployment as in the logged training data.

A checkpoint may carry logit_shift = log(pos_weight) of its class-balanced training loss; the output
is then sigmoid(logit - logit_shift), the prior-corrected (calibrated) probability. Checkpoints
without it (v1) use 0.
"""
import math

import torch

PROBE_FORMAT = 'v2-drop-risk-probe-v1'
PROBE_BLOCKS = (3, 7, 11, 15)


def _half(values):
    return values.to(torch.float16).float()


class DropRiskProbe(torch.nn.Module):
    def __init__(self, dim, hidden, mean, std, logit_shift=0.):
        super().__init__()
        self.dim, self.hidden = int(dim), int(hidden)
        self.logit_shift = float(logit_shift)
        if not math.isfinite(self.logit_shift) or self.logit_shift < 0:
            raise ValueError('logit_shift must be finite and nonnegative')
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std = torch.as_tensor(std, dtype=torch.float32)
        if mean.shape != (2*self.dim,) or std.shape != mean.shape or not (std > 0).all():
            raise ValueError('Probe standardization must be [2*dim] with positive std')
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)
        self.net = torch.nn.Sequential(torch.nn.Linear(2*self.dim, self.hidden), torch.nn.GELU(),
                                       torch.nn.Linear(self.hidden, 1))

    @staticmethod
    def features(latents, goal, current):
        """[..., D] latents -> [..., 2D]: offset from the active goal and change since the decision."""
        latents = _half(latents)
        return torch.cat([latents-_half(goal), latents-_half(current)], -1)

    def block_risk(self, latents, goal, current):
        """[..., D] -> [...] drop probability of each latent."""
        x = (self.features(latents, goal, current)-self.mean)/self.std
        return torch.sigmoid(self.net(x)[..., 0]-self.logit_shift)

    def forward(self, imagined, goal, current):
        """imagined [N, B, D] WM latents -> [N] maximum drop probability over PROBE_BLOCKS."""
        if imagined.ndim != 3 or imagined.shape[1] <= max(PROBE_BLOCKS) or imagined.shape[2] != self.dim:
            raise ValueError(f'Expected imagined latents [N, >={max(PROBE_BLOCKS)+1}, {self.dim}]')
        if goal.shape != (self.dim,) or current.shape != (self.dim,):
            raise ValueError('Expected one goal and one current latent')
        risk = self.block_risk(imagined[:, list(PROBE_BLOCKS)].float(), goal.float(), current.float()).max(-1).values
        if not torch.isfinite(risk).all():
            raise ValueError('Nonfinite drop risk')
        return risk


def save_probe(path, state_dict, mean, std, hidden, meta, logit_shift=0.):
    """Write a probe checkpoint; meta must be JSON-like (it is stored in the evaluation manifest)."""
    mean = torch.as_tensor(mean, dtype=torch.float32).cpu()
    payload = dict(format=PROBE_FORMAT, blocks=list(PROBE_BLOCKS), dim=len(mean)//2, hidden=int(hidden),
                   mean=mean, std=torch.as_tensor(std, dtype=torch.float32).cpu(),
                   state_dict={key: value.detach().cpu() for key, value in state_dict.items()}, meta=meta)
    if logit_shift:
        payload['logit_shift'] = float(logit_shift)
    torch.save(payload, path)


def load_probe(path, device='cpu'):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != PROBE_FORMAT or tuple(payload['blocks']) != PROBE_BLOCKS:
        raise ValueError('Not a v2 drop-risk probe for blocks 4/8/12/16')
    probe = DropRiskProbe(payload['dim'], payload['hidden'], payload['mean'], payload['std'],
                          payload.get('logit_shift', 0.))
    probe.net.load_state_dict(payload['state_dict'])
    return probe.to(device).eval().requires_grad_(False), payload['meta']
