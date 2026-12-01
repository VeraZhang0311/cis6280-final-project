"""v3 teacher-student actor: goal features plus three past action blocks, trained on full stacks only.

Condition tokens, in order: the action blocks executed after frames t-3, t-2, t-1 (normalized like the
targets), then one observation token built from the normalized current latent z and active goal g as
[z, g-z, z*(g-z)] (the v2 goal features). History slots before the episode start are replaced by a
learned padding token. Training is the original block-independent rectified flow with Gaussian noise.
Sampling integrates from t=1 to t=0 starting either from Gaussian noise ('random') or from a fixed
zero tensor ('zero'); 'zero' makes the actor deterministic.
"""
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from assignment.training.training.goal_policy import FutureGoalData, HORIZON, MAX_SIGMA
from assignment.training.training.policy import DFPolicy, PolicyConfig, flow_matching_loss

MODEL_TYPE = 'goal-history-df-policy-v3'
HISTORY = 3
FULL_STACK = 4
GOAL_FEATURES = 'normalized_current,goal_minus_current,current_times_goal_minus_current'
INITS = ('random', 'zero')


def v3_config(**overrides):
    """The official actor's width and depth; context = three history tokens plus one observation token."""
    return PolicyConfig(**dict(dict(context=HISTORY+1, horizon=HORIZON), **overrides))


class HistoryGoalPolicy(DFPolicy):
    def __init__(self, cfg):
        if cfg.context != HISTORY+1 or cfg.horizon != HORIZON:
            raise ValueError(f'v3 requires context={HISTORY+1} (history + observation) and horizon={HORIZON}')
        super().__init__(cfg)
        d = cfg.dim
        # Replaces the inherited single-latent observation MLP: input is [z, g-z, z*(g-z)].
        self.obs_in = nn.Sequential(nn.Linear(3*cfg.latent_dim, d), nn.GELU(), nn.Linear(d, d))
        self.history_in = nn.Sequential(nn.Linear(cfg.action_dim, d), nn.GELU(), nn.Linear(d, d))
        self.history_pad = nn.Parameter(torch.randn(1, 1, d)*.02)

    def condition(self, current, goal, history, history_valid):
        b, dim = len(current), self.cfg.latent_dim
        if current.shape != (b, 1, dim) or goal.shape != (b, 1, dim):
            raise ValueError(f'current and goal must have shape {(b, 1, dim)}')
        if history.shape != (b, HISTORY, self.cfg.action_dim) or history_valid.shape != (b, HISTORY):
            raise ValueError(f'history must be {(b, HISTORY, self.cfg.action_dim)} with a {(b, HISTORY)} mask')
        delta = goal-current
        obs = self.obs_in(torch.cat((current, delta, current*delta), -1))
        past = self.history_in(history)
        past = torch.where(history_valid[..., None], past, self.history_pad.to(past.dtype).expand_as(past))
        return torch.cat((past, obs), 1)

    def forward(self, current, goal, history, history_valid, x, t):
        return self._velocity(self.condition(current, goal, history, history_valid), x, t)

    def loss(self, current, goal, history, history_valid, actions, mask, generator=None):
        cond = self.condition(current, goal, history, history_valid)
        return flow_matching_loss(lambda x, t: self._velocity(cond, x, t), actions, mask, generator)

    @torch.no_grad()
    def sample(self, current, goal, history, history_valid, init='random', steps=None, n_steps=10,
               generator=None):
        """Euler integration of all blocks together (lag 0), from Gaussian noise or a zero tensor."""
        if init not in INITS:
            raise ValueError(f'init must be one of {INITS}')
        cond = self.condition(current, goal, history, history_valid)
        batch, horizon, device = len(current), steps or self.cfg.horizon, current.device
        shape = (batch, horizon, self.cfg.action_dim)
        x = (torch.randn(shape, device=device, generator=generator) if init == 'random'
             else torch.zeros(shape, device=device))
        # Same arithmetic as policy.sample_flow with lag 0, so 'random' reproduces the original sampler.
        offset = torch.zeros(horizon, dtype=torch.long, device=device)
        for s in range(n_steps):
            t_now = (1-(s-offset)/n_steps).clamp(0, 1)
            t_next = (1-(s+1-offset)/n_steps).clamp(0, 1)
            v = self._velocity(cond, x, t_now.expand(batch, horizon)).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x

    def interface(self):
        return dict(goal_features=GOAL_FEATURES, normalization='shared_train_latent_mean_std',
                    history=dict(blocks=HISTORY, content='executed action blocks of frames t-3..t-1',
                                 normalization='action_mean_std', padding='learned token where invalid'),
                    token_order='history t-3, t-2, t-1, observation', proprio=False,
                    training_noise='gaussian', sampling=dict(n_steps=10, lag=0, inits=list(INITS)))


def save_v3_policy(path, model, info):
    torch.save(dict(model_type=MODEL_TYPE, config=asdict(model.cfg), interface=model.interface(),
                    state_dict=model.state_dict(), info=info), path)


def load_v3_policy(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get('model_type') != MODEL_TYPE:
        raise ValueError(f'Expected an explicitly typed {MODEL_TYPE} checkpoint')
    model = HistoryGoalPolicy(PolicyConfig(**ckpt['config'])).to(device)
    if ckpt['interface'] != model.interface():
        raise ValueError('Unsupported v3 goal/history interface')
    model.load_state_dict(ckpt['state_dict'], strict=True)
    return model.eval(), ckpt['info']


class SuccessHistoryData(FutureGoalData):
    """Low-noise teacher episodes that placed all four boxes, with three past action blocks per anchor.

    Anchors, future goals (K uniform in 1..R) and masked tails follow the A4 recipe (include_tail).
    History block j of anchor a is the executed block of frame a-3+j; slots before the episode
    start are invalid (False) and zero in normalized action space.
    """

    def __init__(self, cache, latents, split, device='cpu'):
        super().__init__(cache, latents, split, device, include_tail=True)
        self.anchor_start = np.concatenate([np.full(e['anchors'], e['start'], np.int64) for e in self.episodes])
        if len(self.anchor_start) != len(self.anchors):
            raise AssertionError('Anchor/episode bookkeeping disagrees')

    @staticmethod
    def _eligible(episode, split, sigma):
        return episode['split'] == split and sigma <= MAX_SIGMA and episode.get('placed') == FULL_STACK

    def history_at(self, anchors):
        anchors = np.asarray(anchors)
        start = self.anchor_start[np.searchsorted(self.anchors, anchors)]
        frames = anchors[:, None]-HISTORY+np.arange(HISTORY)
        valid = frames >= start[:, None]
        history = np.zeros((len(anchors), HISTORY, len(self.a_mean)), np.float32)
        row, slot = np.nonzero(valid)
        history[row, slot] = (self.actions[frames[row, slot]]-self.a_mean)/self.a_std
        return torch.from_numpy(history).to(self.device), torch.from_numpy(valid).to(self.device)

    def _batch(self, anchors, offsets):
        current, goal, actions, mask = super()._batch(anchors, offsets)
        history, valid = self.history_at(anchors)
        return current, goal, history, valid, actions, mask
