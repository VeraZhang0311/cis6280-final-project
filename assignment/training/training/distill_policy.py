"""v3 teacher-student actor: goal features plus three past action blocks, trained on full stacks only.

Condition tokens, in order: the action blocks executed after frames t-3, t-2, t-1 (normalized like the
targets), then one observation token built from the normalized current latent z and active goal g as
[z, g-z, z*(g-z)] (the v2 goal features). History slots before the episode start are replaced by a
learned padding token. Training is the original block-independent rectified flow with Gaussian noise.
Sampling integrates from t=1 to t=0 starting either from Gaussian noise ('random') or from a fixed
zero tensor ('zero'); 'zero' makes the actor deterministic.

v3-FH (FrameHistoryGoalPolicy) keeps the one observation token and the recipe, and widens the past:
the normalized latents of frames t-3, t-2, t-1 (one token each) and the action blocks executed after
frames t-8..t-1 (one token each). Condition tokens, in order: frames t-3..t-1, actions t-8..t-1,
observation. Missing frame and action slots use separate learned padding tokens.
"""
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from assignment.training.training.goal_policy import FutureGoalData, HORIZON, MAX_SIGMA
from assignment.training.training.policy import DFPolicy, PolicyConfig, flow_matching_loss

MODEL_TYPE = 'goal-history-df-policy-v3'
FH_MODEL_TYPE = 'goal-frame-history-df-policy-v3fh'
HISTORY = 3
FH_FRAMES, FH_ACTIONS = 3, 8
FULL_STACK = 4
GOAL_FEATURES = 'normalized_current,goal_minus_current,current_times_goal_minus_current'
INITS = ('random', 'zero')


def v3_config(**overrides):
    """The official actor's width and depth; context = three history tokens plus one observation token."""
    return PolicyConfig(**dict(dict(context=HISTORY+1, horizon=HORIZON), **overrides))


class HistoryGoalPolicy(DFPolicy):
    MODEL_TYPE, FRAMES, ACTIONS = MODEL_TYPE, 0, HISTORY

    def __init__(self, cfg):
        context = self.FRAMES+self.ACTIONS+1
        if cfg.context != context or cfg.horizon != HORIZON:
            raise ValueError(f'{self.MODEL_TYPE} requires context={context} (history + observation) '
                             f'and horizon={HORIZON}')
        super().__init__(cfg)
        d = cfg.dim
        # Replaces the inherited single-latent observation MLP: input is [z, g-z, z*(g-z)].
        self.obs_in = nn.Sequential(nn.Linear(3*cfg.latent_dim, d), nn.GELU(), nn.Linear(d, d))
        self.history_in = nn.Sequential(nn.Linear(cfg.action_dim, d), nn.GELU(), nn.Linear(d, d))
        self.history_pad = nn.Parameter(torch.randn(1, 1, d)*.02)
        if self.FRAMES:
            self.frame_in = nn.Sequential(nn.Linear(cfg.latent_dim, d), nn.GELU(), nn.Linear(d, d))
            self.frame_pad = nn.Parameter(torch.randn(1, 1, d)*.02)

    def condition(self, current, goal, history, history_valid, frames=None, frames_valid=None):
        b, dim, n = len(current), self.cfg.latent_dim, self.ACTIONS
        if current.shape != (b, 1, dim) or goal.shape != (b, 1, dim):
            raise ValueError(f'current and goal must have shape {(b, 1, dim)}')
        if history.shape != (b, n, self.cfg.action_dim) or history_valid.shape != (b, n):
            raise ValueError(f'history must be {(b, n, self.cfg.action_dim)} with a {(b, n)} mask')
        if (frames is None) != (self.FRAMES == 0) or (frames_valid is None) != (frames is None):
            raise ValueError(f'{self.MODEL_TYPE} takes {self.FRAMES} past frames')
        delta = goal-current
        obs = self.obs_in(torch.cat((current, delta, current*delta), -1))
        past = self.history_in(history)
        past = torch.where(history_valid[..., None], past, self.history_pad.to(past.dtype).expand_as(past))
        if not self.FRAMES:
            return torch.cat((past, obs), 1)
        if frames.shape != (b, self.FRAMES, dim) or frames_valid.shape != (b, self.FRAMES):
            raise ValueError(f'frames must be {(b, self.FRAMES, dim)} with a {(b, self.FRAMES)} mask')
        seen = self.frame_in(frames)
        seen = torch.where(frames_valid[..., None], seen, self.frame_pad.to(seen.dtype).expand_as(seen))
        return torch.cat((seen, past, obs), 1)

    def forward(self, current, goal, history, history_valid, x, t, frames=None, frames_valid=None):
        return self._velocity(self.condition(current, goal, history, history_valid, frames, frames_valid), x, t)

    def loss(self, current, goal, history, history_valid, actions, mask, generator=None, *, frames=None,
             frames_valid=None):
        cond = self.condition(current, goal, history, history_valid, frames, frames_valid)
        return flow_matching_loss(lambda x, t: self._velocity(cond, x, t), actions, mask, generator)

    @torch.no_grad()
    def sample(self, current, goal, history, history_valid, init='random', steps=None, n_steps=10,
               generator=None, *, frames=None, frames_valid=None):
        """Euler integration of all blocks together (lag 0), from Gaussian noise or a zero tensor."""
        if init not in INITS:
            raise ValueError(f'init must be one of {INITS}')
        cond = self.condition(current, goal, history, history_valid, frames, frames_valid)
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


class FrameHistoryGoalPolicy(HistoryGoalPolicy):
    """v3-FH: the v3 actor plus the latents of frames t-3..t-1, with the last eight executed blocks."""
    MODEL_TYPE, FRAMES, ACTIONS = FH_MODEL_TYPE, FH_FRAMES, FH_ACTIONS

    def interface(self):
        return dict(goal_features=GOAL_FEATURES, normalization='shared_train_latent_mean_std',
                    frames=dict(count=FH_FRAMES, content='latents of frames t-3..t-1',
                                normalization='shared_train_latent_mean_std', padding='learned token where invalid'),
                    history=dict(blocks=FH_ACTIONS, content='executed action blocks of frames t-8..t-1',
                                 normalization='action_mean_std', padding='learned token where invalid'),
                    token_order='frames t-3..t-1, actions t-8..t-1, observation', proprio=False,
                    training_noise='gaussian', sampling=dict(n_steps=10, lag=0, inits=list(INITS)))


ACTORS = {cls.MODEL_TYPE: cls for cls in (HistoryGoalPolicy, FrameHistoryGoalPolicy)}


def v3_actor_config(cls, **overrides):
    """Width and depth of the official actor; the context holds the class's past tokens plus the observation."""
    return PolicyConfig(**dict(dict(context=cls.FRAMES+cls.ACTIONS+1, horizon=HORIZON), **overrides))


def save_v3_policy(path, model, info):
    torch.save(dict(model_type=model.MODEL_TYPE, config=asdict(model.cfg), interface=model.interface(),
                    state_dict=model.state_dict(), info=info), path)


def load_v3_policy(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get('model_type') not in ACTORS:
        raise ValueError(f'Expected an explicitly typed v3 checkpoint ({", ".join(ACTORS)})')
    model = ACTORS[ckpt['model_type']](PolicyConfig(**ckpt['config'])).to(device)
    if ckpt['interface'] != model.interface():
        raise ValueError('Unsupported v3 goal/history interface')
    model.load_state_dict(ckpt['state_dict'], strict=True)
    return model.eval(), ckpt['info']


class SuccessHistoryData(FutureGoalData):
    """Low-noise teacher episodes that placed all four boxes, with past action blocks (and frames) per anchor.

    Anchors, future goals (K uniform in 1..R) and masked tails follow the A4 recipe (include_tail).
    With n action slots, history block j of anchor a is the executed block of frame a-n+j; with f frame
    slots, frame slot j is the normalized latent of frame a-f+j. Slots before the episode start are
    invalid (False) and zero. Batches end with the frames and their mask only when f > 0.
    """

    def __init__(self, cache, latents, split, device='cpu', actions=HISTORY, frames=0):
        super().__init__(cache, latents, split, device, include_tail=True)
        self.n_actions, self.n_frames = actions, frames
        self.anchor_start = np.concatenate([np.full(e['anchors'], e['start'], np.int64) for e in self.episodes])
        if len(self.anchor_start) != len(self.anchors):
            raise AssertionError('Anchor/episode bookkeeping disagrees')

    @staticmethod
    def _eligible(episode, split, sigma):
        return episode['split'] == split and sigma <= MAX_SIGMA and episode.get('placed') == FULL_STACK

    def history_at(self, anchors):
        anchors = np.asarray(anchors)
        start = self.anchor_start[np.searchsorted(self.anchors, anchors)]
        n = self.n_actions
        frames = anchors[:, None]-n+np.arange(n)
        valid = frames >= start[:, None]
        history = np.zeros((len(anchors), n, len(self.a_mean)), np.float32)
        row, slot = np.nonzero(valid)
        history[row, slot] = (self.actions[frames[row, slot]]-self.a_mean)/self.a_std
        return torch.from_numpy(history).to(self.device), torch.from_numpy(valid).to(self.device)

    def frames_at(self, anchors):
        anchors = np.asarray(anchors)
        start = self.anchor_start[np.searchsorted(self.anchors, anchors)]
        f = self.n_frames
        frames = anchors[:, None]-f+np.arange(f)
        valid = frames >= start[:, None]
        latents = np.zeros((len(anchors), f, len(self.z_mean)), np.float32)
        row, slot = np.nonzero(valid)
        latents[row, slot] = (self.z[frames[row, slot]].astype(np.float32)-self.z_mean)/self.z_std
        return torch.from_numpy(latents).to(self.device), torch.from_numpy(valid).to(self.device)

    def _batch(self, anchors, offsets):
        current, goal, actions, mask = super()._batch(anchors, offsets)
        history, valid = self.history_at(anchors)
        if not self.n_frames:
            return current, goal, history, valid, actions, mask
        return (current, goal, history, valid, actions, mask, *self.frames_at(anchors))
