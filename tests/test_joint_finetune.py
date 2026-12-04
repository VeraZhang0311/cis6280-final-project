"""Joint encoder/WM/actor finetuning: frame extraction, pixel batches, intent gradients, checkpoints, trainer."""
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

SHAPE = (16, 32, 3)
DIM = 12


def code(index):
    """A frame whose pixels name its derived index."""
    frame = np.zeros(SHAPE, np.uint8)
    frame[..., 0], frame[..., 1], frame[..., 2] = index % 256, index//256, 7
    return frame


def decode(frames):
    return frames[..., 0, 0, 0].astype(np.int64)+256*frames[..., 0, 0, 1].astype(np.int64)


class ExtractTests(unittest.TestCase):
    def test_plan_keeps_eligible_pre_stop_frames_in_index_order(self):
        from assignment.training.data.extract_frames import plan
        index = dict(episodes=[
            dict(episode_id='a', split='train', scene_seed=0, start=0, length=30, control_steps=120, sigma=.02, placed=4),
            dict(episode_id='b', split='train', scene_seed=1, start=30, length=20, control_steps=90, sigma=None, placed=3),
            dict(episode_id='c', split='val', scene_seed=2, start=50, length=30, control_steps=200, sigma=None, placed=4),
            dict(episode_id='d', split='test', scene_seed=3, start=80, length=10, control_steps=40, sigma=0., placed=4),
            dict(episode_id='e', split='train', scene_seed=4, start=90, length=10, control_steps=40, sigma=.05, placed=4)])
        rows, total = plan(index)
        self.assertEqual([r['episode_id'] for r in rows], ['a', 'c'])
        self.assertEqual([(r['compact_start'], r['count'], r['derived_start']) for r in rows], [(0, 25, 0), (25, 30, 50)])
        self.assertEqual(total, 55)

    def test_episode_frames_are_tiled_and_actions_checked(self):
        from assignment.training.data.extract_frames import write_episode
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 256, size=(4, 2, 128, 128, 3), dtype=np.uint8)
        raw = rng.normal(size=(17, 25)).astype(np.float32)
        actions = np.zeros((10, 125), np.float32)
        actions[5:7] = raw[:10].reshape(2, 125)
        row = dict(episode_id='x', derived_start=5, length=4, compact_start=1, count=3)

        def payload(steps=np.arange(4)*5, **kw):
            buffer = io.BytesIO()
            np.savez_compressed(buffer, rgb=rgb, actions=raw, rgb_steps=steps, **kw)
            return buffer.getvalue()

        frames = np.zeros((5, 128, 256, 3), np.uint8)
        write_episode(frames, actions, row, payload())
        for k in range(3):
            np.testing.assert_array_equal(frames[1+k], np.concatenate([rgb[k, 0], rgb[k, 1]], axis=1))
        self.assertFalse(frames[[0, 4]].any())
        with self.assertRaisesRegex(ValueError, 'RGB steps'):
            write_episode(frames, actions, row, payload(steps=np.array([0, 5, 15, 20])))
        actions[6, 0] += 1
        with self.assertRaisesRegex(ValueError, 'Actions disagree'):
            write_episode(frames, actions, row, payload())


class JointFixture(unittest.TestCase):
    """Derived cache, latent statistics and compact pixel frames; ep0/ep3 train and ep2 val are eligible."""

    def setUp(self):
        from assignment.training.data.extract_frames import plan
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache, self.latents, self.frames = self.root/'cache', self.root/'latents', self.root/'frames'
        for folder in (self.cache, self.latents, self.frames):
            folder.mkdir()
        specs = [('train', 30, 120, .02, 4), ('train', 20, 90, None, 3), ('val', 30, 125, .01, 4),
                 ('train', 22, 200, .03, 4), ('test', 10, 40, 0., 4)]
        episodes, start = [], 0
        for scene, (split, length, control, sigma, placed) in enumerate(specs):
            episodes.append(dict(episode_id=f'ep{scene}', scene_seed=scene, split=split, start=start, length=length,
                                 control_steps=control, sigma=sigma, placed=placed, outcome='x'))
            start += length
        self.index = dict(frames=start, stride=5, action_dim=125, action_mean=[.1]*25, action_std=[2.]*25,
                          frame_shape=list(SHAPE), episodes=episodes)
        (self.cache/'index.json').write_text(json.dumps(self.index))
        rng = np.random.default_rng(0)
        self.raw_actions = rng.uniform(-1, 1, size=(start, 125)).astype(np.float32)
        self.raw_actions.tofile(self.cache/'actions.f32')
        rng.normal(size=(start, DIM)).astype(np.float16).tofile(self.latents/'latents.f16')
        (self.latents/'latents.json').write_text(json.dumps(dict(frames=start, dim=DIM, model='wm.pt',
                                                                 mean=[.5]*DIM, std=[2.]*DIM)))
        rows, total = plan(self.index)
        frames = np.memmap(self.frames/'frames.u8', np.uint8, 'w+', shape=(total, *SHAPE))
        for r in rows:
            for k in range(r['count']):
                frames[r['compact_start']+k] = code(r['derived_start']+k)
        frames.flush()
        (self.frames/'frames.json').write_text(json.dumps(dict(frames=total, frame_shape=list(SHAPE), episodes=rows)))
        (self.frames/'COMPLETE').write_text('{}')

    def data(self, split='train'):
        from assignment.training.training.joint_finetune import JointData
        return JointData(self.cache, self.latents, self.frames, split)


@unittest.skipIf(torch is None, 'torch is not installed')
class JointDataTests(JointFixture):
    def test_batches_match_the_v3_fh_actor_data(self):
        from assignment.training.training.distill_policy import SuccessHistoryData
        data = self.data()
        reference = SuccessHistoryData(self.cache, self.latents, 'train', actions=8, frames=3)
        anchors, offsets = np.array([0, 1, 2, 23, 80, 85, 100]), np.array([1, 3, 16, 1, 2, 5, 1])
        b = data.load(anchors, offsets)
        starts = np.array([0, 0, 0, 0, 80, 80, 80])
        want = np.maximum(np.stack([anchors-3, anchors-2, anchors-1, anchors, anchors+1, anchors+offsets], 1),
                          starts[:, None])
        np.testing.assert_array_equal(decode(b['frames'].numpy()), want)
        np.testing.assert_array_equal(b['frames_valid'].numpy(), (anchors[:, None]-3+np.arange(3)) >= starts[:, None])
        history, valid = reference.history_at(anchors)
        np.testing.assert_array_equal(b['history'].numpy(), history.numpy())
        np.testing.assert_array_equal(b['history_valid'].numpy(), valid.numpy())
        chunk, mask = reference.batch_at(anchors, offsets)[4:6]
        np.testing.assert_array_equal(b['chunk'].numpy(), chunk.numpy())
        np.testing.assert_array_equal(b['mask'].numpy(), mask.numpy())
        np.testing.assert_array_equal(b['wm_valid'].numpy(), anchors-2 >= starts)
        np.testing.assert_array_equal(b['future_valid'].numpy(), np.ones((7, 1), bool))
        for row, anchor in enumerate(anchors):
            for slot, block in enumerate(anchor-2+np.arange(3)):
                want = (self.raw_actions[block]-.1)/2 if block >= starts[row] else np.zeros(125, np.float32)
                np.testing.assert_allclose(b['wm_actions'][row, slot].numpy(), want, atol=1e-6)
        with self.assertRaisesRegex(ValueError, '1..R'):
            data.load(np.array([23]), np.array([2]))

    def test_rollout_targets_and_blocks_stop_at_the_last_pre_stop_frame(self):
        data = self.data()
        # Episode ep0: anchors 0..23 (n = 24). Anchor 21 has R = 3; anchor 5 has R = 16.
        anchors, offsets = np.array([21, 5, 81]), np.array([3, 16, 2])
        b = data.load(anchors, offsets, steps=4)
        frames = decode(b['frames'].numpy())
        self.assertEqual(frames.shape, (3, 9))
        np.testing.assert_array_equal(frames[0], [18, 19, 20, 21, 22, 23, 24, 24, 24])
        np.testing.assert_array_equal(frames[1], [2, 3, 4, 5, 6, 7, 8, 9, 21])
        np.testing.assert_array_equal(frames[2], [80, 80, 80, 81, 82, 83, 84, 85, 83])
        np.testing.assert_array_equal(b['future_valid'].numpy(), [[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(tuple(b['wm_actions'].shape), (3, 6, 125))
        valid = np.array([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], bool)
        for row, anchor in enumerate(anchors):
            for slot, block in enumerate(anchor-2+np.arange(6)):
                want = (self.raw_actions[block]-.1)/2 if valid[row, slot] else np.zeros(125, np.float32)
                np.testing.assert_allclose(b['wm_actions'][row, slot].numpy(), want, atol=1e-6)
        np.testing.assert_array_equal(b['wm_valid'].numpy(), [True, True, False])

    def test_draws_are_uniform_in_r_and_windows_have_full_horizon(self):
        data = self.data()
        anchors, offsets = data.draw(np.random.default_rng(0), 20000)
        r = data.remaining[data.positions(anchors)]
        self.assertTrue(((offsets >= 1) & (offsets <= r)).all())
        full = offsets[r == 16]
        np.testing.assert_allclose(np.bincount(full, minlength=17)[1:]/len(full), 1/16, atol=.01)
        val = self.data('val')
        windows = val.rollout_windows(np.random.default_rng(0), 4)
        first = decode(windows['frames'].numpy())[:, 0]
        self.assertTrue(((first >= 50) & (first <= 57)).all())
        np.testing.assert_array_equal(decode(windows['frames'].numpy()), first[:, None]+np.arange(19))

    def test_layout_must_match_the_actor_anchors(self):
        meta = json.loads((self.frames/'frames.json').read_text())
        meta['episodes'][0]['count'] -= 1
        (self.frames/'frames.json').write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            self.data()


@unittest.skipIf(torch is None, 'torch is not installed')
class JointModelTests(JointFixture):
    def models(self):
        from assignment.training.training.distill_policy import FrameHistoryGoalPolicy, v3_actor_config
        from assignment.training.training.jepa import JEPAConfig, StackJEPA
        from assignment.training.training.joint_finetune import IntentHead, Joint
        torch.manual_seed(0)
        wm = StackJEPA(JEPAConfig(method='smwm', context=3, image=SHAPE[:2], patch=8, dim=DIM, lam=1.))
        actor = FrameHistoryGoalPolicy(v3_actor_config(FrameHistoryGoalPolicy, latent_dim=DIM, dim=16, depth=2,
                                                       heads=2, mlp=32))
        return Joint(wm, actor, IntentHead(DIM, 125)).train()

    def checkpoints(self):
        from assignment.training.training.distill_policy import save_v3_policy
        from assignment.training.training.jepa import save_model
        model = self.models()
        wm, actor = self.root/'wm.pt', self.root/'actor.pt'
        save_model(wm, model.wm, dict(step=1, action_mean=[.1]*25, action_std=[2.]*25))
        save_v3_policy(actor, model.actor, dict(z_mean=[.5]*DIM, z_std=[2.]*DIM, action_mean=[.1]*125,
                                               action_std=[2.]*125, encoder=str(wm), step=7))
        return wm, actor

    def test_every_parameter_is_in_one_group(self):
        from assignment.training.training.joint_finetune import parameter_groups
        model = self.models()
        groups = parameter_groups(model)
        names = [n for g in groups.values() for n, _ in g]
        self.assertEqual(sorted(names), sorted(n for n, _ in model.named_parameters()))
        self.assertTrue(all(n.startswith(('wm.encoder.', 'wm.projector.')) for n, _ in groups['encoder']))
        self.assertTrue(groups['world_model'] and groups['intent'] and groups['actor'])

    def test_intent_gradient_reaches_the_encoder_only_in_the_intent_arm(self):
        from assignment.training.training.joint_finetune import losses
        data = self.data()
        b = data.load(np.array([3, 10, 82]), np.array([4, 2, 1]), steps=2)
        stats = dict(z_mean=torch.full((DIM,), .5), z_std=torch.full((DIM,), 2.))
        for intent_grad in (False, True):
            model = self.models()
            out = losses(model, b, stats['z_mean'], stats['z_std'], intent_grad, torch.Generator().manual_seed(0))
            self.assertEqual(tuple(out['pred'].shape), (3, 2))
            out['intent'].sum().backward()
            encoder = sum(float(p.grad.abs().sum()) for p in model.wm.encoder.parameters() if p.grad is not None)
            self.assertEqual(encoder > 0, intent_grad)
            self.assertTrue(all(p.grad is not None for p in model.intent.parameters()))
            self.assertTrue(all(p.grad is None for p in model.actor.parameters()))

    def test_differentiable_rollout_matches_the_planning_rollout(self):
        from assignment.training.training.joint_finetune import rollout
        model = self.models().eval()
        torch.manual_seed(1)
        context, actions = torch.randn(2, 3, DIM), torch.randn(2, 7, 125)
        want = model.wm.rollout(context, model.wm.action_encoder(actions), 5)
        torch.testing.assert_close(rollout(model.wm, context, actions, 5), want, rtol=1e-5, atol=1e-5)
        model.train()
        context.requires_grad_(True)
        rollout(model.wm, context, actions, 3)[:, -1].sum().backward()
        self.assertTrue(float(context.grad.abs().sum()) > 0)

    def test_batchnorm_keeps_running_statistics_in_training(self):
        model = self.models()
        norms = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        self.assertTrue(norms)
        self.assertTrue(all(not m.training for m in norms))
        self.assertTrue(model.wm.predictor.training and model.actor.training)
        before = [m.running_mean.clone() for m in norms]
        model.wm.encode(torch.zeros(2, 1, *SHAPE, dtype=torch.uint8))
        for m, b in zip(norms, before):
            torch.testing.assert_close(m.running_mean, b, rtol=0, atol=0)
        self.assertTrue(all(not m.training for m in model.train().modules() if m in norms))

    def test_intent_nll_is_a_gaussian_log_density(self):
        from assignment.training.training.joint_finetune import gaussian_nll
        mean, logvar = torch.zeros(1, 3), torch.log(torch.tensor([[.5, 1., 4.]]))
        target = torch.tensor([[1., -1., 2.]])
        want = -torch.distributions.Normal(mean, torch.exp(.5*logvar)).log_prob(target).mean(-1)
        torch.testing.assert_close(gaussian_nll(mean, logvar, target), want)
        # beta-NLL: same value scaled by sigma^(2 beta) per dimension, with the weight outside the gradient.
        logvar.requires_grad_(True)
        weighted = gaussian_nll(mean, logvar, target, beta=.5)
        nll = -torch.distributions.Normal(mean, torch.exp(.5*logvar.detach())).log_prob(target)
        torch.testing.assert_close(weighted, (nll*torch.exp(.5*logvar.detach())).mean(-1))
        weighted.sum().backward()
        plain = logvar.detach().clone().requires_grad_(True)
        gaussian_nll(mean, plain, target).sum().backward()
        torch.testing.assert_close(logvar.grad, plain.grad*torch.exp(.5*logvar.detach()))

    def test_trainer_writes_deployable_pairs_and_resumes(self):
        from assignment.training.training import joint_finetune as joint
        from assignment.training.training.distill_policy import load_v3_policy
        from assignment.training.training.jepa import load_model
        from assignment.training.training.train_goal_policy import sha256
        wm, actor = self.checkpoints()
        common = ['--cache', str(self.cache), '--latents', str(self.latents), '--frames', str(self.frames),
                  '--wm', str(wm), '--actor', str(actor), '--steps', '4', '--batch', '6', '--microbatch', '3',
                  '--warmup', '2', '--eval-every', '2', '--save-every', '2', '--state-every', '2', '--val-batch', '4',
                  '--rollout-windows', '3', '--workers', '0', '--device', 'cpu', '--rollout-steps', '3']
        joint.main([*common, '--out', str(self.root/'full'), '--intent-weight', '1'])
        out = self.root/'full'
        rows = [json.loads(line) for line in (out/'train-log.jsonl').read_text().splitlines()]
        evals = [r for r in rows if 'eval' in r]
        self.assertEqual([r['step'] for r in evals], [0, 2, 4])
        for key in ('actor', 'pred', 'inverse', 'intent', 'rollout_16', 'rank_top1_end', 'effective_rank'):
            self.assertTrue(np.isfinite(evals[-1]['eval'][key]))
        for folder in ('best', 'final', 'step-000002'):
            policy, info = load_v3_policy(out/folder/'actor.pt')
            model, wm_info = load_model(out/folder/'wm.pt')
            self.assertEqual(info['encoder'], str((out/folder/'wm.pt').resolve()))
            self.assertEqual(info['encoder_sha256'], sha256(out/folder/'wm.pt'))
            self.assertEqual(wm_info['action_mean'], [.1]*25)
            self.assertEqual(info['z_mean'], [.5]*DIM)
        run = json.loads((out/'run.json').read_text())
        self.assertEqual(run['selected']['step'], min(evals, key=lambda r: (r['eval']['actor'], r['step']))['step'])
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            joint.main([*common, '--out', str(out)])

    def test_resume_reproduces_the_uninterrupted_run(self):
        from assignment.training.training import joint_finetune as joint
        wm, actor = self.checkpoints()
        common = ['--cache', str(self.cache), '--latents', str(self.latents), '--frames', str(self.frames),
                  '--wm', str(wm), '--actor', str(actor), '--steps', '4', '--batch', '6', '--microbatch', '6',
                  '--warmup', '2', '--eval-every', '2', '--save-every', '100', '--state-every', '2',
                  '--val-batch', '4', '--rollout-windows', '3', '--workers', '0', '--device', 'cpu',
                  '--intent-weight', '0']
        joint.main([*common, '--out', str(self.root/'full')])
        # Stop the loader after two steps (the step-2 state is saved), then resume to step 4.
        real_loader = torch.utils.data.DataLoader

        class Two(real_loader):
            def __iter__(self):
                for i, item in enumerate(super().__iter__()):
                    if i == 2:
                        raise KeyboardInterrupt
                    yield item
        torch.utils.data.DataLoader = Two
        try:
            with self.assertRaises(KeyboardInterrupt):
                joint.main([*common, '--out', str(self.root/'cut')])
        finally:
            torch.utils.data.DataLoader = real_loader
        joint.main([*common, '--out', str(self.root/'cut'), '--resume'])
        a = torch.load(self.root/'full'/'train-state.pt', weights_only=False)
        b = torch.load(self.root/'cut'/'train-state.pt', weights_only=False)
        self.assertEqual((a['step'], b['step']), (4, 4))
        for key, value in a['ema'].items():
            torch.testing.assert_close(b['ema'][key], value, rtol=0, atol=1e-6, msg=key)


if __name__ == '__main__':
    unittest.main()
