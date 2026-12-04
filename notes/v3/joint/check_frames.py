"""Check the rebuilt pixels against the latent cache: encode random compact frames with the frozen smwm-c3
encoder (eval mode, bf16 autocast, like data/encode.py) and compare with latents.f16 at the derived index.

    python notes/v3/joint/check_frames.py --frames dataset/v3-frames --latents <latents-smwm-c3> --wm <model.pt>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.jepa import amp_dtype, autocast, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--frames', type=Path, required=True)
    p.add_argument('--latents', type=Path, required=True)
    p.add_argument('--wm', type=Path, required=True)
    p.add_argument('--count', type=int, default=4096)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    meta = json.loads((args.frames/'frames.json').read_text())
    stats = json.loads((args.latents/'latents.json').read_text())
    frames = np.memmap(args.frames/'frames.u8', np.uint8, 'r', shape=(meta['frames'], *meta['frame_shape']))
    z = np.memmap(args.latents/'latents.f16', np.float16, 'r', shape=(stats['frames'], stats['dim']))
    derived = np.concatenate([r['derived_start']+np.arange(r['count']) for r in meta['episodes']])
    pick = np.sort(np.random.default_rng(0).choice(meta['frames'], size=args.count, replace=False))
    model, _ = load_model(args.wm, 'cuda')
    out = []
    with torch.no_grad(), autocast(amp_dtype()):
        for lo in range(0, len(pick), 512):
            x = torch.from_numpy(np.ascontiguousarray(frames[pick[lo:lo+512]])).cuda()
            out.append(model.encode(x[:, None])[:, 0].float().cpu().numpy().astype(np.float16))
    new = np.concatenate(out).astype(np.float32)
    old = z[derived[pick]].astype(np.float32)
    diff = np.abs(new-old)
    cos = (new*old).sum(1)/np.linalg.norm(new, axis=1)/np.linalg.norm(old, axis=1)
    # Nearest cached latent among the sampled ones: a misaligned frame would match a different index.
    d = (new**2).sum(1)[:, None]+(old**2).sum(1)[None]-2*new@old.T
    report = dict(frames=int(len(pick)), max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                  latent_abs_mean=float(np.abs(old).mean()), cosine_min=float(cos.min()), cosine_mean=float(cos.mean()),
                  nearest_is_self=float((d.argmin(1) == np.arange(len(pick))).mean()))
    print(json.dumps(report))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1)+'\n')


if __name__ == '__main__':
    main()
