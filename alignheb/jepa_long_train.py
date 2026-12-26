"""Paired long-run JEPA and masked-pixel training on mixed windows."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import jepa_v3 as v3
from .jepa_scale_augment import scale_windows
from .jepa_v2 import objective
from .jepa_v3_train import Windows, build_cache, OUTPUT as V3_OUTPUT

OUTPUT = Path(__file__).resolve().parent / '.jepa' / 'long'
SUMMARY_DIR = Path(__file__).resolve().parent
MILESTONES = (500, 5000, 10000, 15000, 25000, 30000, 40000, 50000)


def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.')
    try:
        with os.fdopen(fd, 'wb') as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _pixel_targets(x, hidden):
    patches = F.unfold(F.pad(x, (v3.PAD_X, v3.PAD_X, v3.PAD_Y, v3.PAD_Y)),
                       kernel_size=v3.PATCH, stride=v3.PATCH).transpose(1, 2)
    return patches.gather(1, hidden.unsqueeze(-1).expand(-1, -1, v3.PATCH ** 2))


def train(windows, arm, steps=25000, seed=731, device='mps', synthetic=None,
          output=OUTPUT, summary_dir=SUMMARY_DIR, scale_sigma=0., warm_start=None,
          checkpoint_every=100, on_checkpoint=None):
    """Train or resume.

    ``warm_start`` is a checkpoint file containing model (and, for pixel,
    head) weights; optimizer, RNGs and step start fresh. Its SHA-256 identity
    is recorded and must match on resume. ``on_checkpoint(step, latest,
    milestone, summary)`` is called after all local atomic writes complete;
    paths are pathlib Paths, and milestone is None on non-milestone saves.
    Callback exceptions propagate. No cloud operations are performed here.
    """
    if arm not in ('jepa', 'pixel') or steps < 1:
        raise ValueError('invalid arm or steps')
    if not np.isfinite(scale_sigma) or not 0 <= scale_sigma <= 1 or checkpoint_every < 1:
        raise ValueError('invalid scale sigma or checkpoint interval')
    if synthetic is None:
        from .jepa_long_data import StrongSynthetic
        synthetic = StrongSynthetic('train')
    output, summary_dir = Path(output), Path(summary_dir)
    latest = output / f'{arm}-{seed}-latest.pt'
    summary_path = summary_dir / f'jepa-long-{arm}-{seed}.json'
    torch.manual_seed(seed)
    rng, mask_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    synthetic_rng = np.random.default_rng(seed + 3)
    augmentation_rng = np.random.default_rng(seed + 4)
    reg_rng = torch.Generator(device='cpu').manual_seed(seed + 2)
    model = v3.build_model().to(device)
    head = nn.Linear(272, 784).to(device) if arm == 'pixel' else None
    parameters = list(model.parameters()) + (list(head.parameters()) if head else [])
    optimizer = torch.optim.AdamW(parameters, lr=.0003)
    config = dict(mode='sphere' if arm == 'jepa' else 'pixel', arm=arm,
                  steps=steps, batch_size=8, device=str(device), seed=seed,
                  mask_seed=seed + 1, reg_seed=seed + 2, synthetic_seed=seed + 3,
                  lr=.0003, decay=.99, reg_weight=.01 if arm == 'jepa' else 0.,
                  grad_clip=2., patch=v3.PATCH, targets=v3.TARGETS,
                  optimizer='AdamW', weight_decay=.01)
    # Missing values in older checkpoints represent the historical defaults.
    config.update(scale_sigma=float(scale_sigma), augmentation_seed=seed + 4,
                  checkpoint_every=checkpoint_every,
                  warm_start_sha256=(hashlib.sha256(Path(warm_start).read_bytes()).hexdigest()
                                     if warm_start is not None else None))
    history, digest, start_step = [], bytes(32), 0
    loss_sum = np.zeros(3, dtype=np.float64)
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        old = state['config']
        for key in config:
            legacy = {'scale_sigma': 0., 'augmentation_seed': seed + 4,
                      'checkpoint_every': 100, 'warm_start_sha256': None}
            if key not in ('steps',) and old.get(key, legacy.get(key)) != config[key]:
                raise ValueError(f'incompatible resume configuration: {key}')
        start_step = state['step']
        if start_step > steps:
            raise ValueError('latest checkpoint is beyond requested steps')
        model.load_state_dict(state['model'])
        if head:
            head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['rng']
        mask_rng.bit_generator.state = state['mask_rng']
        synthetic_rng.bit_generator.state = state['synthetic_rng']
        if 'augmentation_rng' in state:
            augmentation_rng.bit_generator.state = state['augmentation_rng']
        elif scale_sigma:
            raise ValueError('checkpoint lacks augmentation RNG state')
        reg_rng.set_state(state['reg_rng'])
        torch.set_rng_state(state['torch_rng'])
        if str(device).startswith('mps') and state.get('mps_rng') is not None:
            torch.mps.set_rng_state(state['mps_rng'])
        if str(device).startswith('cuda') and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        history, digest = state['history'], bytes.fromhex(state['digest'])
        loss_sum = np.asarray(state['loss_sum'], dtype=np.float64)
    elif warm_start is not None:
        initial = torch.load(warm_start, map_location='cpu', weights_only=True)
        model.load_state_dict(initial['model'])
        if head:
            if initial.get('head') is None:
                raise ValueError('pixel warm-start checkpoint lacks head weights')
            head.load_state_dict(initial['head'])
    started = time.monotonic()
    for step in range(start_step + 1, steps + 1):
        real, _ = windows._batch(4, rng)
        fake = synthetic.batch(4, synthetic_rng)
        for name, batch in (('real', real), ('synthetic', fake)):
            if (not isinstance(batch, np.ndarray) or batch.dtype != np.float32
                    or batch.shape != (4, 1, v3.HEIGHT, v3.WIDTH)
                    or not np.isfinite(batch).all() or batch.min() < 0 or batch.max() > 1):
                raise ValueError(f'{name} batch must be finite float32 Bx1x96x384 in [0,1]')
        images = np.concatenate((real, fake))
        if scale_sigma:
            images = scale_windows(images, scale_sigma, augmentation_rng)
        masks = v3.sample_masks(images, mask_rng)
        digest = hashlib.sha256(digest + images.tobytes() + masks.tobytes()).digest()
        x, hidden = torch.as_tensor(images, device=device), torch.as_tensor(masks, device=device)
        if arm == 'jepa':
            loss, prediction, reg = objective(model, None, x, hidden, 'sphere', reg_rng, .01)
        else:
            logits = head(model.predict(x, hidden))
            loss = F.binary_cross_entropy_with_logits(logits, _pixel_targets(x, hidden))
            prediction, reg = loss, loss.new_zeros(())
        values = [loss.item(), prediction.item(), reg.item()]
        if not np.isfinite(values).all():
            raise RuntimeError(f'nonfinite metrics at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 2., error_if_nonfinite=True)
        optimizer.step()
        loss_sum += values
        if step == 1 or step % 100 == 0 or step == steps:
            history.append(dict(step=step, loss=values[0], prediction=values[1],
                                regularizer=values[2], digest=digest.hex()))
            print(arm, history[-1], flush=True)
        if step == 1 or step % checkpoint_every == 0 or step in MILESTONES or step == steps:
            if any(not torch.isfinite(p).all() for p in parameters):
                raise RuntimeError(f'nonfinite parameters at step {step}')
            checkpoint = dict(model=model.state_dict(), head=head.state_dict() if head else None,
                              config=dict(config, steps=step), history=list(history), digest=digest.hex())
            path = None
            if step in MILESTONES or step == steps:
                path = output / f'{arm}-{seed}-{step}.pt'
                _atomic(path, lambda f: torch.save(checkpoint, f))
            resume = dict(checkpoint, step=step, optimizer=optimizer.state_dict(),
                          rng=rng.bit_generator.state, mask_rng=mask_rng.bit_generator.state,
                          synthetic_rng=synthetic_rng.bit_generator.state, reg_rng=reg_rng.get_state(),
                          augmentation_rng=augmentation_rng.bit_generator.state,
                          torch_rng=torch.get_rng_state(),
                          mps_rng=torch.mps.get_rng_state() if str(device).startswith('mps') else None,
                          cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else None,
                          loss_sum=loss_sum.tolist())
            _atomic(latest, lambda f: torch.save(resume, f))
            summary = dict(config=dict(config, steps=step), history=history, digest=digest.hex(),
                           mean_losses=dict(zip(('loss', 'prediction', 'regularizer'), (loss_sum / step).tolist())),
                           source_counts={'real': 4 * step, 'synthetic': 4 * step},
                           finite_checks=dict(loss=True, metrics=True, gradients=True, parameters=True),
                           seconds=time.monotonic() - started, latest=str(latest))
            _atomic(summary_path, lambda f: f.write((json.dumps(summary, indent=2, allow_nan=False) + '\n').encode()))
            if on_checkpoint is not None:
                on_checkpoint(step, latest, path, summary_path)
    if start_step == steps:
        return json.loads(summary_path.read_text()) if summary_path.exists() else state
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('jepa', 'pixel'), required=True)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--steps', type=int, default=25000)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--scale-sigma', type=float, default=0.)
    parser.add_argument('--cache-dir', type=Path, default=None,
                        help='existing normalized v3 cache (never built if explicitly specified)')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--summary-dir', type=Path, default=SUMMARY_DIR)
    parser.add_argument('--warm-start', type=Path, help='checkpoint weights only; fresh optimizer and RNGs')
    parser.add_argument('--checkpoint-every', type=int, default=100)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    if (args.steps < 1 or args.checkpoint_every < 1 or args.threads < 1
            or not np.isfinite(args.scale_sigma) or not 0 <= args.scale_sigma <= 1):
        parser.error('steps, checkpoint-every and threads must be positive; scale-sigma must be finite and in [0,1]')
    torch.set_num_threads(args.threads)
    cache = args.cache_dir if args.cache_dir is not None else V3_OUTPUT
    if args.cache_dir is None and not (cache / 'cache.json').exists():
        build_cache()
    train(Windows('train', cache=cache), args.arm, args.steps, args.seed, args.device,
          output=args.output, summary_dir=args.summary_dir, scale_sigma=args.scale_sigma,
          warm_start=args.warm_start, checkpoint_every=args.checkpoint_every)


if __name__ == '__main__':
    main()
