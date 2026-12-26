"""Scale the v3 sphere experiment on real, mixed, or synthetic windows."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import jepa_v3 as v3
from .jepa_v2 import objective
from .jepa_v3_train import Windows, build_cache, OUTPUT as V3_OUTPUT

OUTPUT = Path(__file__).resolve().parent / '.jepa' / 'scale'
SUMMARY_DIR = Path(__file__).resolve().parent
MILESTONES = (500, 1000, 2000, 3500, 5000)


def train(windows, arm, steps=5000, seed=731, device='mps', synthetic=None,
          output=OUTPUT, summary_dir=SUMMARY_DIR):
    """Train continuously from scratch; each checkpoint is v3-eval compatible."""
    if arm not in ('real', 'mixed', 'synthetic') or steps < 1:
        raise ValueError('invalid arm or steps')
    if arm != 'synthetic' and windows is None:
        raise ValueError('real windows are required')
    if arm != 'real' and synthetic is None:
        from .jepa_scale_data import Synthetic
        synthetic = Synthetic('train')
    output, summary_dir = Path(output), Path(summary_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng, mask_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    synthetic_rng = np.random.default_rng(seed + 3)
    reg_rng = torch.Generator(device='cpu').manual_seed(seed + 2)
    model = v3.build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    config = dict(mode='sphere', arm=arm, steps=steps, batch_size=8, device=str(device),
                  seed=seed, mask_seed=seed + 1, reg_seed=seed + 2,
                  synthetic_seed=seed + 3, lr=.0003, decay=.99, reg_weight=.01,
                  grad_clip=2., patch=v3.PATCH, targets=v3.TARGETS,
                  optimizer='AdamW', weight_decay=.01)
    counts = {'real': 0, 'synthetic': 0}
    ink_sum = {'real': 0., 'synthetic': 0.}
    loss_sum = np.zeros(3, dtype=np.float64)
    history = []
    started = time.monotonic()
    for step in range(1, steps + 1):
        real_n = {'real': 8, 'mixed': 4, 'synthetic': 0}[arm]
        synth_n = 8 - real_n
        parts = []
        if real_n:
            # _batch consumes the same RNG sequence as the original v3 run.
            real, _ = windows._batch(real_n, rng)
            parts.append(real)
            counts['real'] += real_n
            ink_sum['real'] += float(real.sum(dtype=np.float64))
        if synth_n:
            fake = synthetic.batch(synth_n, synthetic_rng)
            if (not isinstance(fake, np.ndarray) or fake.dtype != np.float32
                    or fake.shape != (synth_n, 1, v3.HEIGHT, v3.WIDTH)
                    or not np.isfinite(fake).all()):
                raise ValueError('synthetic batch must be finite float32 Bx1x96x384')
            parts.append(fake)
            counts['synthetic'] += synth_n
            ink_sum['synthetic'] += float(fake.sum(dtype=np.float64))
        images = parts[0] if len(parts) == 1 else np.concatenate(parts)
        masks = v3.sample_masks(images, mask_rng)
        x = torch.as_tensor(images, device=device)
        hidden = torch.as_tensor(masks, device=device)
        loss, prediction, reg = objective(model, None, x, hidden, 'sphere', reg_rng, .01)
        if not torch.isfinite(loss):
            raise RuntimeError(f'nonfinite loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        values = [loss.item(), prediction.item(), reg.item()]
        if not np.isfinite(values).all():
            raise RuntimeError(f'nonfinite metrics at step {step}')
        loss_sum += values
        if step == 1 or step % 100 == 0 or step == steps:
            entry = dict(step=step, loss=values[0], prediction=values[1],
                         regularizer=values[2], seconds=time.monotonic() - started)
            history.append(entry)
            print(arm, entry, flush=True)
        if step in MILESTONES or step == steps:
            # Do not move the live model: its optimizer must continue unchanged.
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            checkpoint_config = dict(config, steps=step)
            checkpoint = dict(model=state, teacher=state, config=checkpoint_config,
                              history=list(history))
            path = output / f'{arm}-{seed}-{step}.pt'
            torch.save(checkpoint, path)
            summary = dict(config=checkpoint_config, history=history, source_counts=counts,
                           ink_fraction={key: (ink_sum[key] / (count * v3.HEIGHT * v3.WIDTH)
                                               if count else None)
                                         for key, count in counts.items()},
                           mean_losses=dict(zip(('loss', 'prediction', 'regularizer'),
                                                (loss_sum / step).tolist())),
                           finite_checks=dict(loss=True, metrics=True, gradients=True),
                           seconds=time.monotonic() - started, checkpoint=str(path))
            summary_path = summary_dir / f'jepa-scale-{arm}-{seed}.json'
            summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('real', 'mixed', 'synthetic'), required=True)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    windows = None
    if args.arm != 'synthetic':
        if not (V3_OUTPUT / 'cache.json').exists():
            build_cache()
        windows = Windows('train')
    train(windows, args.arm, args.steps, args.seed, args.device)


if __name__ == '__main__':
    main()
