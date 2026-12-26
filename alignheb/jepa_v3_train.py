"""Build a lossless normalized cache and run the paired v3 JEPA canary."""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import jepa_v3 as v3
from .jepa_v2 import objective, update_ema
from .jepa_v2_cache import Windows as V2Windows, SPLITS
from .jepa_v3_data import normalize

OUTPUT = Path(__file__).resolve().parent / '.jepa' / 'v3'
SUMMARY = Path(__file__).resolve().parent / 'jepa-v3-train.json'


def build_cache(output=OUTPUT):
    """Normalize whole v2 strips, keeping only windows without padding."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / 'ink.f32.tmp'
    records, skipped, offset = [], {}, 0
    try:
        with tmp.open('wb') as dest:
            for split in SPLITS:
                source = V2Windows(split)
                skipped[split] = 0
                for line in source.lines:
                    width, start = line['width'], line['offset']
                    strip = source.ink[start:start + 192 * width].reshape(192, width)
                    normalized, geometry = normalize(strip, page=line['page'], line_id=line['id'])
                    if normalized.shape[1] < v3.WIDTH:
                        skipped[split] += 1
                        continue
                    normalized.tofile(dest)
                    records.append(dict(page=line['page'], id=line['id'], split=split,
                                        width=normalized.shape[1], offset=offset, geometry=geometry))
                    offset += normalized.size
                print(f'{split}: {len(source)} source lines, {skipped[split]} skipped', flush=True)
        metadata = dict(version=3, height=v3.HEIGHT, dtype='float32', size=offset,
                        lines=records, skipped=skipped)
        (output / 'cache.json.tmp').write_text(json.dumps(metadata), encoding='utf-8')
        os.replace(tmp, output / 'ink.f32')
        os.replace(output / 'cache.json.tmp', output / 'cache.json')
        return metadata
    finally:
        tmp.unlink(missing_ok=True)


class Windows:
    def __init__(self, split, cache=OUTPUT):
        if split not in SPLITS:
            raise ValueError('invalid split')
        cache = Path(cache)
        metadata = json.loads((cache / 'cache.json').read_text())
        if (metadata['version'] != 3 or metadata['height'] != v3.HEIGHT
                or metadata['dtype'] != 'float32'
                or (cache / 'ink.f32').stat().st_size != metadata['size'] * 4):
            raise ValueError('incompatible or incomplete v3 cache')
        self.ink = np.memmap(cache / 'ink.f32', dtype=np.float32, mode='r')
        self.lines = [line for line in metadata['lines'] if line['split'] == split]
        self.pages = np.array([line['page'] for line in self.lines])

    def __len__(self):
        return len(self.lines)

    def _window(self, i, rng):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        line = self.lines[i]
        width, start = line['width'], line['offset']
        x = int(rng.integers(width - v3.WIDTH + 1))
        strip = self.ink[start:start + v3.HEIGHT * width].reshape(v3.HEIGHT, width)
        return np.array(strip[:, x:x + v3.WIDTH][None], dtype=np.float32), {
            'page': line['page'], 'line': line['id'], 'x': x, 'width': width}

    def window(self, i, rng):
        return self._window(i, rng)[0]

    def _batch(self, n, rng):
        if n < 0 or (n and not len(self)):
            raise ValueError('invalid batch size or empty split')
        images = np.empty((n, 1, v3.HEIGHT, v3.WIDTH), dtype=np.float32)
        records = []
        for j, i in enumerate(rng.integers(len(self), size=n) if n else ()):
            images[j], record = self._window(int(i), rng)
            records.append(record)
        return images, records

    def batch(self, n, rng):
        return self._batch(n, rng)[0]


def train(windows, mode, steps=500, batch_size=8, device='mps', seed=731,
          lr=.0003, decay=.99, reg_weight=.01):
    if mode not in ('ema', 'sphere', 'sphere_ema') or steps < 1 or batch_size < 1:
        raise ValueError('invalid mode, steps or batch size')
    torch.manual_seed(seed)
    rng, mask_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    reg_rng = torch.Generator(device='cpu').manual_seed(seed + 2)
    model = v3.build_model().to(device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval() if mode != 'sphere' else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    config = dict(mode=mode, steps=steps, batch_size=batch_size, device=str(device),
                  seed=seed, mask_seed=seed + 1, reg_seed=seed + 2, lr=lr,
                  decay=decay, reg_weight=reg_weight, grad_clip=2., patch=v3.PATCH,
                  targets=v3.TARGETS, optimizer='AdamW', weight_decay=.01)
    history, audit = [], []
    started = time.monotonic()
    for step in range(1, steps + 1):
        images, records = windows._batch(batch_size, rng)
        masks = v3.sample_masks(images, mask_rng)
        padded = np.pad(images[:, 0], ((0, 0), (v3.PAD_Y, v3.PAD_Y), (v3.PAD_X, v3.PAD_X)))
        patches = padded.reshape(batch_size, v3.ROWS, v3.PATCH, v3.COLS, v3.PATCH).transpose(0, 1, 3, 2, 4).reshape(batch_size, v3.TOKENS, v3.PATCH, v3.PATCH)
        for j, record in enumerate(records):
            selected = patches[j, masks[j]]
            coords = [(int(k) // v3.COLS, int(k) % v3.COLS) for k in masks[j]]
            paired = any(abs(a[0]-b[0]) + abs(a[1]-b[1]) == 1
                         for i, a in enumerate(coords) for b in coords[i+1:])
            audit.append(dict(step=step, slot=j, **record, hidden=masks[j].tolist(),
                              ink_patches=int((selected.max(axis=(1, 2)) > .2).sum()),
                              target_ink=float(selected.sum()), window_ink=float(images[j].sum()),
                              paired=paired))
        x = torch.as_tensor(images, device=device)
        hidden = torch.as_tensor(masks, device=device)
        loss, prediction, reg = objective(model, teacher, x, hidden, mode, reg_rng, reg_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f'nonfinite loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        if teacher is not None:
            update_ema(teacher, model, decay)
        if step == 1 or step % 100 == 0 or step == steps:
            entry = dict(step=step, loss=loss.item(), prediction=prediction.item(),
                         regularizer=reg.item(), seconds=time.monotonic() - started)
            history.append(entry)
            print(mode, entry, flush=True)
    return dict(model=model.cpu().state_dict(),
                teacher=(teacher.cpu().state_dict() if teacher is not None else model.state_dict()),
                config=config, history=history, mask_audit=audit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if not (OUTPUT / 'cache.json').exists():
        build_cache()
    windows = Windows('train')
    summary = {'cache_counts': {split: len(Windows(split)) for split in SPLITS}, 'modes': {}}
    for mode in ('ema', 'sphere', 'sphere_ema'):
        result = train(windows, mode, args.steps, args.batch, args.device)
        torch.save(result, OUTPUT / (mode + '.pt'))
        audit = result['mask_audit']
        summary['modes'][mode] = dict(config=result['config'], history=result['history'],
            mask_audit={'windows': len(audit),
                        'ink_target_rate': sum(a['ink_patches'] for a in audit) / (len(audit) * v3.TARGETS),
                        'paired_window_rate': sum(a['paired'] for a in audit) / len(audit)})
        SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
