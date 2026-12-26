"""Build a standalone gallery replaying JEPA v2 training inputs, not weights.

Run: python -m alignheb.jepa_v2_gallery [--device cpu|mps]
"""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .jepa_v2 import (COLS, HEIGHT, OUTPUT, PATCH, ROWS, TOKENS, WIDTH,
                      build_model, sample_masks)
from .jepa_v2_cache import Windows
from .jepa_v2_data import training_window

STEPS = (1, 100, 250, 400, 500)
MODES = ('ema', 'sphere', 'sphere_ema')


def replay(windows, steps=STEPS, batch_size=8, seed=731):
    """Consume the exact two RNG streams in Windows.batch/sample_masks order."""
    steps = sorted(set(steps))
    if not steps or steps[0] < 1:
        raise ValueError('steps must be positive')
    rng, mask_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    result = []
    for step in range(1, steps[-1] + 1):
        indices = rng.integers(len(windows), size=batch_size)
        images, bodies, widths, records = [], [], [], []
        for i in indices:
            line = windows.lines[int(i)]
            x = int(rng.integers(max(1, line['width'] - WIDTH + 1)))
            start, width = line['offset'], line['width']
            strip = windows.ink[start:start + HEIGHT * width].reshape(HEIGHT, width)
            images.append(training_window(strip, x))
            bodies.append(line['body'])
            widths.append(min(width, WIDTH))
            records.append(dict(page=line['page'], line=line['id'], x=x, width=width))
        hidden = sample_masks(bodies, widths, mask_rng)
        if step in steps:
            result.append(dict(step=step, images=np.array(images), hidden=hidden, records=records))
    return result


def png(image):
    out = io.BytesIO()
    Image.fromarray(np.uint8(np.clip(1 - image, 0, 1) * 255)).save(out, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode('ascii')


def pack_vectors(vectors):
    """Quantize unit vectors; retain norms separately. Cosines are approximate."""
    norms = np.linalg.norm(vectors, axis=-1)
    unit = vectors / np.maximum(norms[..., None], 1e-12)
    data = np.rint(np.clip(unit * 127, -127, 127)).astype(np.int8)
    return base64.b64encode(data.tobytes()).decode('ascii'), np.round(norms, 4).tolist()


def build_data(batches, checkpoints=OUTPUT, device='cpu'):
    examples = []
    for batch in batches:
        for slot, (image, hidden, record) in enumerate(zip(batch['images'], batch['hidden'], batch['records'])):
            mask = np.zeros(TOKENS, dtype=bool)
            mask[hidden] = True
            ink = image[0].reshape(ROWS, PATCH, COLS, PATCH).mean(axis=(1, 3))
            examples.append(dict(step=batch['step'], slot=slot + 1, **record,
                                 image=png(image[0]), hidden=hidden.tolist(),
                                 ink=np.round(ink.ravel(), 4).tolist()))
    models = {}
    for mode in MODES:
        checkpoint = torch.load(Path(checkpoints) / (mode + '.pt'), map_location='cpu', weights_only=True)
        if checkpoint['seed'] != 731 or checkpoint['batch_size'] != 8 or checkpoint['steps'] < max(b['step'] for b in batches):
            raise ValueError(f'{mode} checkpoint does not match replay parameters')
        model = build_model().to(device).eval()
        model.load_state_dict(checkpoint['model'])
        all_full, all_other = [], []
        with torch.inference_mode():
            for batch in batches:
                x = torch.as_tensor(batch['images'], device=device)
                hidden = torch.as_tensor(batch['hidden'], device=device)
                full = model.encode(x)
                pred, visible = model.predict_with_features(x, hidden)
                other = torch.empty_like(full)
                mask = torch.ones(full.shape[:2], dtype=torch.bool, device=device)
                mask.scatter_(1, hidden, False)
                other[mask] = visible.reshape(-1, full.shape[-1])
                other.scatter_(1, hidden.unsqueeze(-1).expand_as(pred), pred)
                all_full.append(full.cpu().numpy())
                all_other.append(other.cpu().numpy())
        full, full_norm = pack_vectors(np.concatenate(all_full))
        other, other_norm = pack_vectors(np.concatenate(all_other))
        models[mode] = dict(full=full, other=other, fullNorm=full_norm,
                            otherNorm=other_norm, steps=checkpoint['steps'])
        print(f'Encoded {mode}', flush=True)
    return dict(examples=examples, models=models, dim=model.dim, rows=ROWS, cols=COLS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, default=OUTPUT / 'gallery.html')
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    data = build_data(replay(Windows('train')), device=args.device)
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    page = template.replace('/* GALLERY_DATA */', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding='utf-8')
    print(f'Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
