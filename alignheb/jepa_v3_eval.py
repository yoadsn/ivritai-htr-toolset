"""Frozen v3 held-out retrieval evaluation; no training or checkpoint changes."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .jepa_v3 import (HEIGHT, WIDTH, PATCH, PAD_Y, PAD_X, ROWS, COLS,
                      TOKENS, build_model, sample_masks)

MODES = ('random', 'ema', 'sphere', 'sphere_ema')


def patch_bounds(pos):
    r, c = divmod(int(pos), COLS)
    return (max(0, r * PATCH - PAD_Y), min(HEIGHT, (r + 1) * PATCH - PAD_Y),
            max(0, c * PATCH - PAD_X), min(WIDTH, (c + 1) * PATCH - PAD_X))


def sample_windows(windows, count, rng):
    if not len(windows.pages):
        raise ValueError('empty cohort')
    indices = rng.choice(len(windows.pages), min(count, len(windows.pages)), replace=False)
    images = np.stack([windows.window(int(i), rng) for i in indices]).astype(np.float32)
    if images.shape[1:] != (1, HEIGHT, WIDTH) or not np.isfinite(images).all():
        raise ValueError('invalid windows')
    return images, np.asarray([str(windows.pages[i]) for i in indices])


def prepare(images, pages, rng):
    """Build ink-bearing hidden targets and three same-position ink-matched negatives."""
    masks = sample_masks(images, rng)
    records = []
    for i, hidden in enumerate(masks):
        for slot, pos in enumerate(hidden):
            y0, y1, x0, x1 = patch_bounds(pos)
            patch = images[i, 0, y0:y1, x0:x1]
            if (patch > .2).any():
                records.append((i, slot, int(pos), float(patch.mean())))
    choices = []
    valid = []
    for n, (i, _, pos, ink) in enumerate(records):
        others = [j for j, (ii, _, pp, _) in enumerate(records) if pp == pos and ii != i]
        if len(others) < 3:
            continue
        others.sort(key=lambda j: (abs(records[j][3] - ink), j))
        valid.append(n)
        choices.append([n] + others[:3])
    return masks, records, np.asarray(valid, dtype=int), np.asarray(choices, dtype=int).reshape(-1, 4)


def isolated(images, records):
    out = np.zeros((len(records), 1, HEIGHT, WIDTH), dtype=np.float32)
    for j, (i, _, pos, _) in enumerate(records):
        y0, y1, x0, x1 = patch_bounds(pos)
        out[j, :, y0:y1, x0:x1] = images[i, :, y0:y1, x0:x1]
    return out


def interpolate(images, masks, records):
    """Inverse-distance blend of nearest visible pixels in all four directions.

    Rays skip every masked patch, including adjacent targets; no target pixels
    can influence the reconstruction. Image boundaries contribute no values.
    """
    out = []
    for i, _, pos, _ in records:
        hidden = np.zeros((HEIGHT, WIDTH), dtype=bool)
        for p in masks[i]:
            y0, y1, x0, x1 = patch_bounds(p)
            hidden[y0:y1, x0:x1] = True
        y0, y1, x0, x1 = patch_bounds(pos)
        result = np.zeros((y1-y0, x1-x0), dtype=np.float32)
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                total = weight = 0.
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    y, x, d = yy + dy, xx + dx, 1
                    while 0 <= y < HEIGHT and 0 <= x < WIDTH and hidden[y, x]:
                        y, x, d = y + dy, x + dx, d + 1
                    if 0 <= y < HEIGHT and 0 <= x < WIDTH:
                        total += float(images[i, 0, y, x]) / d
                        weight += 1 / d
                result[yy-y0, xx-x0] = total / weight if weight else 0.
        out.append(result)
    return out


def accuracy(scores):
    scores = np.asarray(scores)
    if not len(scores):
        return np.array([], dtype=float)
    correct = scores[:, :1]
    return np.where((scores > correct + 1e-7).any(axis=1), 0.,
                    1. / (np.abs(scores - correct) <= 1e-7).sum(axis=1))


def page_summary(values, pages, seed, bootstrap=1000):
    values, pages = np.asarray(values, dtype=float), np.asarray(pages)
    finite = np.isfinite(values)
    values, pages = values[finite], pages[finite]
    unique = np.unique(pages)
    if not len(unique):
        return dict(mean=None, ci95=None, pages=0, n=0)
    means = np.array([values[pages == p].mean() for p in unique])
    rng = np.random.default_rng(seed)
    draws = rng.choice(means, (bootstrap, len(means)), replace=True).mean(axis=1)
    return dict(mean=float(means.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                pages=len(unique), n=len(values))


def run_batches(model, method, images, masks, device, batch_size):
    result = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            x = torch.as_tensor(images[start:start+batch_size], device=device)
            if method == 'encode':
                z = model.encode(x)
            else:
                h = torch.as_tensor(masks[start:start+batch_size], dtype=torch.long, device=device)
                z = model.predict(x, h)
            result.append(z.cpu().numpy())
    return np.concatenate(result) if result else np.empty((0,))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def collapse(features):
    ranks, cosines = [], []
    for pos in range(features.shape[1]):
        x = features[:, pos].astype(np.float64)
        if len(x) < 3:
            continue
        s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False) ** 2
        if s.sum() < 1e-20:
            ranks.append(0.)
        else:
            p = s[s > 0] / s.sum()
            ranks.append(float(np.exp(-(p * np.log(p)).sum())))
        z = unit(x)
        cosines.append(float(((z.sum(axis=0)**2).sum() - (z*z).sum()) / (len(z)*(len(z)-1))))
    return dict(effective_rank_mean=float(np.mean(ranks)) if ranks else None,
                same_position_cosine_mean=float(np.mean(cosines)) if cosines else None,
                positions=len(ranks), rank_definition='entropy effective rank of centered covariance per position')


def evaluate(model, teacher, data, device, batch_size, seed):
    images, pages, masks, records, valid, choices, pixel_scores, shuffled = data
    model.eval().to(device)
    teacher.eval().to(device)
    full = run_batches(teacher, 'encode', images, None, device, batch_size)
    prediction = run_batches(model, 'predict', images, masks, device, batch_size)
    shuffled_pred = run_batches(model, 'predict', images[shuffled], masks, device, batch_size)
    blank_pred = run_batches(model, 'predict', np.zeros_like(images), masks, device, batch_size)
    iso = isolated(images, records)
    enc = run_batches(teacher, 'encode', iso, None, device, batch_size)
    if not len(valid):
        return {'retrieval': {'n': 0, 'reason': 'fewer than four ink targets at every masked position'},
                'collapse': collapse(full)}
    target = np.array([enc[j, rec[2]] for j, rec in enumerate(records)])
    ii = np.array([records[j][0] for j in valid])
    slots = np.array([records[j][1] for j in valid])
    pos = np.array([records[j][2] for j in valid])
    candidate = unit(target[choices])
    def score(q):
        return accuracy((unit(q)[:, None, :] * candidate).sum(axis=-1))
    scores = {'model': score(prediction[ii, slots]),
              'shuffled_context': score(shuffled_pred[ii, slots]),
              'blank_context': score(blank_pred[ii, slots]),
              'pixel_interpolation': pixel_scores,
              'chance': np.full(len(ii), .25)}
    p = pages[ii]
    summary = {k: page_summary(v, p, seed) for k, v in scores.items()}
    differences = {k: page_summary(scores['model'] - v, p, seed)
                   for k, v in scores.items() if k != 'model'}
    contextual = (unit(prediction[ii, slots]) * unit(full[ii, pos])).sum(-1)
    shuffled_cos = (unit(shuffled_pred[ii, slots]) * unit(full[ii, pos])).sum(-1)
    return {'retrieval': {'n': len(ii), 'candidates': 4, 'scores': summary,
                          'paired_model_minus': differences},
            'contextual_teacher_cosine': {'model': page_summary(contextual, p, seed),
                'shuffled_context': page_summary(shuffled_cos, p, seed),
                'paired_difference': page_summary(contextual - shuffled_cos, p, seed)},
            'collapse': collapse(full)}


def make_data(images, pages, seed):
    rng = np.random.default_rng(seed)
    masks, records, valid, choices = prepare(images, pages, rng)
    # Permuting windows by a nonzero rotation is a strict derangement; the
    # original query masks, not the donor masks, are used for all predictions.
    shuffled = np.roll(np.arange(len(images)), 1)
    if len(images) < 2:
        raise ValueError('at least two windows required')
    recon = interpolate(images, masks, [records[j] for j in valid])
    scores = []
    for k, candidates in enumerate(choices):
        patches = []
        for j in candidates:
            i, _, pos, _ = records[j]
            y0, y1, x0, x1 = patch_bounds(pos)
            patches.append(images[i, 0, y0:y1, x0:x1])
        scores.append([-float(np.mean((recon[k] - p) ** 2)) for p in patches])
    return images, pages, masks, records, valid, choices, accuracy(np.asarray(scores).reshape(-1, 4)), shuffled


def load_models(mode):
    if mode == 'random':
        torch.manual_seed(731)
        model = build_model()
        return model, copy.deepcopy(model)
    checkpoint = torch.load(Path('alignheb/.jepa/v3') / (mode + '.pt'),
                            map_location='cpu', weights_only=True)
    model, teacher = build_model(), build_model()
    model.load_state_dict(checkpoint['model'])
    teacher.load_state_dict(checkpoint['teacher'])
    return model, teacher


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=320)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--output', default='alignheb/jepa-v3-eval.json')
    args = parser.parse_args(argv)
    if args.count < 2 or args.batch_size < 1:
        parser.error('count must be >= 2 and batch-size >= 1')
    from .jepa_v3_train import Windows
    if args.device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    rng = np.random.default_rng(args.seed)
    cohorts = {}
    for n, split in enumerate(('later', 'other')):
        images, pages = sample_windows(Windows(split), args.count, rng)
        cohorts[split] = make_data(images, pages, args.seed + n + 1)
    report = {'seed': args.seed, 'count': args.count, 'device': args.device,
              'method': 'Identical sampled windows, masks, negatives and shuffled donors across models; four-way same-position ink-matched isolated targets. Equal-page means and paired page bootstrap.',
              'limitations': ['Only masked ink targets with three same-position alternatives are scored; negatives are matched on mean ink, not glyph identity.',
                  'Shuffled donors may come from the same page. Held-out pages need not be held-out writers. Windows are sampled without replacement by dataset index.',
                  'Interpolation uses inverse-distance blending of four visible directional rays, not a learned inpainting baseline. No transcription or semantic correctness is measured.',
                  'No ruling sensitivity or uniformly scattered control was measured.'], 'models': {}}
    for mode in MODES:
        model, teacher = load_models(mode)
        report['models'][mode] = {name: evaluate(model, teacher, data, args.device, args.batch_size, args.seed)
                                  for name, data in cohorts.items()}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
