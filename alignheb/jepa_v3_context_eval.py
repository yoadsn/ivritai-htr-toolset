"""Frozen contextual-candidate v3 retrieval evaluation; no training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import jepa_v3_eval as ev


def candidate_images(images, masks, records, valid, choices, start, stop):
    """Construct alternatives without exposing any query hidden pixels."""
    batch = []
    positions = []
    for k in range(start, stop):
        query, _, pos, _ = records[valid[k]]
        base = images[query].copy()
        for hidden in masks[query]:
            y0, y1, x0, x1 = ev.patch_bounds(hidden)
            base[:, y0:y1, x0:x1] = 0
        y0, y1, x0, x1 = ev.patch_bounds(pos)
        for choice in choices[k]:
            donor, _, donor_pos, _ = records[choice]
            if donor_pos != pos:
                raise ValueError('candidate position differs from query')
            candidate = base.copy()
            candidate[:, y0:y1, x0:x1] = images[donor, :, y0:y1, x0:x1]
            batch.append(candidate)
            positions.append(pos)
    return np.stack(batch), np.asarray(positions)


def evaluate(model, teacher, data, device, batch_size, seed):
    images, pages, masks, records, valid, choices, _, shuffled = data
    if not len(valid):
        return {'n': 0, 'reason': 'fewer than four ink targets at every masked position'}
    model.eval().to(device)
    teacher.eval().to(device)
    pred = ev.run_batches(model, 'predict', images, masks, device, batch_size)
    shuffled_pred = ev.run_batches(model, 'predict', images[shuffled], masks, device, batch_size)
    ii = np.asarray([records[j][0] for j in valid])
    slots = np.asarray([records[j][1] for j in valid])
    scores = {'model': [], 'shuffled_context': []}
    # Batch by query; each teacher input is one contextualized candidate.
    queries_per_batch = max(1, batch_size // 4)
    for start in range(0, len(valid), queries_per_batch):
        stop = min(start + queries_per_batch, len(valid))
        inputs, positions = candidate_images(images, masks, records, valid, choices, start, stop)
        encoded = ev.run_batches(teacher, 'encode', inputs, None, device, batch_size)
        targets = ev.unit(encoded[np.arange(len(encoded)), positions].reshape(stop-start, 4, -1))
        for name, predictions in (('model', pred), ('shuffled_context', shuffled_pred)):
            q = ev.unit(predictions[ii[start:stop], slots[start:stop]])
            scores[name].extend(ev.accuracy((q[:, None, :] * targets).sum(axis=-1)))
    scores = {k: np.asarray(v) for k, v in scores.items()}
    scores['chance'] = np.full(len(valid), .25)
    p = pages[ii]
    return {'n': len(valid), 'candidates': 4,
            'scores': {k: ev.page_summary(v, p, seed) for k, v in scores.items()},
            'paired_model_minus': {
                k: ev.page_summary(scores['model'] - scores[k], p, seed)
                for k in ('shuffled_context', 'chance')}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=320)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--output', default='alignheb/jepa-v3-context.json')
    args = parser.parse_args(argv)
    if args.count < 2 or args.batch_size < 1:
        parser.error('count must be >= 2 and batch-size >= 1')
    from .jepa_v3_train import Windows
    if args.device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    rng = np.random.default_rng(args.seed)
    cohorts = {}
    for n, split in enumerate(('later', 'other')):
        images, pages = ev.sample_windows(Windows(split), args.count, rng)
        cohorts[split] = ev.make_data(images, pages, args.seed + n + 1)
    report = {
        'seed': args.seed, 'count': args.count, 'device': args.device,
        'method': ('Same sampling, masks, ink-matched choices and shuffled donors as jepa_v3_eval. '
                   'For each query, blank all hidden patches, paste each candidate at the target, '
                   'and compare its teacher embedding with student predictions. Equal-page means '
                   'and paired page bootstrap (1000 draws). No training.'),
        'limitations': [
            'Teacher representations can react to paste seams and shared visible context, not just candidate content.',
            'Only masked ink targets with three same-position alternatives are scored; negatives are matched on mean ink, not glyph identity.',
            'Shuffled donors may come from the same page. Held-out pages need not be held-out writers.',
            'No transcription or semantic correctness is measured.'],
        'models': {}}
    for mode in ev.MODES:
        model, teacher = ev.load_models(mode)
        report['models'][mode] = {}
        for name, data in cohorts.items():
            report['models'][mode][name] = evaluate(model, teacher, data, args.device, args.batch_size, args.seed)
            print(f'Finished {mode} {name}', flush=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
