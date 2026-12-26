"""Evaluate long-run JEPA and pixel checkpoints on the fixed scale panels."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import jepa_scale_eval as scale
from . import jepa_v3 as v3
from . import jepa_v3_eval as ev

CHECKPOINTS = Path('alignheb/.jepa/long')
PANEL_SEED = 731


def load_checkpoint(arm, seed, step, checkpoint_dir=None):
    path = Path(checkpoint_dir if checkpoint_dir is not None else CHECKPOINTS) / f'{arm}-{seed}-{step}.pt'
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = v3.build_model()
    model.load_state_dict(ck['model'])
    head = None
    if arm == 'pixel':
        head = nn.Linear(272, 784)
        head.load_state_dict(ck['head'])
    return model, head, {k: ck[k] for k in ('config', 'history', 'digest')}


def pixel_predict(model, head, images, masks, device, batch_size):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            x = torch.as_tensor(images[start:start + batch_size], device=device)
            h = torch.as_tensor(masks[start:start + batch_size], dtype=torch.long, device=device)
            outputs.append(torch.sigmoid(head(model.predict(x, h))).cpu().numpy().reshape(len(x), -1, 28, 28))
    return np.concatenate(outputs)


def crop_prediction(patch, pos):
    y0, y1, x0, x1 = ev.patch_bounds(pos)
    row, col = divmod(int(pos), v3.COLS)
    py, px = row * v3.PATCH - v3.PAD_Y, col * v3.PATCH - v3.PAD_X
    return patch[y0 - py:y1 - py, x0 - px:x1 - px]


def pixel_scores(data, predictions, seed):
    images, pages, masks, records, valid, choices, pixels, _ = data
    selected = [records[j] for j in valid]
    recon = ev.interpolate(images, masks, selected)
    units = pages[np.array([r[0] for r in selected], dtype=int)]
    scores = {k: [] for k in predictions}
    errors = {k: {'full': [], 'interior': []} for k in (*predictions, 'pixel_interpolation')}
    for k, (i, slot, pos, _) in enumerate(selected):
        patches = []
        for j in choices[k]:
            ci, _, cp, _ = records[j]
            y0, y1, x0, x1 = ev.patch_bounds(cp)
            patches.append(images[ci, 0, y0:y1, x0:x1])
        for name, arr in predictions.items():
            pred = crop_prediction(arr[i, slot], pos)
            scores[name].append([-float(np.mean((pred - p) ** 2)) for p in patches])
        for name, pred in [(name, crop_prediction(arr[i, slot], pos))
                           for name, arr in predictions.items()] + [('pixel_interpolation', recon[k])]:
            diff = (pred - patches[0]) ** 2
            errors[name]['full'].append(float(diff.mean()))
            interior = diff[4:-4, 4:-4]
            errors[name]['interior'].append(float(interior.mean()) if interior.size else float('nan'))
    scores = {name: ev.accuracy(np.asarray(s).reshape(-1, 4)) for name, s in scores.items()}
    scores.update(pixel_interpolation=pixels, chance=np.full(len(valid), .25))
    mse = {}
    for region in ('full', 'interior'):
        values = {name: np.asarray(regions[region]) for name, regions in errors.items()}
        mse[region] = {'scores': {name: ev.page_summary(v, units, seed) for name, v in values.items()},
                       'paired_model_minus': {name: ev.page_summary(values['model'] - v, units, seed)
                                              for name, v in values.items() if name != 'model'}}
    return scores, units, mse


def per_unit(scores, units):
    return {str(u): {name: float(np.mean(v[units == u])) for name, v in scores.items()}
            for u in np.unique(units)}


def evaluate_pixel(model, head, data, device, batch_size, seed, probe):
    images, pages, masks, records, valid, choices, pixels, shuffled = data
    full = ev.run_batches(model, 'encode', images, None, device, batch_size)
    predictions = {
        'model': pixel_predict(model, head, images, masks, device, batch_size),
        'shuffled_context': pixel_predict(model, head, images[shuffled], masks, device, batch_size),
        'blank_context': pixel_predict(model, head, np.zeros_like(images), masks, device, batch_size)}
    scores, units, mse = pixel_scores(data, predictions, seed)
    result = {'collapse': ev.collapse(full), 'local_content_probe': scale.probe_score(probe, full, images),
              'retrieval': {'n': len(valid), 'candidates': 4,
                            'scores': {k: ev.page_summary(v, units, seed) for k, v in scores.items()},
                            'paired_model_minus': {k: ev.page_summary(scores['model'] - v, units, seed)
                                                   for k, v in scores.items() if k != 'model'}},
              'missing_patch_mse': mse, 'per_unit_accuracy': per_unit(scores, units)}
    return result, (scores['model'], units)


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=('jepa', 'pixel'))
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--steps', nargs='+', type=int, default=[500, 5000, 10000, 15000, 25000])
    parser.add_argument('--device', default='mps')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--checkpoint-dir', default=str(CHECKPOINTS))
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or any(s < 1 for s in args.steps):
        parser.error('batch-size and steps must be positive')
    torch.set_num_threads(2)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=2)
    except ImportError:
        pass
    panels, train, synthetic_unit = scale.panel_data(320, PANEL_SEED)
    report = {'config': vars(args), 'cli': ['python', '-m', 'alignheb.jepa_long_eval'] +
              (list(argv) if argv is not None else sys.argv[1:]),
              'protocol': {'panels': 'scale.panel_data(320, 731), fixed across arms and checkpoints',
                           'units': {'later': 'page', 'other': 'page', 'synthetic': synthetic_unit},
                           'retrieval': 'v3 isolated same-position mean-ink matched four-way choices; JEPA cosine, pixel negative MSE on unpadded patch; ties split. Interpolation uses visible directional rays.',
                           'controls': 'Rotated donor windows use original query masks; blank context and chance included.',
                           'bootstrap': '1000 paired equal-page/writer bootstrap draws; step 500 uses identical targets.',
                           'mse': 'Valid retrieval targets, unpadded patch and its four-pixel-trimmed interior; lower is better.',
                           'probe': 'Scale full-view ridge=1 probe trained on real training ink patches; held-out pooled R².',
                           'limitations': 'Real writer identities unknown; shuffled windows may share pages or writers. Probe measures pixel information, not semantic recognition.'},
              'models': {}, 'comparisons': {}, 'random_probe': {}}
    output = Path(args.output or f'alignheb/jepa-long-eval-{args.arm}-{args.seed}.json')
    torch.manual_seed(PANEL_SEED)
    random_model = v3.build_model().eval().to(args.device)
    random_features = ev.run_batches(random_model, 'encode', train, None, args.device, args.batch_size)
    random_probe = scale.fit_probe(random_features, train)
    for name, data in panels.items():
        features = ev.run_batches(random_model, 'encode', data[0], None, args.device, args.batch_size)
        report['random_probe'][name] = scale.probe_score(random_probe, features, data[0])
    raw = {}
    for step in args.steps:
        model, head, metadata = load_checkpoint(args.arm, args.seed, step, args.checkpoint_dir)
        model.eval().to(args.device)
        if head is not None:
            head.eval().to(args.device)
        train_features = ev.run_batches(model, 'encode', train, None, args.device, args.batch_size)
        probe = scale.fit_probe(train_features, train)
        entry = {'checkpoint': metadata, 'panels': {}}
        report['models'][str(step)] = entry
        for name, data in panels.items():
            if head is None:
                result, individual = scale.evaluate(model, model, data, args.device, args.batch_size, PANEL_SEED, probe)
                if individual is not None:
                    values, units = individual
                    result['per_unit_accuracy'] = per_unit({'model': values}, units)
            else:
                result, individual = evaluate_pixel(model, head, data, args.device, args.batch_size, PANEL_SEED, probe)
            entry['panels'][name] = result
            if individual is not None:
                raw[(args.arm, args.seed, step, name)] = individual
            report['comparisons'] = scale.comparisons(raw, PANEL_SEED)
            write_report(output, report)
            print(f'Finished {args.arm}-{args.seed}-{step} {name}', flush=True)
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
