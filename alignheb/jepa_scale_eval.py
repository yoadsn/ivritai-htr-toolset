"""Evaluate scale checkpoints on fixed v3 and synthetic held-out panels.

Example: python -m alignheb.jepa_scale_eval --arms real mixed synthetic
    --seeds 731 --steps 500 1000 2000 3500 5000 --device mps
"""
import argparse
import copy
import fcntl
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import jepa_v3 as v3
from . import jepa_v3_eval as ev

CHECKPOINTS = Path('alignheb/.jepa/scale')


def load_models(arm, seed, step):
    path = CHECKPOINTS / f'{arm}-{seed}-{step}.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model, teacher = v3.build_model(), v3.build_model()
    model.load_state_dict(checkpoint['model'])
    teacher.load_state_dict(checkpoint['teacher'])
    return model, teacher


def panel_data(count, seed):
    from .jepa_v3_train import Windows
    from .jepa_scale_data import Synthetic
    rng = np.random.default_rng(seed)
    panels = {}
    for n, split in enumerate(('later', 'other')):
        images, pages = ev.sample_windows(Windows(split), count, rng)
        panels[split] = ev.make_data(images, pages, seed + n + 1)
    synth = Synthetic('heldout')
    # Use a different image RNG stream from synthetic training (seed + 3).
    images = np.asarray(synth.batch(count, np.random.default_rng(seed + 10003)), dtype=np.float32)
    if images.shape != (count, 1, v3.HEIGHT, v3.WIDTH) or not np.isfinite(images).all():
        raise ValueError('invalid synthetic heldout batch')
    writers = getattr(synth, 'last_writers', None)
    if writers is not None and len(writers) == count and all(x is not None for x in writers):
        pages = np.asarray([str(x) for x in writers])
        unit = 'writer'
    else:
        pages = np.asarray([f'window-{i}' for i in range(count)])
        unit = 'window (writer identity unavailable)'
    panels['synthetic'] = ev.make_data(images, pages, seed + 3)
    train, _ = ev.sample_windows(Windows('train'), count, np.random.default_rng(seed + 4))
    return panels, train, unit


def local_targets(images):
    """Padded 28px patches reduced to 7x7 block-average ink densities."""
    x = np.pad(images[:, 0], ((0, 0), (v3.PAD_Y, v3.PAD_Y), (v3.PAD_X, v3.PAD_X)))
    x = x.reshape(-1, v3.ROWS, 28, v3.COLS, 28).transpose(0, 1, 3, 2, 4)
    ink = x.max(axis=(-1, -2)) > .2
    target = x.reshape(-1, v3.TOKENS, 7, 4, 7, 4).mean(axis=(3, 5)).reshape(-1, v3.TOKENS, 49)
    return target, ink.reshape(-1, v3.TOKENS)


def fit_probe(features, images, ridge=1.):
    target, ink = local_targets(images)
    x, y = features[ink].astype(np.float64), target[ink].astype(np.float64)
    if len(x) < 2:
        raise ValueError('probe training needs at least two ink patches')
    xm, ym = x.mean(0), y.mean(0)
    x, y = x - xm, y - ym
    weights = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
    return xm, ym, weights


def probe_score(probe, features, images):
    target, ink = local_targets(images)
    x, y = features[ink].astype(np.float64), target[ink].astype(np.float64)
    if len(y) < 2:
        return {'r2': None, 'ink_patches': len(y)}
    xm, ym, weights = probe
    pred = (x - xm) @ weights + ym
    # Held-out variance about the held-out per-pixel mean; negative R² is possible.
    denom = ((y - y.mean(axis=0)) ** 2).sum()
    r2 = 1 - ((y - pred) ** 2).sum() / denom if denom > 1e-20 else None
    return {'r2': float(r2) if r2 is not None else None, 'ink_patches': len(y)}


def evaluate(model, teacher, data, device, batch_size, seed, probe):
    images, pages, masks, records, valid, choices, pixels, shuffled = data
    model.eval().to(device)
    teacher.eval().to(device)
    full = ev.run_batches(teacher, 'encode', images, None, device, batch_size)
    pred = ev.run_batches(model, 'predict', images, masks, device, batch_size)
    shuffled_pred = ev.run_batches(model, 'predict', images[shuffled], masks, device, batch_size)
    blank = ev.run_batches(model, 'predict', np.zeros_like(images), masks, device, batch_size)
    # Avoid materializing all isolated full-size strips at once.
    target = []
    for start in range(0, len(records), batch_size):
        subset = records[start:start + batch_size]
        enc = ev.run_batches(teacher, 'encode', ev.isolated(images, subset), None, device, batch_size)
        target.extend(enc[j, record[2]] for j, record in enumerate(subset))
    result = {'collapse': ev.collapse(full), 'local_content_probe': probe_score(probe, full, images)}
    if not len(valid):
        result['retrieval'] = {'n': 0, 'reason': 'fewer than four ink targets at every masked position'}
        return result, None
    ii = np.array([records[j][0] for j in valid])
    slots = np.array([records[j][1] for j in valid])
    positions = np.array([records[j][2] for j in valid])
    candidates = ev.unit(np.asarray(target)[choices])
    def score(q):
        return ev.accuracy((ev.unit(q)[:, None, :] * candidates).sum(-1))
    scores = {'model': score(pred[ii, slots]), 'shuffled_context': score(shuffled_pred[ii, slots]),
              'blank_context': score(blank[ii, slots]), 'pixel_interpolation': pixels,
              'chance': np.full(len(ii), .25)}
    units = pages[ii]
    result['retrieval'] = {'n': len(ii), 'candidates': 4,
        'scores': {k: ev.page_summary(v, units, seed) for k, v in scores.items()},
        'paired_model_minus': {k: ev.page_summary(scores['model'] - v, units, seed)
                               for k, v in scores.items() if k != 'model'}}
    cosine = (ev.unit(pred[ii, slots]) * ev.unit(full[ii, positions])).sum(-1)
    shuffled_cos = (ev.unit(shuffled_pred[ii, slots]) * ev.unit(full[ii, positions])).sum(-1)
    result['contextual_teacher_cosine'] = {
        'model': ev.page_summary(cosine, units, seed),
        'shuffled_context': ev.page_summary(shuffled_cos, units, seed),
        'paired_difference': ev.page_summary(cosine - shuffled_cos, units, seed)}
    return result, (scores['model'], units)


def comparisons(raw, seed):
    result = {}
    for (arm, model_seed, step, cohort), (score, units) in raw.items():
        key = f'{arm}-{model_seed}-{step}'
        comparisons_for_cohort = {}
        for label, other in (('step_500', (arm, model_seed, 500, cohort)),
                             ('real_matched_step', ('real', model_seed, step, cohort))):
            if other in raw and other != (arm, model_seed, step, cohort):
                baseline, base_units = raw[other]
                if len(score) != len(baseline) or not np.array_equal(units, base_units):
                    raise ValueError('incompatible paired panels')
                comparisons_for_cohort[label] = ev.page_summary(score - baseline, units, seed)
        result.setdefault(key, {})[cohort] = comparisons_for_cohort
    return result


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The default lock lives in the ignored cache; custom outputs retain a
    # stable sibling lock. Never lock the JSON inode replaced on every write.
    lock_path = (path.parent / '.jepa' / (path.name + '.lock')
                 if path.resolve() == Path('alignheb/jepa-scale-eval.json').resolve()
                 else path.with_name(path.name + '.lock'))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(path.read_text()) if path.exists() else {'runs': {}}
        if not isinstance(previous.get('runs'), dict):
            raise ValueError('output has incompatible format; choose another --output')
        previous['runs'][report['run_id']] = report
        tmp = path.with_name(path.name + '.' + report['run_id'] + '.tmp')
        tmp.write_text(json.dumps(previous, indent=2, allow_nan=False) + '\n')
        os.replace(tmp, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=('real', 'mixed', 'synthetic'), default=['real', 'mixed', 'synthetic'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[731])
    parser.add_argument('--steps', nargs='+', type=int, default=[500, 1000, 2000, 3500, 5000])
    parser.add_argument('--device', default='mps')
    parser.add_argument('--count', type=int, default=320)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--panel-seed', type=int, default=731)
    parser.add_argument('--output', default='alignheb/jepa-scale-eval.json')
    args = parser.parse_args(argv)
    if args.count < 2 or args.batch_size < 1 or any(x < 1 for x in args.steps):
        parser.error('count >= 2, batch-size >= 1 and positive steps required')
    # Also bounds CPU SVD/linear algebra, including when inference uses MPS.
    torch.set_num_threads(2)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=2)
    except ImportError:
        pass
    panels, train, synthetic_unit = panel_data(args.count, args.panel_seed)
    report = {'run_id': uuid.uuid4().hex, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'cli': ['python', '-m', 'alignheb.jepa_scale_eval'] + (list(argv) if argv is not None else sys.argv[1:]),
              'config': vars(args), 'protocol': {
                  'panels': 'v3_eval sampling and make_data unchanged for later/other; synthetic heldout image RNG uses panel seed + 10003 (separate from training seed + 3), masks use panel seed + 3; fixed across checkpoints',
                  'retrieval': 'v3 four-way same-position mean-ink matched isolated targets, same query masks with rotated shuffled donors, pixel interpolation; equal-unit 1000-draw paired bootstrap',
                  'units': {'later': 'page', 'other': 'page', 'synthetic': synthetic_unit},
                  'probe': 'Frozen full-context teacher vectors; ridge=1 with unpenalized intercept fitted on real train ink patches only, predicting 7x7 padded patch block means. Held-out pooled R² relative to held-out per-pixel mean; random encoder separately fitted.',
                  'limitations': 'Writer identities on real pages are unknown; shuffled windows may share writers/pages. Probe measures pixel information, not semantic recognition. R² can be negative.'},
              'synthetic_writer_ids_by_window': (panels['synthetic'][1].tolist()
                                                 if synthetic_unit == 'writer' else None),
              'models': {}, 'comparisons': {}, 'random_probe': {}}
    torch.manual_seed(args.panel_seed)
    random_teacher = copy.deepcopy(v3.build_model()).eval().to(args.device)
    random_train = ev.run_batches(random_teacher, 'encode', train, None, args.device, args.batch_size)
    random_probe = fit_probe(random_train, train)
    for name, data in panels.items():
        features = ev.run_batches(random_teacher, 'encode', data[0], None, args.device, args.batch_size)
        report['random_probe'][name] = probe_score(random_probe, features, data[0])
    write_report(args.output, report)
    raw = {}
    for arm in args.arms:
        for seed in args.seeds:
            for step in args.steps:
                model, teacher = load_models(arm, seed, step)
                teacher.eval().to(args.device)
                train_features = ev.run_batches(teacher, 'encode', train, None, args.device, args.batch_size)
                probe = fit_probe(train_features, train)
                key = f'{arm}-{seed}-{step}'
                report['models'][key] = {}
                for name, data in panels.items():
                    result, individual = evaluate(model, teacher, data, args.device, args.batch_size, args.panel_seed, probe)
                    report['models'][key][name] = result
                    if individual is not None:
                        raw[(arm, seed, step, name)] = individual
                    report['comparisons'] = comparisons(raw, args.panel_seed)
                    write_report(args.output, report)
                    print(f'Finished {key} {name}', flush=True)
    print(f'Wrote {args.output} run {report["run_id"]}')


if __name__ == '__main__':
    main()
