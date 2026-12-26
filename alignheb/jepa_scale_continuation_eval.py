"""Compare equal-step scale-jitter continuations on the historical JEPA panels.

Steps are updates since the 25k warm start, not total training updates.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from . import jepa_long_eval as long
from . import jepa_scale_eval as scale
from . import jepa_v3 as v3
from . import jepa_v3_eval as ev

PANEL_SEED = 731
BASELINE = Path('alignheb/.jepa/long/jepa-731-25000.pt')
CONTINUATIONS = Path('alignheb/.jepa/scale-continuation')


def checkpoint_path(arm, step):
    if arm == 'baseline' and step == 0:
        return BASELINE
    if arm not in ('control', 'jitter') or step < 1:
        raise ValueError('invalid arm or continuation step')
    return CONTINUATIONS / arm / f'jepa-10731-{step}.pt'


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = v3.build_model()
    model.load_state_dict(checkpoint['model'])
    metadata = {key: checkpoint[key] for key in ('config', 'history', 'digest')}
    metadata['path'] = str(path)
    return model, metadata


def paired_comparisons(raw, seed=PANEL_SEED):
    """Compare the same query scores, resampling held-out pages or writers."""
    result = {}
    for arm, step, cohort in raw:
        if arm != 'jitter' or ('control', step, cohort) not in raw:
            continue
        score, units = raw[(arm, step, cohort)]
        control, control_units = raw[('control', step, cohort)]
        if len(score) != len(control) or not np.array_equal(units, control_units):
            raise ValueError('incompatible paired panels')
        difference = score - control
        result.setdefault(str(step), {})[cohort] = {
            'jitter_minus_control': ev.page_summary(difference, units, seed),
            'per_unit_jitter_minus_control': {
                str(unit): float(np.mean(difference[units == unit]))
                for unit in np.unique(units)
            },
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--steps', nargs='+', type=int, default=[5000, 15000, 25000])
    parser.add_argument('--output', default='alignheb/jepa-scale-continuation-eval.json')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or any(step < 1 for step in args.steps):
        parser.error('batch-size and steps must be positive')
    if len(set(args.steps)) != len(args.steps):
        parser.error('steps must be unique')
    torch.set_num_threads(2)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=2)
    except ImportError:
        pass
    panels, train, synthetic_unit = scale.panel_data(320, PANEL_SEED)
    report = {
        'config': vars(args),
        'cli': ['python', '-m', 'alignheb.jepa_scale_continuation_eval'] +
               (list(argv) if argv is not None else sys.argv[1:]),
        'protocol': {
            'panels': 'scale.panel_data(320, 731), fixed across all checkpoints',
            'steps': 'Continuation updates after historical jepa-731-25000; baseline is step 0.',
            'units': {'later': 'page', 'other': 'page', 'synthetic': synthetic_unit},
            'retrieval': 'Historical scale.evaluate: isolated same-position mean-ink matched four-way choices, JEPA cosine, ties split, visible-ray pixel interpolation.',
            'controls': 'Rotated donor windows with original query masks, blank context, and chance.',
            'bootstrap': '1000 paired equal-page/writer bootstrap draws on identical queries.',
            'probe': 'Historical full-view ridge=1 probe trained on real training ink patches; held-out pooled R². Random encoder separately fitted.',
            'limitations': 'Real writer identities unknown; shuffled windows may share pages or writers. Retrieval can exploit candidate boundaries; probe measures pixel information, not semantic recognition.',
        },
        'models': {'baseline': {}, 'control': {}, 'jitter': {}},
        'comparisons': {},
        'random_probe': {},
    }
    long.write_report(args.output, report)
    torch.manual_seed(PANEL_SEED)
    random_model = v3.build_model().eval().to(args.device)
    random_features = ev.run_batches(random_model, 'encode', train, None, args.device, args.batch_size)
    random_probe = scale.fit_probe(random_features, train)
    for name, data in panels.items():
        features = ev.run_batches(random_model, 'encode', data[0], None, args.device, args.batch_size)
        report['random_probe'][name] = scale.probe_score(random_probe, features, data[0])
        long.write_report(args.output, report)
    raw = {}
    schedule = [('baseline', 0)] + [(arm, step) for step in args.steps
                                     for arm in ('control', 'jitter')]
    for arm, step in schedule:
        model, metadata = load_checkpoint(checkpoint_path(arm, step))
        model.eval().to(args.device)
        features = ev.run_batches(model, 'encode', train, None, args.device, args.batch_size)
        probe = scale.fit_probe(features, train)
        entry = {'checkpoint': metadata, 'panels': {}}
        report['models'][arm][str(step)] = entry
        long.write_report(args.output, report)
        for name, data in panels.items():
            result, individual = scale.evaluate(model, model, data, args.device,
                                                args.batch_size, PANEL_SEED, probe)
            if individual is not None:
                values, units = individual
                result['per_unit_accuracy'] = long.per_unit({'model': values}, units)
                raw[(arm, step, name)] = individual
            entry['panels'][name] = result
            report['comparisons'] = paired_comparisons(raw)
            long.write_report(args.output, report)
            print(f'Finished {arm} {step} {name}', flush=True)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
