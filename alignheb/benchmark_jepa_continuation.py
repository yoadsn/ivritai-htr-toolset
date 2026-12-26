"""Compare the warm JEPA checkpoint with equal-step continuations.

Run separately with --group sinai or --group synthetic. Prior pooling and
alignment reports are required; PAGE geometry is used for scoring only.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from alignheb import benchmark_jepa_align as baseline
from alignheb import benchmark_jepa_pool as pool
from alignheb import control, encoder, jepa_align, matching, sinai, stress, visual
from alignheb import jepa_scale_continuation_eval as continuation

HERE = Path(__file__).parent
POOL_REPORTS = {group: HERE / f'jepa-pool-{group}.json' for group in ('sinai', 'synthetic')}
DEFAULT_STEPS = (25000,)
CLEAN_STEPS = (25000, 30000, 40000, 50000)


def model_name(arm, step):
    return arm if arm == 'baseline' or step == 25000 else f'{arm}_{step}'


def load_models(device, steps=DEFAULT_STEPS, clean_checkpoints=None):
    models, metadata = {}, {}
    schedule = [('baseline', continuation.checkpoint_path('baseline', 0))]
    if clean_checkpoints is None:
        schedule += [(model_name(arm, step), continuation.checkpoint_path(arm, step))
                     for step in steps for arm in ('control', 'jitter')]
    else:
        schedule += [(f'clean_{step}', Path(clean_checkpoints) / f'jepa-731-{step}.pt')
                     for step in steps]
    for name, path in schedule:
        model, info = continuation.load_checkpoint(path)
        models[name] = model.eval().to(device).requires_grad_(False)
        metadata[name] = info
    return models, metadata


def predict(images, words, font_id, models):
    reference, intervals = visual.render_reference(words, font_id)
    edges = baseline.reference_edges(reference, intervals)
    predictions = {}
    for name, model in models.items():
        parts = [jepa_align.describe(im, model, height=96, pooling='mean', stride=14, cap=False)
                 for im in images]
        source = np.concatenate(parts)
        target = jepa_align.describe(reference, model, height=96, pooling='mean', stride=14, cap=False)
        cuts = (np.cumsum([len(part) for part in parts])[:-1] / len(source)).tolist()
        predictions[name] = matching.align(visual.gap_cost(np.clip(1. - source @ target.T, 0., 2.)),
                                           cuts, edges)[0]
    return predictions


def ink_extent(image):
    """Vertical 10–90% ink-mass extent after the matcher's 96px normalization."""
    ink = jepa_align.normalize96(image)
    mass = ink.sum(axis=1, dtype=np.float64)
    cumulative = np.cumsum(mass)
    if cumulative[-1] <= 0:
        raise ValueError('Empty normalized ink image')
    low, high = np.searchsorted(cumulative, cumulative[-1] * np.array([.1, .9]))
    return int(high - low + 1)


def exact_flags(predictions, truth, origins=None):
    if origins is None:
        return {name: [list(p) == list(t) if t is not None else None
                       for p, t in zip(spans, truth)] for name, spans in predictions.items()}
    surviving = [i for i in origins if i is not None]
    targets = [[i for i in surviving if a <= i < b] for a, b in truth]
    return {name: [[i for i in origins[a:b] if i is not None] == target
                   for (a, b), target in zip(spans, targets)]
            for name, spans in predictions.items()}


def scored(predictions, truth, indices, origins=None):
    # pool.score's baseline is an arbitrary named prediction; it uses the
    # historical scoring functions for both clean and edited transcripts.
    adapted = dict(predictions, **{pool.BASE: predictions['baseline']})
    counts, _ = pool.score(adapted, truth, indices, origins)
    del counts[pool.BASE]
    return counts, exact_flags(predictions, truth, origins)


def sinai_row(sample, font, models):
    image, used, images, _, source = baseline.orli_inputs(sample)
    extents = [ink_extent(im) for im in images]
    page = sinai.read_page(sample)
    words, gt, omitted = sinai.transcript_for(page['lines'])
    predictions = predict(images, words, font['id'], models)
    matches = sinai.match_cutouts(used, page['lines'], image.size)
    indices = [m['page_index'] if m else None for m in matches]
    truth = [gt[i] if i is not None else None for i in indices]
    counts, exact = scored(predictions, truth, indices)
    matched = [i for i in indices if i is not None]
    ordered = all(a < b for a, b in zip(matched, matched[1:]))
    return {'group': 'sinai', 'page': sample, 'split': baseline.split_page(sample), 'seed': 731,
            'reference_font': font['path'], 'ink_source': source, 'cutouts': len(images),
            'annotations': len(gt), 'matched_cutouts': len(matched),
            'unmatched_cutouts': len(images) - len(matched), 'missed_gt': len(gt) - len(set(matched)),
            'matched_iou': [m['iou'] for m in matches if m], 'iou_threshold': sinai.MATCH_IOU,
            'ordered_matches': ordered, 'clean_ordered_subset': ordered and len(matched) == len(images) == len(gt),
            'omitted_tokens': len(omitted), 'scoring_coverage': {'lines': len(matched), 'annotations': len(gt)},
            'counts': counts, 'exact': exact, 'vertical_extent_10_90': extents, 'matched_page_indices': indices}


def synthetic_row(index, factor, mode, models):
    held = encoder.split_fonts()[1]
    source, reference = held[index % len(held)], held[(index + 1) % len(held)]
    page_seed = 42 + index * 1009
    rng = random.Random(page_seed)
    rng.sample(control.eligible_fonts(), 2)
    words = [rng.choice(control.WORDS) for _ in range(rng.randint(45, 80))]
    page = control.synthesize(rng, source['id'], words, line_width_factor=factor, return_images=True)
    edit = stress.edit(words, page['gt_spans'], 'mixed', page_seed + 200000) if mode == 'mixed' else None
    predictions = predict(page['images'], edit['transcript'] if edit else words, reference['id'], models)
    counts, exact = scored(predictions, page['gt_spans'], list(range(len(page['gt_spans']))),
                           edit['origins'] if edit else None)
    return {'group': 'synthetic', 'page': index, 'seed': 731,
            'length': 'short' if factor == 1 else 'long', 'mode': mode,
            'source_font': source['path'], 'reference_font': reference['path'],
            'cutouts': len(page['images']), 'counts': counts, 'exact': exact,
            'scoring_coverage': {'lines': len(page['gt_spans']), 'annotations': len(page['gt_spans'])}}


def read_prior(path):
    rows = {}
    for row in json.loads(path.read_text(encoding='utf-8'))['pages']:
        key = pool.key(row)
        if key in rows:
            raise ValueError(f'duplicate prior benchmark entry: {key}')
        rows[key] = row
    return rows


def guard_and_compare(row, prior_pool, prior_cnn):
    key = pool.key(row)
    old, cnn = prior_pool.get(key), prior_cnn.get(key)
    if old is None or cnn is None:
        raise ValueError(f'missing prior benchmark entry: {key}')
    for prior in (old, cnn):
        for field in ('cutouts', 'scoring_coverage', 'reference_font'):
            if row[field] != prior[field]:
                raise ValueError(f'{field} differs from prior benchmark for {key}')
        if row['group'] == 'sinai':
            for field in ('matched_cutouts', 'missed_gt', 'ordered_matches'):
                if row[field] != prior[field]:
                    raise ValueError(f'{field} differs from prior benchmark for {key}')
        elif row['source_font'] != prior['source_font']:
            raise ValueError(f'source_font differs from prior benchmark for {key}')
    if row['counts']['baseline'] != old['counts']['96_mean']:
        raise ValueError(f'96_mean differs from prior benchmark for {key}')
    row['counts']['cnn'] = cnn['counts']['paired_gap']
    row['warm_guard_passed'] = True
    row['paired_differences'] = {}
    comparisons = [(name, 'baseline') for name in row['exact'] if name != 'baseline']
    comparisons += [(name, 'cnn') for name in row['exact']]
    for name in row['exact']:
        if name.startswith('jitter'):
            control_name = name.replace('jitter', 'control', 1)
            if control_name in row['exact']:
                comparisons.append((name, control_name))
    for a, b in comparisons:
        row['paired_differences'][f'{a}_minus_{b}'] = {
            metric: row['counts'][a][metric] - value
            for metric, value in row['counts'][b].items() if metric in row['counts'][a]}


def summarize(report):
    totals = defaultdict(lambda: defaultdict(Counter))
    for row in report['pages']:
        cohort = '/'.join(str(row.get(k, '')) for k in ('group', 'split', 'length', 'mode'))
        for method, counts in row['counts'].items():
            totals[cohort][method].update(counts)
    report['totals'] = totals
    if report['protocol']['group'] != 'sinai':
        return
    # Rank all cutouts before using match/exact flags, including unmatched ones.
    cutouts = [(extent, str(row['page']), i, row)
               for row in report['pages']
               for i, extent in enumerate(row['vertical_extent_10_90'])]
    cutouts.sort(key=lambda x: (x[0], x[1], x[2]))
    n = len(cutouts) // 4
    selected = cutouts[:n]
    counts = {name: {'matched': sum(row['exact'][name][i] is not None for _, _, i, row in selected),
                     'exact': sum(row['exact'][name][i] is True for _, _, i, row in selected)}
              for name in report['protocol']['checkpoints']}
    report['bottom_quartile'] = {'population_cutouts': len(cutouts), 'selected_cutouts': n,
                                 'maximum_extent': selected[-1][0] if selected else None,
                                 'selection': 'lowest floor(N/4) extents; ties by page ID then cutout index; includes unmatched',
                                 'counts': counts}


def run(group, device='cpu', limit=None, output=None, steps=None, clean_checkpoints=None):
    steps = tuple(steps if steps is not None else
                  (CLEAN_STEPS if clean_checkpoints is not None else DEFAULT_STEPS))
    if (group not in POOL_REPORTS or (limit is not None and limit < 1) or
            not steps or any(step < 1 for step in steps) or len(set(steps)) != len(steps)):
        raise ValueError('invalid group, limit or steps')
    output = Path(output) if output else HERE / (
        f'jepa-clean-50k-{group}.json' if clean_checkpoints is not None else f'jepa-continuation-{group}.json')
    torch.set_num_threads(2)
    prior_pool, prior_cnn = read_prior(POOL_REPORTS[group]), read_prior(pool.PREVIOUS[group])
    models, metadata = load_models(device, steps, clean_checkpoints)
    pages = baseline.held_pages(sinai.catalog()) if group == 'sinai' else []
    if limit is not None:
        pages = pages[:limit]
    report = {'protocol': {'group': group, 'device': device, 'seed': 731, 'limit': limit, 'steps': steps,
                           'sinai_pages': pages, 'checkpoints': metadata,
                           'matcher': '96px, mean row pooling, cosine, weighted gap; stride 14; no cap',
                           'geometry': 'PAGE matches only after prediction; ORLI cutouts and ink for input',
                           'extent': '96px normalized ORLI ink: inclusive vertical 10–90% ink-mass rows',
                           'prior_pool': str(POOL_REPORTS[group]), 'prior_cnn': str(pool.PREVIOUS[group]),
                           'cnn_note': 'CNN counts are from prior reports; per-cutout CNN flags unavailable'},
               'pages': [], 'totals': {}}
    if clean_checkpoints is not None:
        report['protocol']['steps_note'] = 'Total updates in the fresh clean run; baseline is the historical 25k checkpoint.'
        report['protocol']['clean_checkpoints'] = str(clean_checkpoints)
    pool.write_report(output, report)
    if group == 'sinai':
        font = next((f for f in control.eligible_fonts() if f['id'] == '7'), None)
        if font is None:
            raise ValueError('Default Sinai reference font id 7 is unavailable')
        rows = (sinai_row(page, font, models) for page in pages)
    else:
        if len(encoder.split_fonts()[1]) < 20:
            raise ValueError('Need 20 held-out fonts')
        rows = (synthetic_row(i + (20 if factor == 1 else 0), factor, mode, models)
                for factor in (2.5, 1.) for mode in ('clean', 'mixed')
                for i in range(20 if limit is None else min(limit, 20)))
    for row in rows:
        guard_and_compare(row, prior_pool, prior_cnn)
        report['pages'].append(row)
        summarize(report)
        pool.write_report(output, report)
        print(group, row['page'], row.get('mode', ''), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('sinai', 'synthetic'), required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--steps', type=int, nargs='+',
                        help='Update milestones (default: 25000; clean mode: 25000 30000 40000 50000)')
    parser.add_argument('--clean-checkpoints', type=Path,
                        help='Fresh seed-731 checkpoint directory; steps are total updates')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    run(args.group, args.device, args.limit, args.output, args.steps, args.clean_checkpoints)


if __name__ == '__main__':
    main()
