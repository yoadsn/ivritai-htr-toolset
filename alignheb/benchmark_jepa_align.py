"""Held-out Sinai and synthetic JEPA alignment benchmark (no training pages).

Run after checkpoints are available: python -m alignheb.benchmark_jepa_align
ORLI inference supplies both cutouts and the predicted soft-ink mask.
PAGE geometry is consulted only for scoring.
"""
import argparse
from collections import Counter, defaultdict
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import ImageOps

from alignheb import control, encoder, matching, sinai, stress, visual
from alignheb.jepa_v2_cache import split_page
from alignheb.preprocess import make_strip

OUTPUT = Path(__file__).with_name('jepa-alignment.json')
METHODS = ('paired_gap', 'jepa_gap', 'random_gap', 'rendered_width')


def held_pages(catalog):
    return [p for p in catalog if split_page(p) in ('later', 'other')]


def reference_edges(reference, intervals):
    _, bbox = visual._normalize(reference)
    right, width = bbox[2], bbox[2] - bbox[0]
    return [0.] + [min(1., max(0., (reference.width * ((intervals[i-1][1] + intervals[i][0]) / 2)
                                      - (reference.width - right)) / width))
                   for i in range(1, len(intervals))] + [1.]


def predict(images, widths, words, font_id, seed):
    # Identical input images, reference and word edges for all four methods.
    from alignheb import jepa_align
    reference, intervals = visual.render_reference(words, font_id)
    edges = reference_edges(reference, intervals)
    normalized = [visual._normalize(im)[0] for im in images]
    parts = [encoder.describe(im) for im in normalized]
    frames = np.concatenate(parts)
    seams = (np.cumsum([len(p) for p in parts])[:-1] / len(frames)).tolist()
    ref = encoder.describe(visual._normalize(reference)[0])
    # Compute descriptor MSE directly; descriptor_dtw would run unrelated DTW.
    n, m = len(frames), len(ref)
    length = max(n, m)
    a = frames[np.minimum((np.arange(length) * n / length).astype(int), n-1)]
    b = ref[np.minimum((np.arange(length) * m / length).astype(int), m-1)]
    cost = np.maximum(0, ((a*a).sum(1)[:, None] + (b*b).sum(1)[None, :] - 2*a@b.T) / a.shape[1])
    result = {'paired_gap': matching.align(cost, seams, edges)[0]}
    for name, is_random in (('jepa_gap', False), ('random_gap', True)):
        raw, cuts = jepa_align.solve(images, reference, edges, seed=seed, step=25000,
                                     device='cpu', random=is_random, stride=14, cap=False)
        result[name] = matching.align(visual.gap_cost(raw), cuts, edges)[0]
    advances, space = control.measure_reference(words, font_id)
    result['rendered_width'] = control.partition(widths, advances, space)
    return result


def score(predictions, truth, indices, origins=None):
    """Return scores and exact-span paired discordance on the same scored lines."""
    if origins is None:
        exact = {name: [p == t if t is not None else None for p, t in zip(spans, truth)]
                 for name, spans in predictions.items()}
        counts = {name: sinai.score_matched(spans, truth, indices) for name, spans in predictions.items()}
    else:
        surviving = [i for i in origins if i is not None]
        targets = [[i for i in surviving if a <= i < b] for a, b in truth]
        exact = {name: [[i for i in origins[a:b] if i is not None] == target
                        for (a, b), target in zip(spans, targets)]
                 for name, spans in predictions.items()}
        counts = {name: stress.score(spans, truth, origins) for name, spans in predictions.items()}
    for name, spans in predictions.items():
        counts[name]['empty_spans'] = sum(a == b for a, b in spans)
        counts[name]['scored_empty_spans'] = sum(a == b and t is not None for (a, b), t in zip(spans, truth))
    discordance = {}
    for name in ('jepa_gap', 'random_gap', 'rendered_width'):
        pairs = [(a, b) for a, b in zip(exact['paired_gap'], exact[name]) if a is not None and b is not None]
        discordance[name] = {'paired_only': sum(a and not b for a, b in pairs),
                             'other_only': sum(b and not a for a, b in pairs),
                             'both_exact': sum(a and b for a, b in pairs),
                             'neither_exact': sum(not a and not b for a, b in pairs)}
    return counts, discordance


def orli_inputs(sample):
    with sinai._ORLI_LOCK:
        lines, alpha = sinai._orli_cutouts(sample)
    source = 'ORLI inference; predicted ink alpha' if alpha is not None else 'ORLI inference; grayscale ink estimate'
    image = sinai._image(sample)
    strip = make_strip(image, lines, alpha)
    lookup = {line['line_id']: line for line in lines}
    images, widths, used = [], [], []
    for tile in strip['lines']:
        ink = sinai._ink_image(tile['ink'], alpha is not None)
        bbox = ImageOps.invert(ink).getbbox()
        if bbox:
            images.append(ink)
            widths.append(bbox[2] - bbox[0])
            used.append(lookup[tile['id']])
    if not images:
        raise ValueError(f'{sample}: no usable ORLI cutouts')
    return image, used, images, widths, source


def sinai_page(sample, seed, font):
    image, used, images, widths, source = orli_inputs(sample)
    page = sinai.read_page(sample)
    words, gt, omitted = sinai.transcript_for(page['lines'])
    predictions = predict(images, widths, words, font['id'], seed)
    # Do not compute or pass PAGE matches or geometry until all predictions exist.
    matches = sinai.match_cutouts(used, page['lines'], image.size)
    indices = [m['page_index'] if m else None for m in matches]
    truth = [gt[i] if i is not None else None for i in indices]
    counts, discordance = score(predictions, truth, indices)
    matched = [i for i in indices if i is not None]
    ordered = all(a < b for a, b in zip(matched, matched[1:]))
    return {'group': 'sinai', 'page': sample, 'split': split_page(sample), 'seed': seed,
            'reference_font': font['path'], 'ink_source': source, 'cutouts': len(used),
            'annotations': len(gt), 'matched_cutouts': len(matched),
            'unmatched_cutouts': len(used)-len(matched), 'missed_gt': len(gt)-len(set(matched)),
            'matched_iou': [m['iou'] for m in matches if m], 'iou_threshold': sinai.MATCH_IOU,
            'ordered_matches': ordered, 'clean_ordered_subset': ordered and len(matched) == len(used) == len(gt),
            'omitted_tokens': len(omitted), 'scoring_coverage': {'lines': len(matched), 'annotations': len(gt)},
            'counts': counts, 'discordance': discordance}


def synthetic_page(index, factor, mode, seed):
    held = encoder.split_fonts()[1]
    source, reference = held[index % len(held)], held[(index+1) % len(held)]
    page_seed = 42 + index * 1009
    rng = random.Random(page_seed)
    # visual._page samples random writers before overriding them with held fonts.
    # Preserve that RNG consumption so the historical synthetic pages match.
    rng.sample(control.eligible_fonts(), 2)
    words = [rng.choice(control.WORDS) for _ in range(rng.randint(45, 80))]
    page = control.synthesize(rng, source['id'], words, line_width_factor=factor, return_images=True)
    edit = stress.edit(words, page['gt_spans'], 'mixed', page_seed + 200000) if mode == 'mixed' else None
    transcript = edit['transcript'] if edit else words
    predictions = predict(page['images'], page['widths'], transcript, reference['id'], seed)
    counts, discordance = score(predictions, page['gt_spans'], list(range(len(page['gt_spans']))),
                                edit['origins'] if edit else None)
    return {'group': 'synthetic', 'page': index, 'seed': seed, 'length': 'short' if factor == 1 else 'long',
            'mode': mode, 'source_font': source['path'], 'reference_font': reference['path'],
            'cutouts': len(page['images']), 'counts': counts, 'discordance': discordance,
            'scoring_coverage': {'lines': len(page['gt_spans']), 'annotations': len(page['gt_spans'])}}


def run(seeds=(731, 1741, 2753), limit=None, output=OUTPUT, group='all'):
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    if group not in ('all', 'sinai', 'synthetic'):
        raise ValueError('invalid group')
    torch.set_num_threads(2)
    pages = held_pages(sinai.catalog())
    if limit is not None:
        pages = pages[:limit]
    held = encoder.split_fonts()[1]
    if len(held) < 20:
        raise ValueError('Need 20 held-out fonts')
    font = next((f for f in control.eligible_fonts() if f['id'] == '7'), None)
    if group != 'synthetic' and font is None:
        raise ValueError('Default Sinai reference font id 7 is unavailable')
    report = {'protocol': {'sinai_splits': ['later', 'other'], 'sinai_pages': pages,
                           'seeds': list(seeds), 'device': 'cpu', 'threads': 2, 'step': 25000,
                           'group': group, 'sinai_reference_font_id': '7',
                           'synthetic_pairs': 20, 'synthetic_page_seed': 42,
                           'synthetic_indices': {'long': [0, 19], 'short': [20, 39]},
                           'methods': list(METHODS), 'scoring': 'matched IoU >= 0.30; synthetic mixed uses surviving originals',
                           'clean_ordered_subset': 'all cutouts and GT matched, with strictly increasing PAGE order',
                           'geometry': 'ORLI geometry for cutouts; PAGE geometry only after prediction'}, 'pages': []}
    output = Path(output)
    def save(entry):
        report['pages'].append(entry)
        totals = defaultdict(lambda: defaultdict(Counter))
        for row in report['pages']:
            group = '/'.join(str(row.get(k, '')) for k in ('group', 'split', 'length', 'mode', 'seed'))
            for method, counts in row['counts'].items():
                totals[group][method].update(counts)
                if row.get('clean_ordered_subset'):
                    totals[f"sinai/clean_ordered/{row['seed']}"][method].update(counts)
        report['totals'] = totals
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_name(output.name + '.tmp')
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        tmp.replace(output)
        print(entry['group'], entry['page'], entry['seed'], flush=True)
    # Write an initial report too, so interrupted runs remain inspectable.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for seed in seeds:
        if group in ('all', 'sinai'):
            for sample in pages:
                save(sinai_page(sample, seed, font))
        if group in ('all', 'synthetic'):
            for factor in (2.5, 1.):
                for mode in ('clean', 'mixed'):
                    for index in range(20 if limit is None else min(20, limit)):
                        save(synthetic_page(index + (20 if factor == 1. else 0), factor, mode, seed))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[731, 1741, 2753])
    parser.add_argument('--limit', type=int, help='Limit Sinai pages and synthetic font pairs per condition')
    parser.add_argument('--group', choices=('all', 'sinai', 'synthetic'), default='all')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    run(args.seeds, args.limit, args.output, args.group)


if __name__ == '__main__':
    main()
