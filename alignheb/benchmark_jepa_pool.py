"""Compare JEPA height and row pooling on the existing alignment benchmark.

Run with ``python -m alignheb.benchmark_jepa_pool --group sinai`` or
``--group synthetic``. Previous benchmark JSON files are required as guards.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from alignheb import benchmark_jepa_align as baseline
from alignheb import control, encoder, jepa_align, matching, sinai, stress, visual

OUTPUT = Path(__file__).with_name('jepa-pooling.json')
PREVIOUS = {
    'sinai': Path(__file__).with_name('jepa-alignment.json'),
    'synthetic': Path(__file__).with_name('jepa-alignment-held.json'),
}
BASE = '84_concat'


def predict(images, words, font_id, seed):
    """Encode each height once per image, then reuse rows for both pools."""
    reference, intervals = visual.render_reference(words, font_id)
    edges = baseline.reference_edges(reference, intervals)
    results = {}
    for height in (84, 96):
        models = [('trained', jepa_align._model(seed, 25000, 'cpu', False))]
        if height == 96 and seed == 731:
            models.append(('random', jepa_align._model(seed, 25000, 'cpu', True)))
        for kind, model in models:
            rows = [jepa_align.describe_rows(im, model, height=height, stride=14, cap=False)
                    for im in images]
            target_rows = jepa_align.describe_rows(reference, model, height=height, stride=14, cap=False)
            cuts = (np.cumsum([len(part) for part in rows])[:-1] / sum(map(len, rows))).tolist()
            for pooling in (('concat', 'mean') if kind == 'trained' else ('mean',)):
                source = np.concatenate([jepa_align.pool_rows(part, pooling) for part in rows])
                target = jepa_align.pool_rows(target_rows, pooling)
                cost = np.clip(1. - source @ target.T, 0., 2.)
                key = f'{height}_{pooling}' if kind == 'trained' else '96_mean_random'
                results[key] = matching.align(visual.gap_cost(cost), cuts, edges)[0]
    return results


def score(predictions, truth, indices, origins=None):
    # Reuse the prior benchmark scoring verbatim; its discordance assumes
    # four named methods, so compute our own paired comparisons below.
    counts, _ = baseline.score({'paired_gap': predictions[BASE],
                                'jepa_gap': predictions[BASE],
                                'random_gap': predictions[BASE],
                                'rendered_width': predictions[BASE]}, truth, indices, origins)
    result = {}
    exact = {}
    for name, spans in predictions.items():
        if origins is None:
            result[name] = sinai.score_matched(spans, truth, indices)
            exact[name] = [p == t if t is not None else None for p, t in zip(spans, truth)]
        else:
            result[name] = stress.score(spans, truth, origins)
            surviving = [i for i in origins if i is not None]
            targets = [[i for i in surviving if a <= i < b] for a, b in truth]
            exact[name] = [[i for i in origins[a:b] if i is not None] == target
                           for (a, b), target in zip(spans, targets)]
        result[name]['empty_spans'] = sum(a == b for a, b in spans)
        result[name]['scored_empty_spans'] = sum(a == b and t is not None
                                                 for (a, b), t in zip(spans, truth))
    assert result[BASE] == counts['paired_gap']
    discordance = {}
    for name in predictions:
        if name == BASE:
            continue
        pairs = [(a, b) for a, b in zip(exact[BASE], exact[name]) if a is not None and b is not None]
        discordance[name] = {'baseline_only': sum(a and not b for a, b in pairs),
                             'other_only': sum(b and not a for a, b in pairs),
                             'both_exact': sum(a and b for a, b in pairs),
                             'neither_exact': sum(not a and not b for a, b in pairs)}
    return result, discordance


def key(row):
    return tuple(row.get(k) for k in ('group', 'page', 'seed', 'length', 'mode'))


def previous_rows(group):
    path = PREVIOUS[group]
    data = json.loads(path.read_text(encoding='utf-8'))
    rows = {}
    for row in data['pages']:
        k = key(row)
        if k in rows:
            raise ValueError(f'duplicate prior benchmark entry: {k}')
        rows[k] = row
    return rows


def guard(row, previous):
    old = previous.get(key(row))
    if old is None:
        raise ValueError(f'no prior benchmark entry for {key(row)}')
    expected = old['counts']['jepa_gap']
    if row['counts'][BASE] != expected:
        raise ValueError(f"84/concat differs from prior benchmark for {key(row)}: "
                         f"{row['counts'][BASE]} != {expected}")
    row['reproducible_84_concat'] = True


def sinai_rows(sample, seeds, font):
    # ORLI is invoked once per page, not once per seed.
    image, used, images, widths, source = baseline.orli_inputs(sample)
    page = sinai.read_page(sample)
    words, gt, omitted = sinai.transcript_for(page['lines'])
    for seed in seeds:
        predictions = predict(images, words, font['id'], seed)
        # PAGE geometry is used only after predictions.
        matches = sinai.match_cutouts(used, page['lines'], image.size)
        indices = [m['page_index'] if m else None for m in matches]
        truth = [gt[i] if i is not None else None for i in indices]
        counts, discordance = score(predictions, truth, indices)
        matched = [i for i in indices if i is not None]
        ordered = all(a < b for a, b in zip(matched, matched[1:]))
        yield {'group': 'sinai', 'page': sample, 'split': baseline.split_page(sample), 'seed': seed,
               'reference_font': font['path'], 'ink_source': source, 'cutouts': len(used),
               'annotations': len(gt), 'matched_cutouts': len(matched),
               'unmatched_cutouts': len(used)-len(matched), 'missed_gt': len(gt)-len(set(matched)),
               'matched_iou': [m['iou'] for m in matches if m], 'iou_threshold': sinai.MATCH_IOU,
               'ordered_matches': ordered, 'clean_ordered_subset': ordered and len(matched) == len(used) == len(gt),
               'omitted_tokens': len(omitted), 'scoring_coverage': {'lines': len(matched), 'annotations': len(gt)},
               'counts': counts, 'discordance': discordance}


def synthetic_rows(index, factor, mode, seeds):
    held = encoder.split_fonts()[1]
    source, reference = held[index % len(held)], held[(index + 1) % len(held)]
    page_seed = 42 + index * 1009
    rng = random.Random(page_seed)
    rng.sample(control.eligible_fonts(), 2)
    words = [rng.choice(control.WORDS) for _ in range(rng.randint(45, 80))]
    page = control.synthesize(rng, source['id'], words, line_width_factor=factor, return_images=True)
    edit = stress.edit(words, page['gt_spans'], 'mixed', page_seed + 200000) if mode == 'mixed' else None
    transcript = edit['transcript'] if edit else words
    for seed in seeds:
        predictions = predict(page['images'], transcript, reference['id'], seed)
        counts, discordance = score(predictions, page['gt_spans'], list(range(len(page['gt_spans']))),
                                    edit['origins'] if edit else None)
        yield {'group': 'synthetic', 'page': index, 'seed': seed,
               'length': 'short' if factor == 1 else 'long', 'mode': mode,
               'source_font': source['path'], 'reference_font': reference['path'],
               'cutouts': len(page['images']), 'counts': counts, 'discordance': discordance,
               'scoring_coverage': {'lines': len(page['gt_spans']), 'annotations': len(page['gt_spans'])}}


def write_report(output, report):
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + '.tmp')
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(output)


def run(group, seeds=None, output=OUTPUT, limit=None):
    if group not in PREVIOUS or (limit is not None and limit < 1):
        raise ValueError('invalid group or limit')
    seeds = list(seeds if seeds is not None else ([731, 1741, 2753] if group == 'sinai' else [731]))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('seeds must be nonempty and unique')
    torch.set_num_threads(2)
    previous = previous_rows(group)
    pages = baseline.held_pages(sinai.catalog()) if group == 'sinai' else []
    if limit is not None:
        pages = pages[:limit]
    if group == 'sinai':
        font = next((f for f in control.eligible_fonts() if f['id'] == '7'), None)
        if font is None:
            raise ValueError('Default Sinai reference font id 7 is unavailable')
        batches = (sinai_rows(page, seeds, font) for page in pages)
    else:
        if len(encoder.split_fonts()[1]) < 20:
            raise ValueError('Need 20 held-out fonts')
        batches = (synthetic_rows(i + (20 if factor == 1. else 0), factor, mode, seeds)
                   for factor in (2.5, 1.) for mode in ('clean', 'mixed')
                   for i in range(20 if limit is None else min(20, limit)))
    report = {'protocol': {'group': group, 'seeds': seeds, 'sinai_pages': pages,
                           'synthetic_indices': {'long': [0, 19], 'short': [20, 39]},
                           'step': 25000, 'device': 'cpu', 'threads': 2,
                           'prior_report': str(PREVIOUS[group]),
                           'baseline': BASE, 'random_control': '96_mean seed 731 only',
                           'scoring': 'benchmark_jepa_align.score; matched IoU >= 0.30; mixed uses surviving originals'},
              'pages': [], 'totals': {}, 'discordance_totals': {}}
    output = Path(output)
    write_report(output, report)
    totals = defaultdict(lambda: defaultdict(Counter))
    discordance_totals = defaultdict(lambda: defaultdict(Counter))
    for batch in batches:
        for row in batch:
            guard(row, previous)
            report['pages'].append(row)
            groups = ['/'.join(str(row.get(k, '')) for k in ('group', 'split', 'length', 'mode', 'seed'))]
            if row.get('clean_ordered_subset'):
                groups.append(f"sinai/clean_ordered/{row['seed']}")
            for group_key in groups:
                for method, counts in row['counts'].items():
                    totals[group_key][method].update(counts)
                for method, counts in row['discordance'].items():
                    discordance_totals[group_key][method].update(counts)
            report['totals'], report['discordance_totals'] = totals, discordance_totals
            write_report(output, report)
            print(row['group'], row['page'], row['seed'], flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=('sinai', 'synthetic'))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--limit', type=int, help='Limit pages or font pairs per synthetic condition')
    args = parser.parse_args(argv)
    run(args.group, args.seeds, args.output, args.limit)


if __name__ == '__main__':
    main()
