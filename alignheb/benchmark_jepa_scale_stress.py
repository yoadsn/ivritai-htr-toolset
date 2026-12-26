"""Opt-in controlled source-scale stress on historical clean synthetic pages.

Example: python -m alignheb.benchmark_jepa_scale_stress --limit 2 --magnitude 0.125
This is not run by the historical benchmark or training pipelines.
"""
import argparse
from collections import Counter, defaultdict
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from alignheb import benchmark_jepa_align as baseline
from alignheb import benchmark_jepa_pool as pool
from alignheb import control, encoder, jepa_align, matching, sinai, visual
from alignheb import jepa_scale_continuation_eval as continuation

OUTPUT = Path(__file__).with_name('jepa-scale-stress.json')


def conditions(magnitudes):
    result = [('identity', 1., 1.)]
    for m in magnitudes:
        for name, x, y in (
            ('h_plus', 1 + m, 1.), ('h_minus', 1 - m, 1.),
            ('v_plus', 1., 1 + m), ('v_minus', 1., 1 - m),
            ('h_plus_v_minus', 1 + m, 1 - m),
            ('h_minus_v_plus', 1 - m, 1 + m),
        ):
            result.append((f'{name}_{m:g}', x, y))
    return result


def warp(ink, sx, sy):
    """Resize all columns and scale vertically about y=71; report cropped ink.

    Bilinear interpolation uses floating-point ink; the expanded vertical
    canvas is cropped only at the fixed 96-high model canvas boundary.
    """
    if sx == 1 and sy == 1:
        return ink.copy(), {'clipped_ink': 0., 'expanded_ink': float(ink.sum()),
                            'clipped_pixels': 0}
    height, width = ink.shape
    new_width = max(1, round(width * sx))
    new_height = max(1, round(height * sy))
    resized = np.asarray(Image.fromarray(ink.astype(np.float32), mode='F').resize(
        (new_width, new_height), Image.Resampling.BILINEAR), dtype=np.float32)
    # Pixel-center convention: coordinate 71 remains fixed modulo integer rounding.
    top = round(71 - (71 + .5) * new_height / height + .5)
    lo, hi = max(0, -top), min(new_height, height - top)
    out = np.zeros((height, new_width), dtype=np.float32)
    if hi > lo:
        out[top + lo:top + hi] = resized[lo:hi]
    clipped = np.concatenate((resized[:lo].ravel(), resized[hi:].ravel()))
    return out, {'clipped_ink': float(clipped.sum()),
                 'expanded_ink': float(resized.sum()),
                 'clipped_pixels': int(np.count_nonzero(clipped))}


def synthetic_case(index, factor, held):
    source, reference_font = held[index % len(held)], held[(index + 1) % len(held)]
    rng = random.Random(42 + index * 1009)
    rng.sample(control.eligible_fonts(), 2)
    words = [rng.choice(control.WORDS) for _ in range(rng.randint(45, 80))]
    page = control.synthesize(rng, source['id'], words, line_width_factor=factor,
                              return_images=True)
    reference, intervals = visual.render_reference(words, reference_font['id'])
    return page, reference, baseline.reference_edges(reference, intervals), source, reference_font


def align(parts, target, edges):
    source = np.concatenate(parts)
    cuts = (np.cumsum([len(p) for p in parts])[:-1] / len(source)).tolist()
    cost = np.clip(1. - source @ target.T, 0., 2.)
    return matching.align(visual.gap_cost(cost), cuts, edges)[0]


def run(magnitudes, limit, output, device='cpu', cli=None):
    if not magnitudes or any(not np.isfinite(m) or not 0 < m < 1 for m in magnitudes):
        raise ValueError('magnitudes must be finite and between 0 and 1')
    if len(set(magnitudes)) != len(magnitudes) or limit is not None and limit < 1:
        raise ValueError('magnitudes must be unique and limit positive')
    torch.set_num_threads(2)
    held = encoder.split_fonts()[1]
    if len(held) < 20:
        raise ValueError('Need 20 held-out fonts')
    models, metadata = {}, {}
    for arm, step in [('baseline', 0), ('control', 25000), ('jitter', 25000)]:
        model, info = continuation.load_checkpoint(continuation.checkpoint_path(arm, step))
        models[arm] = model.to(device).eval().requires_grad_(False)
        metadata[arm] = info
    variants = conditions(magnitudes)
    report = {
        'cli': ['python', '-m', 'alignheb.benchmark_jepa_scale_stress'] +
               (sys.argv[1:] if cli is None else list(cli)),
        'protocol': {
            'pages': 'Historical clean held-out synthetic long indices 0-19 and short 20-39; limit applies separately to each.',
            'models': metadata, 'device': device, 'height': 96, 'pooling': 'mean',
            'conditions': [{'name': n, 'horizontal': x, 'vertical': y} for n, x, y in variants],
            'warp': 'Independent whole normalized source-strip scales; bilinear float ink, horizontal canvas resized without cropping; vertical around baseline y=71 into the fixed 96px canvas. No renormalization.',
            'clipping': 'All cases retained, including vertical clipping. Report clipped nonzero interpolated pixels and ink mass against expanded ink mass per page and condition; clipping may confound scale effects.',
            'reference': 'Reference and word edges fixed across conditions and models; normalized once per page, described once per model/page. Source cuts recomputed per condition.',
            'scores': 'Historical sinai.score_matched exact span and boundary counts; deltas are paired within page.',
        }, 'pages': [], 'totals': {}, 'paired_page_deltas': []}
    totals = defaultdict(lambda: defaultdict(Counter))
    pool.write_report(Path(output), report)
    for factor, length, offset in [(2.5, 'long', 0), (1., 'short', 20)]:
        for i in range(min(20, limit) if limit is not None else 20):
            index = i + offset
            page, ref, edges, source_font, ref_font = synthetic_case(index, factor, held)
            normalized = [jepa_align.normalize96(image) for image in page['images']]
            ref_ink = jepa_align.normalize96(ref)
            targets = {arm: jepa_align.pool_rows(jepa_align.describe_ink_rows(ref_ink, model), 'mean')
                       for arm, model in models.items()}
            rows = {}
            for name, sx, sy in variants:
                warped, clip = zip(*(warp(ink, sx, sy) for ink in normalized))
                clipping = {'strips_with_clipped_ink': sum(c['clipped_pixels'] > 0 for c in clip),
                            'clipped_pixels': sum(c['clipped_pixels'] for c in clip),
                            'clipped_ink': sum(c['clipped_ink'] for c in clip),
                            'expanded_ink': sum(c['expanded_ink'] for c in clip)}
                scores = {}
                for arm, model in models.items():
                    parts = [jepa_align.pool_rows(jepa_align.describe_ink_rows(ink, model), 'mean')
                             for ink in warped]
                    spans = align(parts, targets[arm], edges)
                    scores[arm] = sinai.score_matched(spans, page['gt_spans'],
                                                       list(range(len(page['gt_spans']))))
                    totals[length][f'{name}/{arm}'].update(scores[arm])
                rows[name] = {'scores': scores, 'clipping': clipping}
            report['pages'].append({'page': index, 'length': length, 'mode': 'clean',
                                    'source_font': source_font['path'], 'reference_font': ref_font['path'],
                                    'conditions': rows})
            for name, _, _ in variants:
                for left, right in [('jitter', 'control'), ('control', 'baseline'), ('jitter', 'baseline')]:
                    a, b = rows[name]['scores'][left], rows[name]['scores'][right]
                    report['paired_page_deltas'].append({
                        'page': index, 'length': length, 'condition': name,
                        'comparison': f'{left}_minus_{right}',
                        'exact_spans': a['exact_spans'] - b['exact_spans'],
                        'exact_span_rate': (a['exact_spans'] - b['exact_spans']) / a['lines'],
                        'exact_boundaries': a['exact_boundaries'] - b['exact_boundaries'],
                    })
                for arm in models:
                    a, b = rows[name]['scores'][arm], rows['identity']['scores'][arm]
                    report['paired_page_deltas'].append({
                        'page': index, 'length': length, 'condition': name,
                        'comparison': f'{arm}_minus_identity',
                        'exact_spans': a['exact_spans'] - b['exact_spans'],
                        'exact_span_rate': (a['exact_spans'] - b['exact_spans']) / a['lines'],
                        'exact_boundaries': a['exact_boundaries'] - b['exact_boundaries'],
                    })
            report['totals'] = totals
            pool.write_report(Path(output), report)
            print(length, index, flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--magnitude', type=float, nargs='+', default=[.125, .25])
    parser.add_argument('--limit', type=int, help='Number of pages per length, at most 20')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    run(args.magnitude, args.limit, args.output, args.device, argv)


if __name__ == '__main__':
    main()
