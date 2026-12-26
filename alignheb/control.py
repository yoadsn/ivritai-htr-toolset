"""Offline width-only control; all indices are logical, half-open word indices."""
from __future__ import annotations

import argparse
import io
import json
import math
import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version
from document_synth.synth import HEBREW_WORDS
from alignheb.fonts import handwriting_fonts, font_bytes, font_info

LETTERS = set('אבגדהוזחטיךכלםמןנסעףפץצקרשת')
WORDS = tuple(w for w in HEBREW_WORDS if len(w) >= 2 and set(w) <= LETTERS)


def eligible_fonts():
    """One regular OH face per writer directory; exclude named display/print styles."""
    selected = {}
    for f in handwriting_fonts():
        p = Path(f['path'])
        name = p.stem.lower()
        writer = p.parent.name.lower()
        if not writer.startswith('oh') or writer == 'oh':
            continue
        if not name.endswith('-regular') or any(x in name for x in ('dfus', 'serif', 'graffiti', 'stam')):
            continue
        info = font_info(f['id'])
        if not set(map(ord, LETTERS)) <= set(info['codepoints']) or set(info['blacklist']) & LETTERS:
            continue
        selected.setdefault(writer, f)
    return list(selected.values())


@lru_cache(maxsize=512)
def load_font(font_id, size):
    # BASIC avoids platform-dependent RAQM. Only unmarked Hebrew is supported.
    return ImageFont.truetype(io.BytesIO(font_bytes(font_id)), size,
                              layout_engine=ImageFont.Layout.BASIC)


def visual_word(word):
    if not word or not set(word) <= LETTERS:
        raise ValueError('Only unmarked Hebrew letters are supported')
    # Hebrew has no contextual joining here: reverse order, never mirror glyphs.
    return word[::-1]


def word_advance(word, font):
    return font.getlength(visual_word(word))


def measure_reference(words, font_id, size=40):
    font = load_font(font_id, size)
    return [word_advance(w, font) for w in words], font.getlength(' ')


def save_reference(words, font_id, path):
    font = load_font(font_id, 40)
    advances, space = measure_reference(words, font_id)
    im = Image.new('L', (math.ceil(sum(advances) + space * (len(words)-1)) + 20, 120), 255)
    draw = ImageDraw.Draw(im)
    x = im.width - 10
    for word, advance in zip(words, advances):
        x -= advance
        draw.text((round(x), 4), visual_word(word), font=font, fill=0)
        x -= space
    im.save(path)


def partition(widths, advances, space):
    """Global scale from totals; DP minimizes sum squared relative width residuals.

    Candidate spans consume all words, at least one per cutout. The number of
    within-line spaces is N-L for *every* candidate, so scale is independent of
    unknown boundaries. Deterministic ties choose the earliest previous boundary.
    """
    n, m = len(advances), len(widths)
    if m == 0 or n < m or any(x <= 0 for x in widths) or any(x <= 0 for x in advances) or space < 0:
        raise ValueError('Need positive widths/advances and at least one word per line')
    scale = sum(widths) / (sum(advances) + space * (n - m))
    prefix = [0.0]
    for a in advances:
        prefix.append(prefix[-1] + a)
    dp = [math.inf] * (n + 1)
    dp[0] = 0.0
    parents = []
    for line, width in enumerate(widths):
        nxt = [math.inf] * (n + 1)
        parent = [-1] * (n + 1)
        for end in range(line + 1, n - (m - line - 1) + 1):
            for start in range(line, end):
                expected = scale * (prefix[end] - prefix[start] + space * (end - start - 1))
                cost = dp[start] + ((width - expected) / width) ** 2
                if cost < nxt[end]:
                    nxt[end], parent[end] = cost, start
        parents.append(parent)
        dp = nxt
    spans = []
    end = n
    for parent in reversed(parents):
        start = parent[end]
        spans.append([start, end])
        end = start
    return list(reversed(spans))


def equal_partition(n, m):
    if m < 1 or n < m:
        raise ValueError('Need at least one word per line')
    return [[i * n // m, (i + 1) * n // m] for i in range(m)]


def score(pred, truth):
    if len(pred) != len(truth) or not pred or pred[-1][1] != truth[-1][1]:
        raise ValueError('Substitution-only spans must have equal coverage')
    boundaries = [p[1] for p in pred[:-1]]
    target = [p[1] for p in truth[:-1]]
    def assignment(spans):
        return [i for i, (a, b) in enumerate(spans) for _ in range(a, b)]
    pa, ta = assignment(pred), assignment(truth)
    return {'exact_spans': sum(a == b for a, b in zip(pred, truth)), 'lines': len(truth),
            'exact_boundaries': sum(a == b for a, b in zip(boundaries, target)),
            'boundaries': len(target), 'boundary_abs_error_sum': sum(abs(a-b) for a,b in zip(boundaries,target)),
            'correct_words': sum(a == b for a, b in zip(pa, ta)), 'words': len(ta)}


def synthesize(rng, font_id, words, out_dir=None, line_width_factor=1.0, *, return_images=False):
    if not math.isfinite(line_width_factor) or line_width_factor <= 0:
        raise ValueError('line width factor must be positive and finite')
    size = rng.randint(30, 48)
    base = load_font(font_id, size)
    space = base.getlength(' ') * rng.uniform(0.85, 1.5)
    target = rng.uniform(320, 590) * line_width_factor
    spans = []
    start = 0
    # Independent line-width targets; occasionally terminate early like paragraph lines.
    while start < len(words):
        limit = target * rng.uniform(.72, 1.12)
        end, used = start, 0.0
        while end < len(words):
            w = word_advance(words[end], base) + (space if end > start else 0)
            if end > start and used + w > limit:
                break
            used += w
            end += 1
            if end - start >= 2 and rng.random() < .07:
                break
        spans.append([start, end])
        start = end
    widths, images, line_meta = [], [], []
    for a, b in spans:
        jitter = rng.uniform(.94, 1.06)
        font = load_font(font_id, max(10, round(size * jitter)))
        gap = font.getlength(' ') * (space / base.getlength(' '))
        length = sum(word_advance(w, font) for w in words[a:b]) + gap * (b-a-1)
        margin_l, margin_r = rng.randint(5, 20), rng.randint(5, 20)
        im = Image.new('L', (math.ceil(length) + margin_l + margin_r + 12, size * 3), 255)
        d = ImageDraw.Draw(im)
        x = im.width - margin_r - 6
        for word in words[a:b]:
            adv = word_advance(word, font)
            x -= adv
            d.text((round(x), 4), visual_word(word), font=font, fill=0)
            x -= gap
        box = Image.eval(im, lambda p: 255-p).getbbox()
        if not box:
            raise ValueError('Empty rendered line')
        widths.append(box[2] - box[0])
        # Keep margins in inspectable cutout, but never count them as ink width.
        crop = im.crop((max(0, box[0]-margin_l), max(0, box[1]-5), min(im.width, box[2]+margin_r), min(im.height, box[3]+5)))
        images.append(crop)
        line_meta.append({'font_size': font.size, 'scale_jitter': jitter, 'space_px': gap,
                          'margins_px': [margin_l, margin_r], 'ink_bbox': list(box)})
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(images):
            im.save(out_dir / f'line_{i:02d}.png')
        sheet = Image.new('L', (max(im.width for im in images), sum(im.height + 8 for im in images)), 255)
        y = 0
        for im in images:
            sheet.paste(im, (sheet.width-im.width, y)); y += im.height + 8
        sheet.save(out_dir / 'page.png')
    result = {'words': words, 'gt_spans': spans, 'widths': widths, 'page_font_size': size,
              'target_width': target, 'lines': line_meta}
    if return_images:
        result['images'] = images
    return result


def corrupt(words, rate, rng):
    result = list(words)
    indices = rng.sample(range(len(words)), round(rate * len(words)))
    for i in indices:
        replacement = rng.choice(WORDS)
        while replacement == words[i]:
            replacement = rng.choice(WORDS)
        result[i] = replacement
    return result, sorted(indices)


def run(pages, seed, output, samples, line_width_factor=1.0):
    if not math.isfinite(line_width_factor) or line_width_factor <= 0:
        raise ValueError('line width factor must be positive and finite')
    fonts = eligible_fonts()
    if len(fonts) < 2:
        raise RuntimeError('Need at least two distinct covered OH handwriting writers')
    output.mkdir(parents=True, exist_ok=True)
    records = []
    totals = {}
    for page_no in range(pages):
        page_seed = seed + page_no * 1009
        rng = random.Random(page_seed)
        source, reference = rng.sample(fonts, 2)
        words = [rng.choice(WORDS) for _ in range(rng.randint(45, 80))]
        page = synthesize(rng, source['id'], words, output / 'samples' / f'page_{page_no:03d}' if page_no < samples else None,
                          line_width_factor=line_width_factor)
        if page_no < samples:
            save_reference(words, reference['id'], output / 'samples' / f'page_{page_no:03d}' / 'reference.png')
        cases = []
        for rate in (0, .1, .2, .3):
            transcript, edits = corrupt(words, rate, random.Random(page_seed + 100000 + int(rate*100)))
            for mode, face in (('different_font', reference), ('same_font', source)):
                advances, space = measure_reference(transcript, face['id'])
                methods = {'equal_words': equal_partition(len(transcript), len(page['widths'])),
                           'characters': partition(page['widths'], [len(w) for w in transcript], 1),
                           'rendered_width': partition(page['widths'], advances, space)}
                results = {}
                for method, prediction in methods.items():
                    metrics = score(prediction, page['gt_spans'])
                    results[method] = {'spans': prediction, 'counts': metrics}
                    key = f'{mode}/{rate:.1f}/{method}'
                    aggregate = totals.setdefault(key, {k: 0 for k in metrics})
                    for k, value in metrics.items(): aggregate[k] += value
                cases.append({'corruption_rate': rate, 'changed_indices': edits, 'transcript': transcript,
                              'reference_mode': mode, 'reference_font_id': face['id'],
                              'reference_advances': advances, 'reference_space': space, 'results': results})
        records.append({'page_index': page_no, 'seed': page_seed, 'source_font_id': source['id'],
                        'different_reference_font_id': reference['id'], **page, 'cases': cases})
    summary = {}
    for key, c in totals.items():
        summary[key] = {'counts': c, 'exact_span_accuracy': c['exact_spans']/c['lines'],
                        'exact_boundary_accuracy': c['exact_boundaries']/c['boundaries'] if c['boundaries'] else None,
                        'mean_boundary_displacement': c['boundary_abs_error_sum']/c['boundaries'] if c['boundaries'] else None,
                        'word_to_cutout_accuracy': c['correct_words']/c['words']}
    used = {r['source_font_id'] for r in records} | {r['different_reference_font_id'] for r in records}
    metadata = {i: {k: v for k, v in font_info(i).items() if k != 'codepoints'} for i in sorted(used, key=int)}
    report = {'config': {'pages': pages, 'seed': seed, 'samples': samples, 'pillow': pillow_version,
                         'line_width_factor': line_width_factor,
                         'eligible_writer_count': len(fonts)}, 'fonts': metadata, 'summary': summary, 'pages': records}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pages', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, default=Path('alignheb-control-output'))
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--line-width-factor', type=float, default=1.0,
                   help='positive finite multiplier for the wrapping target (default: 1.0)')
    args = p.parse_args()
    if args.pages < 1 or args.samples < 0: p.error('pages must be positive and samples nonnegative')
    if not math.isfinite(args.line_width_factor) or args.line_width_factor <= 0:
        p.error('line-width-factor must be positive and finite')
    report = run(args.pages, args.seed, args.output, args.samples, args.line_width_factor)
    print(json.dumps(report['summary'], indent=2))
    print(f"Report: {args.output / 'report.json'}")


if __name__ == '__main__':
    main()
