"""Plan and draw handwritten deletions on the supersampled HTR ink layer."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, maximum_filter

from document_synth.htr_font import draw_htr_text


CROSSOUT_MODES = ("off", "mixed", "word", "phrase", "false_start", "replacement", "full_line")
CROSSOUT_STYLES = ("auto", "single", "retraced", "wave", "scribble", "wavy_scribble")


def plan_crossout(rng, mode, fitted, candidates, font, to_visual, space_px, budget_ss, *, dense_ink=False):
    """Return edited ink units, the deleted span, and the text (if any) written above it."""
    if mode == "mixed":
        mode = str(rng.choice(CROSSOUT_MODES[2:], p=[0.37, 0.22, 0.17, 0.16, 0.08]))
    if mode == "full_line":
        return fitted, 0, len(fitted), "", mode
    if len(fitted) < 2:
        return None

    count = 1
    if mode in ("phrase", "replacement") and len(fitted) >= 3:
        count = int(rng.integers(2, min(5, len(fitted))))
    if mode == "phrase" and count == 1:
        return None
    start = int(rng.integers(0, len(fitted) - count + 1))
    stop = start + count
    replacement = ""

    if mode == "false_start":
        # A writer abandons the first few letters and starts the whole word again to their left.
        choices = [i for i, unit in enumerate(fitted) if unit[0][:2].isalpha() and len(unit[0]) >= 3]
        if not choices:
            return None
        start = int(rng.choice(choices))
        original = fitted[start]
        stem = original[0].split("-")[0].rstrip(".,:;!?'\")")
        longest = min(3, len(stem) - 1)
        shortest = 2 if longest >= 2 and rng.random() < 0.72 else 1
        prefix = stem[:int(rng.integers(shortest, longest + 1))]
        visual = to_visual(prefix)
        box = font.getbbox(visual)
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        gap = rng.uniform(0.52, 0.83) if dense_ink else rng.uniform(0.16, 0.34)
        fitted = fitted.copy()
        fitted[start:start + 1] = [
            (prefix, visual, box, original[3]),
            (*original[:3], space_px * float(gap)),
        ]
        stop = start + 1
        # Preserve the completed word and keep the whole correction within the line budget.
        while sum(box[2] - box[0] + gap for _, _, box, gap in fitted) > budget_ss:
            if len(fitted) <= stop + 1:
                return None
            fitted.pop()
    elif mode == "replacement":
        deleted = {unit[0] for unit in fitted[start:stop]}
        written = {unit[0] for unit in fitted}
        alternatives = [word for word in candidates if word and word not in written]
        if not alternatives:
            alternatives = [word for word in candidates if word and word not in deleted]
        if not alternatives:
            return None
        first = int(rng.integers(len(alternatives)))
        length = 2 if count > 1 and first + 1 < len(alternatives) and rng.random() < 0.45 else 1
        replacement = " ".join(alternatives[first:first + length])
    return fitted, start, stop, replacement, mode


def _ink_profile(words, ss):
    """Measure stroke width and central letter-body targets from the rendered word masks."""
    targets = []
    widths = []
    for image, px, py, left, top, right, bottom, _ in reversed(words):
        ink = np.asarray(image)
        # Distance ridges estimate the local pen width; the median discounts
        # wide joins and thin terminals without needing per-font metadata.
        distances = distance_transform_edt(ink >= 128)
        ridges = distances[(distances > 0) & (distances == maximum_filter(distances, size=3))]
        if ridges.size:
            widths.append(2.0 * np.median(ridges) - 1.0)

        rows = ink.sum(axis=1).cumsum()
        if not rows[-1]:
            continue
        body_center = int(np.searchsorted(rows, rows[-1] * 0.5))
        half_body = max(2, round((bottom - top) * ss * 0.24))
        body_top = max(0, body_center - half_body)
        body_bottom = body_center + half_body + 1
        sections = max(1, round((right - left) / max(6.0, 0.55 * (bottom - top))))
        edges = np.linspace(round(left * ss) - px, round(right * ss) - px, sections + 1, dtype=int)
        for start, stop in zip(edges[:-1], edges[1:]):
            section = ink[:, start:stop]
            mass = section[body_top:body_bottom].sum(axis=1).cumsum()
            # A section with almost no body ink is usually a tall ascender
            # or a long descender; it shouldn't attract its own touch-up.
            if not mass.size or mass[-1] < max(128, 0.14 * section.sum()):
                continue
            low, mid, high = (body_top + np.searchsorted(mass, mass[-1] * q) for q in (0.34, 0.50, 0.66))
            targets.append(((px + (start + stop) * 0.5) / ss,
                            (py + low) / ss, (py + mid) / ss, (py + high) / ss))
    typical_width = float(np.median(widths)) if widths else None
    return np.asarray(sorted(targets), dtype=float).reshape(-1, 4), typical_width


def _wavy_scribble_path(rng, xs, trend, body_height, min_y=None):
    """Sweep up and down while advancing in uneven bursts with local reversals."""
    left, right = xs[0], xs[-1]
    width = right - left
    turns = max(4, round(width / (body_height * rng.uniform(0.28, 0.63))))
    travel = np.r_[0.0, np.cumsum(rng.uniform(0.57, 1.48, turns + 1))]
    travel *= width / travel[-1]
    direction = (-1.0) ** np.arange(turns) * float(rng.choice([-1, 1]))
    slant = rng.uniform(0.53, 1.04) * width / (turns + 1)
    turn_x = left + np.clip(travel[1:-1] + direction * slant * rng.uniform(0.64, 1.35, turns), 0, width)
    x = np.r_[left, turn_x, right]
    reach = body_height * rng.uniform(0.32, 0.57)
    offset = np.r_[direction[0] * rng.uniform(0.03, 0.22),
                   direction * rng.uniform(0.55, 1.38, turns),
                   direction[-1] * rng.uniform(0.03, 0.22)]
    y = np.interp(x, xs, trend) + reach * offset
    if min_y is not None:
        y = np.maximum(y, min_y)
    points = np.column_stack([x, y])
    # Ease the reversals without smoothing them into a regular sinusoid.
    rounding = rng.uniform(0.08, 0.36, (len(points) - 1, 1))
    edges = points[1:] - points[:-1]
    turn = points[1:-1]
    entry = turn - rounding[:-1] * edges[:-1]
    exit = turn + rounding[1:] * edges[1:]
    t = np.linspace(0, 1, 5)[None, :, None]
    rounded = (1 - t) ** 2 * entry[:, None] + 2 * t * (1 - t) * turn[:, None] + t ** 2 * exit[:, None]
    return np.vstack([points[0], rounded.reshape(-1, 2), points[-1]])[::-1]


def _crosses_ink_body(path, centers_x, low, high):
    """Check every crossing of a target column, including backward and vertical motions."""
    start, end = path[:-1], path[1:]
    dx = end[:, 0] - start[:, 0]
    x = centers_x[:, None]
    in_range = (x >= np.minimum(start[:, 0], end[:, 0])) & (x <= np.maximum(start[:, 0], end[:, 0]))
    along = (x - start[:, 0]) / np.where(dx == 0, 1.0, dx)
    y = start[:, 1] + along * (end[:, 1] - start[:, 1])
    min_y = np.where(dx == 0, np.minimum(start[:, 1], end[:, 1]), y)
    max_y = np.where(dx == 0, np.maximum(start[:, 1], end[:, 1]), y)
    return np.any(in_range & (max_y >= low[:, None]) & (min_y <= high[:, None]), axis=1)


def draw_crossout(
    rng, canvas, bounds, words, style, stroke_px, ss, *, heavy_ink=False, tight_gap=False, above_bottom=None,
):
    """Make quick pen sweeps and revisit only the ink missed by the first passes."""
    x0, y0, x1, y1 = bounds
    height = y1 - y0
    # Project just past the deleted ink on heavier pages so a strike reads
    # as a separate gesture. Keep clear of the rewritten word at a false start.
    extension = 0.28 if heavy_ink else 0.12
    left = x0 if tight_gap else x0 - height * float(rng.uniform(0, extension))
    right = x1 + height * float(rng.uniform(0.10, 0.20) if tight_gap else rng.uniform(0, extension))
    width = max(1.0, right - left)
    targets, ink_width = _ink_profile(words, ss)
    if not len(targets):
        targets = np.array([[(x0 + x1) / 2, y0 + 0.35 * height, (y0 + y1) / 2, y0 + 0.65 * height]])
    centers_x, low, centers_y, high = targets.T
    level = float(np.median(centers_y))
    t = np.linspace(0, 1, max(16, int(width / 3)))
    xs = left + width * t
    # A hand follows the overall text band, not the outline of each letter.
    trend = level + 0.35 * (np.interp(xs, centers_x, centers_y) - level)
    if heavy_ink:
        trend = np.full_like(xs, level)
    pen_width = ink_width if ink_width is not None else stroke_px * ss
    # In a blurred/heavy scan especially, the strike should survive at least
    # as strongly as the handwriting. Let thin writers keep thin strokes.
    multiplier = rng.uniform(1.16, 1.43) if heavy_ink else rng.uniform(1.00, 1.24)
    if tight_gap:
        multiplier *= 1.12
    pressure = max(1.0, min(pen_width * multiplier, height * ss * 0.34))
    paths = []
    pass_count = {"retraced": 2, "scribble": int(rng.integers(2, 5))}.get(style, 1)
    body_height = float(np.median([word[6] - word[4] for word in words]))
    if style == "wavy_scribble":
        ceiling = None if above_bottom is None else above_bottom + pressure / ss
        paths.append(_wavy_scribble_path(rng, xs, trend, body_height, ceiling))
        pass_count = 0

    for pass_index in range(pass_count):
        tilt_limit = 0.07 if heavy_ink else 0.30
        tilt = height * float(rng.uniform(-tilt_limit, tilt_limit)) * (t - 0.5)
        bow = height * float(rng.uniform(-0.09, 0.09)) * np.sin(np.pi * t)
        offset = height * float(rng.uniform(-0.07, 0.07))
        wave = 0.0
        if style == "wave":
            cycles = max(0.55, width / max(3.2 * height, 1.0))
            phase = float(rng.uniform(0, 2 * np.pi))
            wave = height * float(rng.uniform(0.09, 0.18)) * np.sin(
                2 * np.pi * cycles * t + phase + 0.55 * np.sin(9 * t)
            )
        if style == "scribble" and pass_index:
            # Tight, angular backtracking through the body of the word.
            knobs = int(rng.integers(4, 8))
            zigzag = np.where(np.arange(knobs) % 2, 1, -1) * rng.uniform(0.06, 0.17, knobs)
            wave = height * np.interp(t, np.linspace(0, 1, knobs), zigzag)
        path = np.column_stack([xs, trend + offset + tilt + bow + wave])
        paths.append(path[::-1] if pass_index % 2 else path)

    # Check the middle of the ink across the whole span. Repair missed sections
    # with one short sweep per gap, rather than adding low strokes in whitespace.
    hit = np.zeros(len(targets), dtype=bool)
    tolerance = pressure * 0.23 / ss
    for path in paths:
        hit |= _crosses_ink_body(path, centers_x, low - tolerance, high + tolerance)
    missed = np.flatnonzero(~hit)
    if len(missed):
        # Run past the missed letter into its neighbors so the follow-up
        # reads as a deletion gesture, not a little crossbar on one glyph.
        reach = 0.90 * body_height
        breaks = np.flatnonzero(np.diff(centers_x[missed]) > 2 * reach) + 1
        for run in np.split(missed, breaks):
            first, last = run[0], run[-1]
            start = max(left, min(centers_x[first] - reach, centers_x[max(0, first - 1)]))
            end = min(right, max(centers_x[last] + reach, centers_x[min(len(centers_x) - 1, last + 1)]))
            run_x = centers_x[run]
            run_y = centers_y[run]
            repair_x = np.r_[start, run_x, end]
            repair_y = np.r_[run_y[0], run_y, run_y[-1]]
            paths.append(np.column_stack([repair_x, repair_y]))

    draw = ImageDraw.Draw(canvas)
    extent = []
    for path in paths:
        phase = float(rng.uniform(0, 2 * np.pi))
        for i, (first, second) in enumerate(zip(path[:-1], path[1:])):
            pen = max(1, round(pressure * (1.0 + 0.12 * np.sin(phase + i * 0.45))))
            draw.line([tuple(first * ss), tuple(second * ss)], fill=255, width=pen)
            extent.extend((first, second))
    points = np.asarray(extent)
    pad = pressure / ss
    return (*tuple(points.min(axis=0) - pad), *tuple(points.max(axis=0) + pad))


def handwritten_phrase_mask(text, font, to_visual):
    """Draw words in RTL order with the same font as the main row."""
    visual = " ".join(to_visual(word) for word in reversed(text.split()))
    l, t, r, b = font.getbbox(visual)
    if r <= l or b <= t:
        return None
    glyph = Image.new("L", (r - l + 4, b - t + 4))
    draw_htr_text(ImageDraw.Draw(glyph), (2 - l, 2 - t), visual, font)
    ink = glyph.getbbox()
    if ink is None:
        return None
    return glyph.crop(ink)


def draw_replacement(rng, canvas, text, bounds, font, to_visual, ss):
    """Place smaller handwriting over the cancelled span, using the same writer and ink."""
    glyph = handwritten_phrase_mask(text, font, to_visual)
    if glyph is None:
        return None
    x0, y0, x1, y1 = (value * ss for value in bounds)
    scale = min(float(rng.uniform(0.63, 0.88)), (x1 - x0) * 1.06 / glyph.width)
    glyph = glyph.resize((max(1, round(glyph.width * scale)), max(1, round(glyph.height * scale))),
                         Image.Resampling.LANCZOS)
    glyph = glyph.rotate(float(rng.uniform(-7, 7)), resample=Image.Resampling.BICUBIC, expand=True)
    glyph = glyph.crop(glyph.getbbox())
    x = round(x1 - glyph.width - max(0, x1 - x0 - glyph.width) * rng.uniform(0.05, 0.65))
    y = round(y0 - glyph.height + (y1 - y0) * rng.uniform(-0.11, 0.10))
    if x < 0 or y < 0 or x + glyph.width > canvas.width:
        return None
    box = (x, y, x + glyph.width, y + glyph.height)
    dst = canvas.crop(box)
    if dst.getbbox() is not None:
        return None
    canvas.paste(Image.fromarray(np.maximum(np.asarray(dst), np.asarray(glyph))), (x, y))
    return tuple(value / ss for value in box)
