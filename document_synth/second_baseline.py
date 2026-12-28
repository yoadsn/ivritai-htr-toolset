"""Interlinear insertions and line-end spillovers on the shared HTR ink canvas."""

import numpy as np
from PIL import Image, ImageDraw

from document_synth.crossouts import handwritten_phrase_mask


INSERTION_MARKS = ("mixed", "caret", "wedge", "arrow", "ramp")
INSERTION_LENGTHS = ("mixed", "1", "2", "3", "4", "half")


def choose_insertion_span(rng, fitted, length):
    """Select an interior run without disturbing the source word order."""
    if length == "mixed":
        length = str(rng.choice(INSERTION_LENGTHS[1:], p=[0.44, 0.26, 0.15, 0.11, 0.04]))
        if length != "half":
            length = str(min(int(length), len(fitted) - 2))
    if length != "half":
        count = int(length)
        if count > len(fitted) - 2:
            return None
        start = int(rng.integers(1, len(fitted) - count))
        return start, start + count

    cumulative = np.r_[0, np.cumsum([box[2] - box[0] + gap for _, _, box, gap in fitted])]
    candidates = []
    for start in range(1, len(fitted) - 3):
        for stop in range(start + 3, len(fitted)):
            width = cumulative[stop] - cumulative[start]
            ratio = width / (cumulative[-1] - width)
            if 0.60 <= ratio <= 1.0:
                candidates.append((abs(ratio - 0.76), start, stop))
    if not candidates:
        return None
    nearest = sorted(candidates)[:3]
    _, start, stop = nearest[int(rng.integers(len(nearest)))]
    return start, stop


def insertion_tip_level(right_word, left_word, ss):
    """Find the upper shoulder of the letter bodies at the two edges of the gap."""
    levels = []
    for word, from_right in ((right_word, False), (left_word, True)):
        image, px, py, left, top, right, bottom, _ = word
        edge_width = min(right - left, (bottom - top) * 0.67)
        edge = right - edge_width if from_right else left
        x0 = round(edge * ss) - px
        x1 = x0 + max(1, round(edge_width * ss))
        mass = np.asarray(image)[:, x0:x1].sum(axis=1).cumsum()
        if mass[-1] > 0:
            levels.append((py + np.searchsorted(mass, mass[-1] * 0.29)) / ss)
    return min(levels) if levels else min(right_word[4], left_word[4])


def _curve(start, control, end):
    t = np.linspace(0, 1, 12)[:, None]
    return (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t ** 2 * end


def _insertion_mark(rng, style, tip, phrase_center, word_width, height, stroke):
    """Return a small pen gesture, jittered around the actual gap between words."""
    x, y = tip
    left = np.array([x - height * rng.uniform(0.58, 0.95), y - height * rng.uniform(0.73, 1.05)])
    right = np.array([x + height * rng.uniform(0.48, 0.95), y - height * rng.uniform(0.58, 1.05)])
    if style == "wedge":
        reach = min(word_width * rng.uniform(0.48, 0.78), height * 2.6)
        center = float(np.clip(phrase_center, x - reach * 0.32, x + reach * 0.32))
        left = np.array([min(left[0], center - reach), y - height * 1.10])
        right = np.array([max(right[0], center + reach), y - height * 1.08])
    tip = np.array(tip)
    if style == "ramp":
        # A single rising stroke follows Hebrew reading direction. Its foot
        # stays in the gap, while its upper end runs alongside the insertion.
        reach = min(word_width * 0.95, height * rng.uniform(1.05, 1.75))
        end = np.array([x - reach, y - height * rng.uniform(1.25, 1.65)])
        bend = np.array([x - reach * rng.uniform(0.08, 0.35), y - height * rng.uniform(0.66, 0.95)])
        paths = (_curve(tip, bend, end),)
    elif style == "arrow":
        start = np.array([phrase_center, y - height * 1.08])
        shaft = _curve(start, np.array([x + (phrase_center - x) * 0.19, start[1]]), tip)
        head = np.stack([tip * 0.46 + left * 0.54, tip, tip * 0.46 + right * 0.54])
        paths = (shaft, head)
    else:
        left_arm = _curve(left, left * 0.53 + tip * 0.47 + [0, height * 0.10], tip)
        right_arm = _curve(tip, tip * 0.45 + right * 0.55 - [0, height * 0.14], right)
        paths = (np.concatenate([left_arm, right_arm[1:]]),)
    points = np.concatenate(paths)
    origin = np.floor(points.min(axis=0)).astype(int) - stroke
    end = np.ceil(points.max(axis=0)).astype(int) + stroke + 1
    mask = Image.new("L", tuple(end - origin))
    draw = ImageDraw.Draw(mask)
    for path in paths:
        draw.line([tuple(point) for point in path - origin], fill=255, width=stroke, joint="curve")
    return mask, *map(int, origin)


def _overlap(mask, x, y, other, ox, oy):
    """Check actual strokes; the empty corner of a glyph box can hold a mark."""
    left, top = max(x, ox), max(y, oy)
    right, bottom = min(x + mask.width, ox + other.width), min(y + mask.height, oy + other.height)
    if left >= right or top >= bottom:
        return False
    a = np.asarray(mask.crop((left - x, top - y, right - x, bottom - y)))
    b = np.asarray(other.crop((left - ox, top - oy, right - ox, bottom - oy)))
    return bool(np.any((a >= 72) & (b >= 72)))


def place_second_baseline(
    rng, canvas, text, font, to_visual, ss, *, x_limits, y_limits, anchor_x, stroke_px, mark=None, parent_words=(),
):
    """Stage a smaller phrase and optional marker without touching existing page ink."""
    glyph = handwritten_phrase_mask(text, font, to_visual)
    if glyph is None:
        return None
    left, right = (round(x * ss) for x in x_limits)
    top, bottom = (round(y * ss) for y in y_limits)
    anchor = anchor_x * ss
    stroke = max(1, round(stroke_px * ss * rng.uniform(0.74, 1.05)))
    word_count = len(text.split())
    mark_scale = {"ramp": (0.21, 0.29), "arrow": (0.14, 0.21)}.get(mark, (0.09, 0.16))
    mark_height = max(3 * ss, round(font.size * rng.uniform(*mark_scale))) if mark else 0
    mark_clearance = 0.68 if mark == "ramp" else 1.1
    writing_bottom = bottom - (
        round(mark_height * mark_clearance) + stroke + max(1, round(0.40 * ss)) if mark else 0
    )
    tilt = min(6, 13 / word_count) if mark else 6
    glyph = glyph.rotate(float(rng.uniform(-tilt, tilt)), resample=Image.Resampling.BICUBIC, expand=True)
    glyph = glyph.crop(glyph.getbbox())
    scale = min(rng.uniform(0.62, 0.91), (writing_bottom - top - ss) / glyph.height,
                (right - left - ss) / glyph.width)
    if scale < 0.44:
        return None
    glyph = glyph.resize(
        (round(glyph.width * scale * rng.uniform(0.86, 1.0)), round(glyph.height * scale)),
        Image.Resampling.LANCZOS,
    )
    glyph = glyph.crop(glyph.getbbox())
    if glyph.width > right - left or glyph.height > writing_bottom - top:
        return None
    if mark:
        word_width = glyph.width / word_count
        if mark == "ramp":
            offset = word_width * rng.uniform(0.16, 0.37)
        elif mark == "arrow":
            offset = rng.choice([-1, 1]) * min(word_width * 0.46, mark_height * rng.uniform(0.95, 1.55))
        else:
            offset = rng.uniform(-0.22, 0.22) * word_width
        x = int(np.clip(round(anchor + offset - glyph.width / 2), left, right - glyph.width))
        y = writing_bottom - glyph.height
    else:
        x = left
        if x + glyph.width < anchor:
            return None
        y = top + round((writing_bottom - top - glyph.height) * rng.uniform(0.05, 0.38))
    extra_tiles = []
    if mark:
        local_center = float(np.clip(x + glyph.width / 2, anchor - mark_height * 1.55, anchor + mark_height * 1.55))
        marker = _insertion_mark(rng, mark, (anchor, bottom - stroke), local_center,
                                 word_width, mark_height, stroke)
        if mark == "ramp":
            # Wider phrases can cross the ramp in x. Lift them only enough
            # to clear the stroke, so there is no line drawn over the letters.
            while y >= top and _overlap(glyph, x, y, *marker):
                y -= 1
        extra_tiles.append(marker)

    staged = []
    for mask, px, py in [(glyph, x, y), *extra_tiles]:
        bx0, by0, bx1, by1 = mask.getbbox()
        x0, y0, x1, y1 = px + bx0, py + by0, px + bx1, py + by1
        if x0 < left or x1 > right or y0 < top or y1 > bottom:
            return None
        if x0 < 2 * ss or y0 < 2 * ss or x1 > canvas.width - 2 * ss or y1 > canvas.height - 2 * ss:
            return None
        if mark and (_overlap(mask, px, py, canvas, 0, 0)
                     or any(_overlap(mask, px, py, word, wx, wy) for word, wx, wy, *_ in parent_words)):
            return None
        if not mark and canvas.crop((x0 - ss, y0 - ss, x1 + ss, y1 + ss)).getbbox() is not None:
            return None
        staged.append((mask.crop((bx0, by0, bx1, by1)), x0, y0, tuple(v / ss for v in (x0, y0, x1, y1))))
    return staged
