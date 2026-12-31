"""Plan local writing corrections and render them with a font-mask fallback."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from document_synth.htr_font import draw_htr_text


DISFLUENCY_MODES = (
    "mixed", "squeezed_letter", "overwrite_letter", "overwrite_run",
    "overwrite_false_stroke", "retouch", "reink_letter", "reink_letters", "reink_word",
)
OVERWRITE_MODES = ("overwrite_letter", "overwrite_run", "overwrite_false_stroke")
DEFAULT_OVERWRITE_FACE_RATE = 0.50
_LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"
_FINALS = "ךםןףץ"


@dataclass(frozen=True)
class Correction:
    """An edit in logical reading order, independent of how ink is rendered."""

    mode: str
    start: int
    intended: str
    abandoned: str = ""

    def visual_indices(self, word_length):
        return range(word_length - self.start - len(self.intended), word_length - self.start)


def plan_correction(rng, mode, logical_word):
    """Pick one contiguous repair within a plain Hebrew word."""
    if len(logical_word) < 3 or any(letter not in _LETTERS + _FINALS for letter in logical_word):
        return None
    if mode == "mixed":
        mode = str(rng.choice(DISFLUENCY_MODES[1:]))
    size = 1
    if mode == "reink_word":
        size = len(logical_word)
    elif mode in ("overwrite_run", "reink_letters"):
        size = int(rng.integers(2, min(3, len(logical_word) - 1) + 1))
    if mode == "squeezed_letter":
        start = int(rng.integers(1, len(logical_word) - 1))
    elif mode == "retouch":
        # A heavier dot on a yod is usually indistinguishable from normal
        # pen pressure. Prefer letters where a short revisited stroke can show.
        longer = [i for i, letter in enumerate(logical_word) if letter != "י"]
        start = int(rng.choice(longer or len(logical_word)))
    else:
        start = int(rng.integers(len(logical_word) - size + 1))
    intended = logical_word[start:start + size]
    abandoned = ""
    if mode in ("overwrite_letter", "overwrite_run"):
        abandoned = "".join(str(rng.choice([other for other in _LETTERS if other != letter])) for letter in intended)
    return Correction(mode, start, intended, abandoned)


def _glyph(font, char, stroke):
    box = font.getbbox(char, stroke_width=stroke)
    mask = Image.new("L", (box[2] - box[0], box[3] - box[1]))
    draw_htr_text(ImageDraw.Draw(mask), (-box[0], -box[1]), char, font, stroke_width=stroke)
    ink_box = mask.getbbox()
    if ink_box is None:
        raise ValueError("Empty correction glyph")
    return mask.crop(ink_box), box[0] + ink_box[0], box[1] + ink_box[1]


def _deposit(canvas, mask, xy, strength):
    """Accumulate ink from successive passes, preserving gray antialiasing."""
    x, y = xy
    box = (x, y, x + mask.width, y + mask.height)
    if x < 0 or y < 0 or box[2] > canvas.width or box[3] > canvas.height:
        raise ValueError("Correction exceeds the word buffer")
    before = np.asarray(canvas.crop(box), dtype=np.float32)
    after = before + (1 - before / 255) * np.asarray(mask) * strength
    canvas.paste(Image.fromarray(np.rint(after).astype(np.uint8)), xy)


def _resize_at(mask, xy, xscale, yscale, dx=0, dy=0):
    width = max(1, round(mask.width * xscale))
    height = max(1, round(mask.height * yscale))
    position = (round(xy[0] + (mask.width - width) / 2 + dx), round(xy[1] + (mask.height - height) / 2 + dy))
    return mask.resize((width, height), Image.Resampling.BICUBIC), position


def _short_stroke(rng, size, width):
    """Approximate an abandoned pen movement without assuming glyph stroke order."""
    w, h = size
    mask = Image.new("L", size)
    x = rng.uniform(0.25, 0.75) * (w - 1)
    y = rng.uniform(0.16, 0.40) * (h - 1)
    dx = rng.uniform(-0.26, 0.26) * w
    points = [(x, y), (x + dx * 0.25, y + 0.12 * h), (x + dx, y + 0.37 * h)]
    ImageDraw.Draw(mask).line(points, fill=255, width=width, joint="curve")
    return mask


def _squeezed_layout(rng, glyphs, index, ss):
    """Fit the inserted glyph into a tight ink gap between the neighboring glyphs."""
    mask, xy = glyphs[index]
    near_full_size = rng.random() < 0.52
    width_scale = rng.uniform(0.84, 1.01) if near_full_size else rng.uniform(0.48, 0.80)
    height_scale = rng.uniform(0.92, 1.07) if near_full_size else rng.uniform(0.83, 1.03)
    squeezed, pos = _resize_at(
        mask, xy, width_scale, height_scale, dy=rng.uniform(-2.0, 2.0) * ss,
    )
    left, left_xy = glyphs[index - 1]
    right, right_xy = glyphs[index + 1]

    def clearance(neighbor):
        # Some writers run into the neighboring ink; limit the overlap for
        # narrow letters so the inserted letter remains identifiable.
        width = min(neighbor.width, squeezed.width)
        return rng.uniform(-0.27, -0.08 if near_full_size else 0.05) * width

    close_left = max(0, round(pos[0] - (left_xy[0] + left.width) - clearance(left)))
    close_right = max(0, round(right_xy[0] - (pos[0] + squeezed.width) - clearance(right)))
    return squeezed, pos, close_left, close_right


def _directional_fade(shape, anchor, direction, length):
    """Fade toward a direction from a freely placed midpoint in glyph coordinates."""
    y, x = np.ogrid[:shape[0], :shape[1]]
    distance = (x - anchor[0]) * direction[0] + (y - anchor[1]) * direction[1]
    if length == 0:
        return distance <= 0
    return np.clip(0.5 - distance / length, 0, 1)


def _stronger_impression(rng, mask, xy, font, char, stroke, ss):
    """Render a heavier, slightly misregistered impression in a padded tile."""
    weight = max(1, round(rng.uniform(0.65, 1.10) * ss))
    repair, _, _ = _glyph(font, char, stroke + weight)
    pad = 4 * ss
    tile = Image.new("L", (mask.width + 2 * pad, mask.height + 2 * pad))
    center = (pad + round((mask.width - repair.width) / 2), pad + round((mask.height - repair.height) / 2))
    repair, start = _resize_at(repair, center, rng.uniform(0.97, 1.055), rng.uniform(0.97, 1.07))
    tile.paste(repair, start)
    nudge = tuple(rng.uniform(-1.05, 1.05, size=2) * ss)
    tile = tile.rotate(rng.uniform(-3, 3), Image.Resampling.BICUBIC, translate=nudge)
    return tile, (xy[0] - pad, xy[1] - pad)


def _partial_reink(rng, tile):
    """Sample a fresh fade for one glyph after the pen is put down again."""
    ink = np.asarray(tile, dtype=np.float32)
    ink_y, ink_x = np.nonzero(ink >= 128)
    if not ink_x.size:
        raise ValueError("No ink to retouch")
    angle = rng.uniform(0, 2 * np.pi)
    direction = (np.cos(angle), np.sin(angle))
    point = int(rng.integers(len(ink_x)))
    # An abrupt stop in one fifth of passes and a uniform ramp up to half the
    # visible ink height in the rest gives a mean drop width of 20%.
    height = np.ptp(ink_y) + 1
    drop_width = 0.0 if rng.random() < 0.20 else height * rng.uniform(0.0, 0.50)
    fade = _directional_fade(ink.shape, (ink_x[point], ink_y[point]), direction, drop_width)
    return Image.fromarray(np.rint(ink * fade).astype(np.uint8))


def render_font_correction(
    rng, correction, visual_word, font, origin, stroke, original, ss, alternate_font=None, alternate_letters=(),
):
    """Render the planned repair. A future online-ink backend can consume the same plan."""
    indices = correction.visual_indices(len(visual_word))
    wrong = dict(zip(indices, reversed(correction.abandoned)))
    mode = correction.mode
    overwrite = mode in OVERWRITE_MODES
    output = Image.new("L", original.size)
    reference = Image.new("L", original.size)
    try:
        glyphs = []
        for i, char in enumerate(visual_word):
            mask, left, top = _glyph(font, char, stroke)
            advance = font.getlength(visual_word[:i + 1]) - font.getlength(char)
            xy = (round(origin[0] + advance + left), origin[1] + top)
            glyphs.append((mask, xy))
            _deposit(reference, mask, xy, 1)

        if mode == "squeezed_letter":
            squeezed, pos, close_left, close_right = _squeezed_layout(rng, glyphs, indices.start, ss)
        partial = mode in ("retouch", "reink_letters")
        if not partial and mode.startswith("reink_"):
            # A whole-word retry already stands out; keep its pen weight
            # moderate. For local retries, mix subtle and firmer passes.
            subtle = rng.random() < 0.25
            word_retry = mode == "reink_word"
            faint = rng.uniform(0.25, 0.46) if subtle or word_retry else rng.uniform(0.43, 0.67)
            weight = max(1, round(ss * (0.5 if word_retry or subtle else 0.82)))
            offset = (0.8 if word_retry or subtle else 1.35) * ss
        for i, (char, (mask, xy)) in enumerate(zip(visual_word, glyphs)):
            if mode == "squeezed_letter":
                if i in indices:
                    _deposit(output, squeezed, pos, 1)
                else:
                    shift = close_left if i < indices.start else -close_right
                    _deposit(output, mask, (xy[0] + shift, xy[1]), 1)
            elif i not in indices:
                _deposit(output, mask, xy, 1)
            elif partial:
                first_pass = 1.0 if mode == "retouch" else rng.uniform(0.55, 0.72)
                _deposit(output, mask, xy, first_pass)
                tile, pos = _stronger_impression(rng, mask, xy, font, char, stroke, ss)
                _deposit(output, _partial_reink(rng, tile), pos, rng.uniform(0.89, 1.0))
            elif overwrite:
                repair_face = alternate_font if len(visual_word) - 1 - i in alternate_letters else font
                repair, _, _ = _glyph(repair_face, char, stroke + max(1, ss // 2))
                repair = repair.resize(mask.size, Image.Resampling.BICUBIC)
                if i in wrong:
                    first, _, _ = _glyph(font, wrong[i], stroke)
                    first = first.resize(mask.size, Image.Resampling.BICUBIC)
                    first, pos = _resize_at(first, xy, rng.uniform(0.75, 1.10), rng.uniform(0.78, 1.08),
                                            dx=rng.uniform(-1.4, 1.4) * ss)
                else:
                    first = _short_stroke(rng, mask.size, max(1, ss))
                    pos = (xy[0] - round(rng.uniform(0, 1.5) * ss), xy[1])
                _deposit(output, first, pos, rng.uniform(0.35, 0.67))
                repair, pos = _resize_at(repair, xy, rng.uniform(1.02, 1.14), rng.uniform(1.02, 1.17),
                                         rng.uniform(-0.8, 0.8) * ss, rng.uniform(-0.9, 0.6) * ss)
                _deposit(output, repair, pos, 1)
            else:
                _deposit(output, mask, xy, faint)
                repair, _, _ = _glyph(font, char, stroke + weight)
                if word_retry:
                    repair = repair.resize(mask.size, Image.Resampling.BICUBIC)
                # Anchor on the original glyph center; rotate around the
                # repair's own center so a tall letter doesn't swing into its neighbor.
                repair = repair.rotate(rng.uniform(-2.5, 2.5), Image.Resampling.BICUBIC, expand=True)
                first_xy = (round(xy[0] + (mask.width - repair.width) / 2),
                            round(xy[1] + (mask.height - repair.height) / 2))
                repair, pos = _resize_at(
                    repair, first_xy, rng.uniform(0.98, 1.06), rng.uniform(0.98, 1.07),
                    rng.uniform(-offset, offset), rng.uniform(-offset, offset),
                )
                _deposit(output, repair, pos, rng.uniform(0.87, 1.0))
    except ValueError:
        return None
    # Reject fonts whose BASIC-layout positions can't be recovered reliably.
    before = np.asarray(original)
    reference_ink = np.asarray(reference) >= 128
    original_ink = before >= 128
    if (reference_ink ^ original_ink).sum() > 0.025 * original_ink.sum():
        return None
    if np.array_equal(before, np.asarray(output)):
        return None
    return output
