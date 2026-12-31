"""Measured Hebrew HTR cutout clipping, with per-glyph ink guards."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, maximum_filter

from document_synth.htr_font import draw_htr_text


DEFAULT_OVERCROP_RATE = 0.05
OVERCROP_MODES = ("mixed", "top", "bottom", "vertical", "left", "right")
_POINTS_PER_GLYPH = 48


def word_ink_points(font, text, origin, word_image, stroke, angle, position, ss):
    """Trace real ink inside each BASIC-layout glyph, in page-render coordinates."""
    union = np.zeros((word_image.height, word_image.width), dtype=bool)
    glyphs = []
    for index, letter in enumerate(text):
        advance = font.getlength(text[:index + 1]) - font.getlength(letter)
        tile = Image.new("L", word_image.size)
        draw_htr_text(
            ImageDraw.Draw(tile), (origin[0] + advance, origin[1]), letter, font, stroke_width=stroke,
        )
        ink = np.asarray(tile) >= 128
        union |= ink
        y, x = np.nonzero(ink)
        if not x.size:
            return None
        sample = ((np.arange(_POINTS_PER_GLYPH) + 0.5) * x.size / _POINTS_PER_GLYPH).astype(int)
        glyphs.append(np.column_stack([x[sample], y[sample]]))
    if not np.array_equal(union, np.asarray(word_image) >= 128):
        return None
    points = np.asarray(glyphs, dtype=np.float32)
    if abs(angle) > 0.4:
        center = np.asarray(word_image.size, dtype=np.float32) / 2 - 0.5
        cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        points = (points - center) @ np.array([[cos, -sin], [sin, cos]], dtype=np.float32) + center
    return (points + position + 0.5) / ss - 0.5


def measure_overcrop(alpha, glyphs, font_px, rng, mode):
    """Choose a safe rectangular inset in pre-resize cutout coordinates."""
    ink = alpha >= 0.20
    y, x = np.nonzero(ink)
    if not x.size:
        return None
    x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
    width, height = x1 - x0, y1 - y0
    if width < 48 or height < 16:
        return None
    total_ink = float(alpha.sum())
    h, w = alpha.shape
    gx, gy = np.moveaxis(np.round(glyphs).astype(int), -1, 0)
    if np.any((gx < 0) | (gx >= w) | (gy < 0) | (gy >= h)):
        return None
    supported = alpha[gy, gx] >= 0.12
    if np.any(supported.sum(axis=1) < _POINTS_PER_GLYPH / 2):
        return None

    # Do not combine a side cut with a vertical cut. A reviewed corner crop
    # passed the line-wide gate and still lost too much signal from one glyph.
    attempts = [mode]
    if mode == "mixed":
        first = str(rng.choice(OVERCROP_MODES[1:], p=[0.26, 0.26, 0.22, 0.13, 0.13]))
        attempts = [first, *rng.permutation([m for m in OVERCROP_MODES[1:] if m != first]).tolist()]
    for family in attempts:
        trim = np.zeros(4)
        if family == "top":
            trim[1] = height * rng.uniform(0.09, 0.30)
        elif family == "bottom":
            trim[3] = height * rng.uniform(0.08, 0.32)
        elif family == "vertical":
            trim[[1, 3]] = height * rng.uniform([0.09, 0.08], [0.26, 0.22])
        else:
            trim[0 if family == "left" else 2] = min(width * 0.05, font_px * 0.85) * rng.uniform(0.25, 1.0)
        side = family in ("left", "right")
        for scale in (1.0, 0.8, 0.6, 0.4, 0.25):
            inset = np.round(trim * scale).astype(int)
            if not inset.any():
                break
            left = x0 + inset[0] if inset[0] else 0
            top = y0 + inset[1] if inset[1] else 0
            right = x1 - inset[2] if inset[2] else w
            bottom = y1 - inset[3] if inset[3] else h
            if right - left < 48 or bottom - top < 16 or inset[1] / height > 0.30:
                continue
            keep = (gx >= left) & (gx < right) & (gy >= top) & (gy < bottom)
            min_glyph = float(np.min(np.sum(keep & supported, axis=1) / supported.sum(axis=1)))
            if min_glyph < (0.65 if side else 0.34):
                continue
            retained = min(1.0, float(alpha[top:bottom, left:right].sum()) / total_ink)
            if retained < 0.72 or retained >= 0.998:
                continue
            distance = distance_transform_edt(ink)
            ridges = distance[(distance > 0) & (distance == maximum_filter(distance, size=3))]
            return tuple(map(int, (left, top, right, bottom))), {
                "mode": family,
                "inset_px": inset.tolist(),
                "inset_fraction": (inset / [width, height, width, height]).tolist(),
                "ink_width_px": int(width),
                "ink_height_px": int(height),
                "stroke_width_px": float(2 * np.median(ridges) - 1),
                "retained_ink_fraction": retained,
                "min_glyph_ink_fraction": min_glyph,
            }
    return None
