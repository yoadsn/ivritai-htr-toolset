"""Procedural handwriting-only Hebrew windows for the JEPA scaling experiment.

Glyphs are cached per writer, preserving their baseline offsets and descenders.
No Sinai text or imagery is used.  All sampling uses the caller's generator.
"""
import random
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from alignheb import control

HEIGHT, WIDTH = 96, 384
BASELINE, BODY_TOP = 71, 24
ALPHABET = "".join(sorted(control.LETTERS))


@lru_cache(maxsize=1)
def _splits():
    # Keep exactly the same selection and ordering as encoder.split_fonts().
    fonts = sorted(control.eligible_fonts(), key=lambda f: f["path"])
    random.Random(731).shuffle(fonts)
    return fonts[20:], fonts[:20]


@lru_cache(maxsize=None)
def _glyphs(font_id):
    font = control.load_font(font_id, 64)
    # Estimate the typical body height, rather than squeezing descenders or
    # tall letters into the body. This preserves their relative geometry.
    body_chars = "אבגדהוזחטיכלמנסעפצקרשת"
    heights = [-font.getbbox(c, anchor="ls")[1] for c in body_chars]
    scale = 47 / max(1, np.median(heights))
    boxes = [font.getbbox(c, anchor="ls") for c in ALPHABET]
    # Reserve room for unusually tall strokes and long final-letter tails.
    # Font bounding boxes may include substantial empty margins, so these are
    # soft safeguards rather than a tight crop of the visible glyph pixels.
    scale = min(scale, 78 / max(1, max(-b[1] for b in boxes)),
                30 / max(1, max(b[3] for b in boxes)))
    glyphs = {}
    for char in ALPHABET:
        left, top, right, bottom = font.getbbox(char, anchor="ls")
        image = Image.new("L", (max(1, right-left), max(1, bottom-top)))
        ImageDraw.Draw(image).text((-left, -top), char, font=font,
                                   anchor="ls", fill=255)
        size = (max(1, round(image.width * scale)),
                max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
        glyphs[char] = (np.asarray(image), round(left*scale),
                        round(top*scale), max(2, round(font.getlength(char)*scale)))
    return glyphs


class Synthetic:
    """Generate independent 96x384 float32 ink windows.

    ``writers`` contains font IDs; ``last_writers`` records the ID selected
    for each image in the most recent batch, including an empty batch.
    """
    def __init__(self, split):
        if split not in ("train", "heldout"):
            raise ValueError("split must be 'train' or 'heldout'")
        fonts = _splits()[0 if split == "train" else 1]
        self.writers = [f["id"] for f in fonts]
        if not self.writers:
            raise ValueError("no eligible handwriting writers available")
        self.last_writers = []

    def batch(self, n, rng):
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("batch size must be a nonnegative integer")
        result = np.empty((n, 1, HEIGHT, WIDTH), dtype=np.float32)
        selected = rng.integers(0, len(self.writers), size=n)
        self.last_writers = [self.writers[i] for i in selected]
        for i, writer in enumerate(self.last_writers):
            glyphs = _glyphs(writer)
            canvas = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
            x = int(rng.integers(-18, 4))
            baseline = BASELINE + int(rng.integers(-2, 3))
            # Independent random Hebrew words: no corpus or page text.
            while x < WIDTH:
                length = int(rng.integers(2, 8))
                chars = rng.integers(0, len(ALPHABET), size=length)
                for index in chars:
                    pixels, dx, dy, advance = glyphs[ALPHABET[index]]
                    y = baseline + dy + int(rng.integers(-1, 2))
                    gx = x + dx
                    y0, y1 = max(0, y), min(HEIGHT, y + pixels.shape[0])
                    x0, x1 = max(0, gx), min(WIDTH, gx + pixels.shape[1])
                    if y0 < y1 and x0 < x1:
                        region = canvas[y0:y1, x0:x1]
                        np.maximum(region, pixels[y0-y:y1-y, x0-gx:x1-gx], out=region)
                    x += max(2, advance + int(rng.integers(-2, 3)))
                x += int(rng.integers(6, 20))
            image = Image.fromarray(canvas)
            if rng.random() < .35:
                shear = float(rng.uniform(-.07, .07))
                image = image.transform(image.size, Image.Transform.AFFINE,
                                        (1, shear, -baseline * shear, 0, 1, 0),
                                        Image.Resampling.BILINEAR)
            if rng.random() < .18:
                image = image.filter(ImageFilter.MaxFilter(3))
            if rng.random() < .18:
                image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(.2, .55))))
            canvas = np.asarray(image, dtype=np.float32) * (float(rng.uniform(.70, 1.0)) / 255)
            if rng.random() < .18:
                row = int(rng.integers(73, 83))
                canvas[row, :] = np.maximum(canvas[row, :], float(rng.uniform(.025, .10)))
            result[i, 0] = canvas
        return result
