"""More varied handwriting-only Hebrew windows, with per-image diagnostics.

Uses the scale experiment's writer partition and cached handwriting glyphs.
All randomness comes from the supplied NumPy generator.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from alignheb.jepa_scale_data import (
    ALPHABET, BASELINE, HEIGHT, WIDTH, Synthetic, _glyphs,
)


def _composite(canvas, pixels, x, y):
    """Max-composite a clipped glyph and report visible ink intersection."""
    y0, y1 = max(0, y), min(canvas.shape[0], y + pixels.shape[0])
    x0, x1 = max(0, x), min(canvas.shape[1], x + pixels.shape[1])
    if y0 >= y1 or x0 >= x1:
        return False
    region = canvas[y0:y1, x0:x1]
    glyph = pixels[y0-y:y1-y, x0-x:x1-x]
    overlap = bool(np.any((region > 32) & (glyph > 32)))
    np.maximum(region, glyph, out=region)
    return overlap


class StrongSynthetic(Synthetic):
    """Synthetic-compatible generator; ``last_flags`` describes each image."""

    def __init__(self, split):
        super().__init__(split)
        self.last_flags = []

    def batch(self, n, rng):
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("batch size must be a nonnegative integer")
        result = np.empty((n, 1, HEIGHT, WIDTH), dtype=np.float32)
        selected = rng.integers(0, len(self.writers), size=n)
        self.last_writers = [self.writers[i] for i in selected]
        self.last_flags = []
        for i, writer in enumerate(self.last_writers):
            glyphs = _glyphs(writer)
            canvas = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
            clean = bool(rng.random() < .16)
            crowded = not clean and rng.random() < .35
            jitter = 1 if clean else int(rng.integers(1, 5))
            baseline = BASELINE + int(rng.integers(-2 if clean else -7, 3 if clean else 8))
            x = int(rng.integers(-18, 4))
            overlap = False
            while x < WIDTH:
                for index in rng.integers(0, len(ALPHABET), size=int(rng.integers(2, 8))):
                    pixels, dx, dy, advance = glyphs[ALPHABET[index]]
                    y = baseline + dy + int(rng.integers(-jitter, jitter + 1))
                    gx = x + dx
                    overlap |= _composite(canvas, pixels, gx, y)
                    spacing = int(rng.integers(-2, 3))
                    if crowded and rng.random() < .45:
                        spacing -= int(rng.integers(3, 10))
                    x += max(2, advance + spacing)
                x += int(rng.integers(3 if crowded else 6, 20))
            image = Image.fromarray(canvas)
            slant = not clean and rng.random() < .55
            if slant:
                shear = float(rng.uniform(-.17, .17))
                image = image.transform(image.size, Image.Transform.AFFINE,
                                        (1, shear, -baseline * shear, 0, 1, 0),
                                        Image.Resampling.BILINEAR)
            thick = not clean and rng.random() < .17
            if thick:
                image = image.filter(ImageFilter.MaxFilter(3))
            blur = not clean and rng.random() < .25
            if blur:
                image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(.2, .8))))
            strike = not clean and rng.random() < .22
            strike_style = None
            if strike:
                draw = ImageDraw.Draw(image)
                strike_style = str(rng.choice(["single", "double", "scribble"]))
                start = int(rng.integers(0, WIDTH - 35))
                end = min(WIDTH - 1, start + int(rng.integers(35, 145)))
                mid = baseline - int(rng.integers(12, 31))
                width = int(rng.integers(1, 4))
                color = int(rng.integers(130, 256))
                if strike_style == "scribble":
                    points = [(start, mid)]
                    for xx in range(start + 8, end, 8):
                        points.append((xx, mid + int(rng.integers(-9, 10))))
                    points.append((end, mid + int(rng.integers(-5, 6))))
                    draw.line(points, fill=color, width=width, joint="curve")
                else:
                    slope = int(rng.integers(-7, 8))
                    draw.line([(start, mid), (end, mid + slope)], fill=color, width=width)
                    if strike_style == "double":
                        offset = int(rng.integers(3, 7))
                        draw.line([(start, mid + offset), (end, mid + slope + offset)],
                                  fill=color, width=width)
            ink = np.asarray(image, dtype=np.float32) * (float(rng.uniform(.7, 1.0)) / 255)
            ruling = not clean and rng.random() < .3
            if ruling:
                row = int(np.clip(baseline + rng.integers(3, 13), 0, HEIGHT - 1))
                ink[row, :] = np.maximum(ink[row, :], float(rng.uniform(.025, .13)))
            noise = not clean and rng.random() < .3
            if noise:
                # Subtle paper/background variation, independent of glyph color.
                ink += rng.normal(0, float(rng.uniform(.003, .025)), ink.shape).astype(np.float32)
            result[i, 0] = np.clip(ink, 0, 1)
            self.last_flags.append(dict(clean=clean, crowded=bool(crowded), overlap=overlap,
                                        strikeover=strike, strike_style=strike_style,
                                        slant=slant, thick=thick, blur=blur,
                                        ruling=ruling, noise=noise, jitter=jitter))
        return result
