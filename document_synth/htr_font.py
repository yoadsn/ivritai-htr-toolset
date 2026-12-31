"""Character-level font fallback for Pillow BASIC Hebrew handwriting."""

from itertools import groupby
import math


def glyph_issue(font, cmap, blacklist, char):
    glyph = cmap.get(ord(char))
    if not glyph or glyph == ".notdef":
        return "missing"
    if char in blacklist:
        return "blacklisted"
    try:
        if font.getmask(char).getbbox() is None:
            return "blank"
    except (OSError, ValueError) as exc:
        return f"render error: {exc}"
    return None


class HtrFont:
    """Measure and draw the same runs, with donor glyphs aligned by baseline."""

    def __init__(self, primary, donors):
        self.primary = primary
        self.donors = donors
        self.size = primary.size
        self.ascent = primary.getmetrics()[0]

    def _runs(self, text):
        x = 0
        for face, chars in groupby(text, key=lambda ch: self.donors.get(ch, self.primary)):
            run = "".join(chars)
            yield face, run, x, self.ascent - face.getmetrics()[0]
            x += face.getlength(run)

    def getbbox(self, text, *, stroke_width=0):
        if not self.donors.keys() & set(text):
            return self.primary.getbbox(text, stroke_width=stroke_width)
        boxes = []
        for face, run, x, y in self._runs(text):
            left, top, right, bottom = face.getbbox(run, stroke_width=stroke_width)
            boxes.append((math.floor(left + x), top + y, math.ceil(right + x), bottom + y))
        return (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))

    def getlength(self, text):
        if not self.donors.keys() & set(text):
            return self.primary.getlength(text)
        return sum(face.getlength(run) for face, run, _, _ in self._runs(text))

    def draw(self, draw, xy, text, *, fill, stroke_width):
        if not self.donors.keys() & set(text):
            draw.text(xy, text, font=self.primary, fill=fill, stroke_width=stroke_width)
            return
        for face, run, x, y in self._runs(text):
            draw.text((xy[0] + x, xy[1] + y), run, font=face, fill=fill, stroke_width=stroke_width)


def draw_htr_text(draw, xy, text, font, *, fill=255, stroke_width=0):
    if isinstance(font, HtrFont):
        font.draw(draw, xy, text, fill=fill, stroke_width=stroke_width)
    else:
        draw.text(xy, text, font=font, fill=fill, stroke_width=stroke_width)
