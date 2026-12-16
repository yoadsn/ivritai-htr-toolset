"""Pure-Python 2D mathematical layout & pen-stroke renderer for InkSep synthesis.

Renders two complementary math document styles onto a grayscale ink alpha canvas:
1. Handwritten math notebooks (English & Israeli Hebrew+Math lecture notes):
   student handwriting fonts + genuine hand-wobbled pen strokes for fraction bars,
   radicals, integrals, summations, stretched delimiters, matrices, arrows, boxed
   answers, and occasional marginal function graphs / geometric sketches.
2. Old typeset / scanned mathematics proofs (LaTeX / AMS / classic textbook style):
   STIX Two / EB Garamond serif prose + italic variables + stacked fractions +
   tall delimiters + right-aligned equation numbers + QED marks.

All layout math is box-based around a shared vertical math axis and runs in
~5-15 ms per patch using only Pillow + NumPy (thread-safe, zero TeX binaries).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

MATH_FONT_DIR = Path(__file__).resolve().parent / "fonts" / "math"


@lru_cache(maxsize=4)
def _math_font_manifest() -> tuple[dict[str, Any], ...]:
    mp = MATH_FONT_DIR / "manifest.json"
    if not mp.is_file():
        return ()
    raw = json.loads(mp.read_text(encoding="utf-8"))
    out = []
    for item in raw:
        fp = MATH_FONT_DIR / item["file"]
        if fp.is_file():
            entry = dict(item)
            entry["path"] = str(fp)
            out.append(entry)
    return tuple(out)


@lru_cache(maxsize=256)
def _load_font(path_or_bytes: str | bytes, px: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    px = max(8, int(round(px)))
    if isinstance(path_or_bytes, bytes):
        f = ImageFont.truetype(io.BytesIO(path_or_bytes), px)
    else:
        f = ImageFont.truetype(path_or_bytes, px)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def _hebrew_visual(text: str) -> str:
    """Convert logical Hebrew string (with optional ASCII/digits/parens) to LTR visual order for Pillow."""
    trans = str.maketrans("()", ")(")
    vis = []
    for tok in reversed(text.split(" ")):
        if not tok:
            continue
        if tok.isdigit() or all(ord(c) < 128 for c in tok):
            vis.append(tok)
        else:
            vis.append(tok.translate(trans)[::-1])
    return " ".join(vis)


@lru_cache(maxsize=512)
def _font_supports_char(path: str, ch: str) -> bool:
    """Verify a font renders a distinct non-empty glyph (not .notdef tofu) for ch."""
    if not ch or ch.isspace():
        return True
    try:
        f = _load_font(path, 24)
        def _r(c: str) -> np.ndarray:
            im = Image.new("L", (40, 40), 0)
            ImageDraw.Draw(im).text((6, 6), c, font=f, fill=255)
            return np.asarray(im)
        arr = _r(ch)
        if float(np.mean(arr > 25)) < 0.0025:
            return False
        nd = _r("\u0378")
        return not np.array_equal(arr, nd)
    except Exception:
        return False


def _wobbly_pts(
    rng: np.random.Generator,
    p0: tuple[float, float],
    p1: tuple[float, float],
    wobble: float,
    n_seg: int = 8,
    bow: float = 0.0,
) -> list[tuple[float, float]]:
    """Generate a subtly organic pen trajectory between two endpoints."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return [p0, p1]
    nx, ny = -dy / dist, dx / dist
    n = max(2, n_seg)
    pts: list[tuple[float, float]] = []
    # Smooth low-frequency hand bow + subtle high-frequency tremor
    phase = float(rng.uniform(0.0, math.pi))
    for i in range(n + 1):
        t = i / float(n)
        env = math.sin(math.pi * t)
        offset = bow * env + wobble * (0.65 * math.sin(math.pi * 2.0 * t + phase) * env + float(rng.uniform(-0.35, 0.35)) * env)
        pts.append((x0 + dx * t + nx * offset, y0 + dy * t + ny * offset))
    return pts


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 20,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def _draw_stroke(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    width: float,
    rng: np.random.Generator | None = None,
    hand: bool = True,
) -> None:
    """Draw a rounded-cap pen polyline with optional slight width/pressure variation."""
    if len(pts) < 2:
        return
    w = max(1, int(round(width)))
    if not hand or len(pts) <= 3 or w <= 2 or rng is None:
        draw.line(pts, fill=255, width=w, joint="curve")
        r = max(0.5, w * 0.45)
        for px, py in (pts[0], pts[-1]):
            draw.ellipse([px - r, py - r, px + r, py + r], fill=255)
        return
    # Subtle pressure taper at endpoints for realistic ballpoint/fountain look
    n = len(pts) - 1
    for i in range(n):
        t = (i + 0.5) / n
        taper = 0.78 + 0.28 * math.sin(math.pi * t)
        wi = max(1, int(round(width * taper)))
        draw.line([pts[i], pts[i + 1]], fill=255, width=wi)
        ri = max(0.5, wi * 0.45)
        px, py = pts[i]
        draw.ellipse([px - ri, py - ri, px + ri, py + ri], fill=255)
    rl = max(0.5, width * 0.38)
    draw.ellipse([pts[-1][0] - rl, pts[-1][1] - rl, pts[-1][0] + rl, pts[-1][1] + rl], fill=255)


# ---------------------------------------------------------------------------
# Recursive 2D Math AST + Box Layout Engine
# ---------------------------------------------------------------------------


@dataclass
class RenderStyle:
    hand: bool
    ss: int
    base_px: float
    stroke_w: float
    text_font_path: str
    italic_font_path: str
    bold_font_path: str
    greek_font_path: str
    math_font_path: str
    hebrew_font_bytes: bytes | None = None
    hebrew_font_label: str = ""
    hebrew_char_blacklist: frozenset[str] = frozenset()
    hand_jitter: float = 1.0


@dataclass
class Box:
    w: float
    ascent: float   # distance above math axis
    descent: float  # distance below math axis
    draw_fn: Any = None  # callable(draw, x, axis_y, rng)

    @property
    def h(self) -> float:
        return self.ascent + self.descent


class MNode:
    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        raise NotImplementedError


@dataclass
class Tok(MNode):
    text: str
    kind: str = "var"  # "var", "num", "op", "func", "text"

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        px = max(7.0, style.base_px * scale)
        px_i = int(round(px))
        txt = self.text

        # Choose per-character font cleanly so zero tofu boxes ever appear
        def pick_font_path(ch: str) -> str:
            if style.hand:
                if _font_supports_char(style.text_font_path, ch):
                    return style.text_font_path
                if _font_supports_char(style.greek_font_path, ch):
                    return style.greek_font_path
                return style.math_font_path
            else:
                if self.kind == "var" and ch.isascii() and ch.isalpha():
                    if _font_supports_char(style.italic_font_path, ch):
                        return style.italic_font_path
                if self.kind in ("num", "func", "text") and ch.isascii():
                    if _font_supports_char(style.text_font_path, ch):
                        return style.text_font_path
                if _font_supports_char(style.math_font_path, ch):
                    return style.math_font_path
                if _font_supports_char(style.italic_font_path, ch):
                    return style.italic_font_path
                return style.text_font_path

        # Measure runs grouped by font path
        runs: list[tuple[str, str]] = []
        for ch in txt:
            fp = pick_font_path(ch)
            if runs and runs[-1][0] == fp:
                runs[-1] = (fp, runs[-1][1] + ch)
            else:
                runs.append((fp, ch))

        # Measure combined bounding box using reference 'x' height for consistent math axis
        ref_font = _load_font(style.text_font_path, px_i)
        rbb = ref_font.getbbox("x0") or (0, 0, px_i, int(px_i * 0.7))
        ref_mid_from_top = 0.5 * (rbb[1] + rbb[3])

        x_cur = 0.0
        min_top = -px * 0.35
        max_bot = px * 0.35
        placed: list[tuple[ImageFont.FreeTypeFont, str, float, float]] = []
        for fp, sub in runs:
            f = _load_font(fp, px_i)
            # Match vertical height when falling back to another font
            bb = f.getbbox(sub)
            adv = float(f.getlength(sub)) if hasattr(f, "getlength") else float((bb[2] - bb[0]) if bb else px * 0.5)
            if bb is None:
                x_cur += adv
                continue
            y_off = -ref_mid_from_top
            if fp != style.text_font_path:
                # Align glyph vertical center to math axis cleanly
                ch_mid = 0.5 * (bb[1] + bb[3])
                if sub in ("=", "+", "−", "-", "±", "×", "·", "≤", "≥", "≠", "≈", "≡", "∈", "∉", "⊂", "→", "⇒", "⇔", "↦", "∞"):
                    y_off = -ch_mid
            top = y_off + bb[1]
            bot = y_off + bb[3]
            min_top = min(min_top, top)
            max_bot = max(max_bot, bot)
            placed.append((f, sub, x_cur, y_off))
            x_cur += max(adv, float(bb[2] - bb[0]) * 0.85)

        pad_lr = px * (0.16 if self.kind == "op" else 0.04)
        w = max(px * 0.25, x_cur + 2 * pad_lr)
        ascent = max(px * 0.32, -min_top + px * 0.06)
        descent = max(px * 0.24, max_bot + px * 0.06)
        dy_jit = float(rng.uniform(-0.045, 0.045) * px * style.hand_jitter) if style.hand else 0.0

        def _draw(draw: ImageDraw.ImageDraw, x: float, axis_y: float, _rng: np.random.Generator) -> None:
            for f, sub, rx, y_off in placed:
                draw.text((x + pad_lr + rx, axis_y + y_off + dy_jit), sub, font=f, fill=255)

        return Box(w=w, ascent=ascent, descent=descent, draw_fn=_draw)


@dataclass
class Row(MNode):
    items: list[MNode]
    gap: float = 0.06

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        boxes = [it.layout(style, scale, rng) for it in self.items]
        if not boxes:
            return Box(0.0, 1.0, 1.0, lambda d, x, y, r: None)
        g = style.base_px * scale * self.gap
        total_w = sum(b.w for b in boxes) + g * max(0, len(boxes) - 1)
        asc = max(b.ascent for b in boxes)
        desc = max(b.descent for b in boxes)

        def _draw(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            cx = x
            for b in boxes:
                b.draw_fn(draw, cx, axis_y, r)
                cx += b.w + g

        return Box(w=total_w, ascent=asc, descent=desc, draw_fn=_draw)


@dataclass
class Frac(MNode):
    num: MNode
    den: MNode

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        sub_s = max(0.56, scale * 0.78)
        nb = self.num.layout(style, sub_s, rng)
        db = self.den.layout(style, sub_s, rng)
        pad_x = style.base_px * scale * (0.20 if style.hand else 0.14)
        bar_w = max(nb.w, db.w) + 2 * pad_x
        gap_y = style.base_px * scale * (0.14 if style.hand else 0.11)
        bar_th = max(1.2, style.stroke_w * (0.85 if style.hand else 0.52) * max(0.75, scale))
        asc = gap_y + nb.h + bar_th * 0.5
        desc = gap_y + db.h + bar_th * 0.5
        tilt = float(rng.uniform(-0.022, 0.022) * style.hand_jitter) if style.hand else 0.0
        bow = float(rng.uniform(-0.035, 0.035) * style.base_px * scale * style.hand_jitter) if style.hand else 0.0
        wob = style.stroke_w * 0.35 * style.hand_jitter if style.hand else 0.0
        num_dx = float(rng.uniform(-0.06, 0.06) * style.base_px * scale * style.hand_jitter) if style.hand else 0.0
        den_dx = float(rng.uniform(-0.06, 0.06) * style.base_px * scale * style.hand_jitter) if style.hand else 0.0

        def _draw(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            nx = x + 0.5 * (bar_w - nb.w) + num_dx
            ny = axis_y - gap_y - nb.descent
            nb.draw_fn(draw, nx, ny, r)
            dx = x + 0.5 * (bar_w - db.w) + den_dx
            dy = axis_y + gap_y + db.ascent
            db.draw_fn(draw, dx, dy, r)
            p0 = (x + pad_x * 0.25, axis_y - tilt * bar_w * 0.5)
            p1 = (x + bar_w - pad_x * 0.25, axis_y + tilt * bar_w * 0.5)
            if style.hand:
                pts = _wobbly_pts(r, p0, p1, wobble=wob, n_seg=9, bow=bow)
                _draw_stroke(draw, pts, bar_th, r, hand=True)
            else:
                draw.line([p0, p1], fill=255, width=max(1, int(round(bar_th))))

        return Box(w=bar_w, ascent=asc, descent=desc, draw_fn=_draw)


@dataclass
class SubSup(MNode):
    base: MNode
    sub: MNode | None = None
    sup: MNode | None = None

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        bb = self.base.layout(style, scale, rng)
        ss_scale = max(0.46, scale * 0.62)
        sb = self.sub.layout(style, ss_scale, rng) if self.sub is not None else None
        pb = self.sup.layout(style, ss_scale, rng) if self.sup is not None else None
        gap_x = style.base_px * scale * 0.03
        script_w = max(sb.w if sb else 0.0, pb.w if pb else 0.0)
        w = bb.w + (gap_x + script_w if script_w > 0 else 0.0)

        sup_shift = bb.ascent * 0.56 + (pb.descent * 0.65 if pb else 0.0)
        sub_shift = bb.descent * 0.58 + (sb.ascent * 0.65 if sb else 0.0)
        asc = max(bb.ascent, (sup_shift + pb.ascent) if pb else 0.0)
        desc = max(bb.descent, (sub_shift + sb.descent) if sb else 0.0)

        def _draw(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            bb.draw_fn(draw, x, axis_y, r)
            sx = x + bb.w + gap_x
            if pb is not None:
                pb.draw_fn(draw, sx, axis_y - sup_shift, r)
            if sb is not None:
                sb.draw_fn(draw, sx, axis_y + sub_shift, r)

        return Box(w=w, ascent=asc, descent=desc, draw_fn=_draw)


@dataclass
class Sqrt(MNode):
    inner: MNode

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        ib = self.inner.layout(style, scale, rng)
        px = style.base_px * scale
        sw = max(1.2, style.stroke_w * (0.88 if style.hand else 0.60) * max(0.75, scale))
        hook_w = px * 0.62
        top_pad = px * (0.16 if style.hand else 0.12)
        right_pad = px * 0.14
        asc = ib.ascent + top_pad + sw
        desc = max(ib.descent, px * 0.25)
        w = hook_w + ib.w + right_pad
        wob = style.stroke_w * 0.30 * style.hand_jitter if style.hand else 0.0
        down_tick = bool(style.hand and rng.random() < 0.35)

        def _draw(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            ib.draw_fn(draw, x + hook_w, axis_y, r)
            top_y = axis_y - ib.ascent - top_pad
            bot_y = axis_y + ib.descent * 0.85
            mid_y = axis_y + ib.descent * 0.10
            p_start = (x + hook_w * 0.05, mid_y + px * 0.06)
            p_kink = (x + hook_w * 0.24, mid_y - px * 0.04)
            p_bot = (x + hook_w * 0.48, bot_y)
            p_top = (x + hook_w * 0.90, top_y)
            p_end = (x + w - right_pad * 0.25, top_y + (float(rng.uniform(-0.04, 0.04)) * px if style.hand else 0.0))
            if style.hand:
                pts = (
                    _wobbly_pts(r, p_start, p_kink, wob * 0.4, 3)
                    + _wobbly_pts(r, p_kink, p_bot, wob * 0.5, 4)[1:]
                    + _wobbly_pts(r, p_bot, p_top, wob * 0.7, 6)[1:]
                    + _wobbly_pts(r, p_top, p_end, wob * 0.8, 8, bow=float(rng.uniform(-0.03, 0.03) * px))[1:]
                )
                if down_tick:
                    pts += _wobbly_pts(r, p_end, (p_end[0] + px * 0.02, p_end[1] + px * 0.18), wob * 0.3, 3)[1:]
                _draw_stroke(draw, pts, sw, r, hand=True)
            else:
                draw.line([p_start, p_kink], fill=255, width=max(1, int(round(sw * 0.85))))
                draw.line([p_kink, p_bot], fill=255, width=max(1, int(round(sw * 1.45))))
                draw.line([p_bot, p_top, p_end], fill=255, width=max(1, int(round(sw * 0.85))))

        return Box(w=w, ascent=asc, descent=desc, draw_fn=_draw)


@dataclass
class Delim(MNode):
    inner: MNode
    left: str = "("
    right: str = ")"

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        ib = self.inner.layout(style, scale, rng)
        px = style.base_px * scale
        sw = max(1.2, style.stroke_w * (0.88 if style.hand else 0.62) * max(0.75, scale))
        pad_y = px * 0.10
        asc = max(ib.ascent + pad_y, px * 0.55)
        desc = max(ib.descent + pad_y, px * 0.42)
        h_tot = asc + desc
        dw_l = (px * 0.36 if self.left in ("(", "{") else px * 0.30) if self.left else 0.0
        dw_r = (px * 0.36 if self.right in (")", "}") else px * 0.30) if self.right else 0.0
        w = dw_l + ib.w + dw_r
        wob = style.stroke_w * 0.28 * style.hand_jitter if style.hand else 0.0

        def _draw_delim(draw: ImageDraw.ImageDraw, ch: str, x0: float, dw: float, y_top: float, y_bot: float, r: np.random.Generator) -> None:
            if not ch:
                return
            xm = x0 + dw * 0.5
            ym = 0.5 * (y_top + y_bot)
            if ch == "(":
                pts = _cubic_bezier((x0 + dw * 0.82, y_top), (x0 + dw * 0.16, y_top + h_tot * 0.25), (x0 + dw * 0.16, y_bot - h_tot * 0.25), (x0 + dw * 0.82, y_bot), 18)
                _draw_stroke(draw, pts, sw, r, hand=style.hand)
            elif ch == ")":
                pts = _cubic_bezier((x0 + dw * 0.18, y_top), (x0 + dw * 0.84, y_top + h_tot * 0.25), (x0 + dw * 0.84, y_bot - h_tot * 0.25), (x0 + dw * 0.18, y_bot), 18)
                _draw_stroke(draw, pts, sw, r, hand=style.hand)
            elif ch == "[":
                pts = (
                    _wobbly_pts(r, (x0 + dw * 0.82, y_top), (x0 + dw * 0.28, y_top), wob * 0.4, 3)
                    + _wobbly_pts(r, (x0 + dw * 0.28, y_top), (x0 + dw * 0.28, y_bot), wob * 0.7, 7)[1:]
                    + _wobbly_pts(r, (x0 + dw * 0.28, y_bot), (x0 + dw * 0.82, y_bot), wob * 0.4, 3)[1:]
                )
                _draw_stroke(draw, pts, sw, r, hand=style.hand)
            elif ch == "]":
                pts = (
                    _wobbly_pts(r, (x0 + dw * 0.18, y_top), (x0 + dw * 0.72, y_top), wob * 0.4, 3)
                    + _wobbly_pts(r, (x0 + dw * 0.72, y_top), (x0 + dw * 0.72, y_bot), wob * 0.7, 7)[1:]
                    + _wobbly_pts(r, (x0 + dw * 0.72, y_bot), (x0 + dw * 0.18, y_bot), wob * 0.4, 3)[1:]
                )
                _draw_stroke(draw, pts, sw, r, hand=style.hand)
            elif ch == "{":
                top_half = _cubic_bezier((x0 + dw * 0.82, y_top), (x0 + dw * 0.36, y_top), (x0 + dw * 0.56, ym), (x0 + dw * 0.16, ym), 12)
                bot_half = _cubic_bezier((x0 + dw * 0.16, ym), (x0 + dw * 0.56, ym), (x0 + dw * 0.36, y_bot), (x0 + dw * 0.82, y_bot), 12)
                _draw_stroke(draw, top_half + bot_half[1:], sw, r, hand=style.hand)
            elif ch == "}":
                top_half = _cubic_bezier((x0 + dw * 0.18, y_top), (x0 + dw * 0.64, y_top), (x0 + dw * 0.44, ym), (x0 + dw * 0.84, ym), 12)
                bot_half = _cubic_bezier((x0 + dw * 0.84, ym), (x0 + dw * 0.44, ym), (x0 + dw * 0.64, y_bot), (x0 + dw * 0.18, y_bot), 12)
                _draw_stroke(draw, top_half + bot_half[1:], sw, r, hand=style.hand)
            elif ch == "|":
                pts = _wobbly_pts(r, (xm, y_top), (xm, y_bot), wob * 0.6, 7)
                _draw_stroke(draw, pts, sw, r, hand=style.hand)
            elif ch == "‖":
                dx = max(sw * 1.4, dw * 0.22)
                _draw_stroke(draw, _wobbly_pts(r, (xm - dx * 0.5, y_top), (xm - dx * 0.5, y_bot), wob * 0.5, 7), sw * 0.9, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (xm + dx * 0.5, y_top), (xm + dx * 0.5, y_bot), wob * 0.5, 7), sw * 0.9, r, hand=style.hand)
            elif ch == "⟨":
                pts = _wobbly_pts(r, (x0 + dw * 0.82, y_top), (x0 + dw * 0.22, ym), wob * 0.5, 5) + _wobbly_pts(r, (x0 + dw * 0.22, ym), (x0 + dw * 0.82, y_bot), wob * 0.5, 5)[1:]
                _draw_stroke(draw, pts, sw, r, hand=style.hand)
            elif ch == "⟩":
                pts = _wobbly_pts(r, (x0 + dw * 0.18, y_top), (x0 + dw * 0.78, ym), wob * 0.5, 5) + _wobbly_pts(r, (x0 + dw * 0.78, ym), (x0 + dw * 0.18, y_bot), wob * 0.5, 5)[1:]
                _draw_stroke(draw, pts, sw, r, hand=style.hand)

        def _draw(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            y_top = axis_y - asc + sw * 0.4
            y_bot = axis_y + desc - sw * 0.4
            _draw_delim(draw, self.left, x, dw_l, y_top, y_bot, r)
            ib.draw_fn(draw, x + dw_l, axis_y, r)
            _draw_delim(draw, self.right, x + dw_l + ib.w, dw_r, y_top, y_bot, r)

        return Box(w=w, ascent=asc, descent=desc, draw_fn=_draw)


@dataclass
class BigOp(MNode):
    kind: str  # "int", "sum", "prod", "lim"
    lower: MNode | None = None
    upper: MNode | None = None

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        px = style.base_px * scale
        sw = max(1.3, style.stroke_w * (0.95 if style.hand else 0.72) * max(0.75, scale))
        lim_s = max(0.46, scale * 0.58)
        lb = self.lower.layout(style, lim_s, rng) if self.lower is not None else None
        ub = self.upper.layout(style, lim_s, rng) if self.upper is not None else None
        wob = style.stroke_w * 0.35 * style.hand_jitter if style.hand else 0.0

        if self.kind == "int":
            op_h = px * 2.15
            op_w = px * 0.82
            lim_w = max(lb.w if lb else 0.0, ub.w if ub else 0.0)
            w = op_w + (px * 0.22 + lim_w if lim_w > 0 else 0.0)
            asc = op_h * 0.52 + (ub.ascent * 0.55 if ub else 0.0)
            desc = op_h * 0.48 + (lb.descent * 0.50 if lb else 0.0)

            def _draw_int(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
                yt = axis_y - op_h * 0.48
                yb = axis_y + op_h * 0.48
                # Sweeping hand-drawn / calligraphic integral S-curve
                p_top_curl = (x + op_w * 0.86, yt + op_h * 0.07)
                p_mid = (x + op_w * 0.48, axis_y)
                p_bot_curl = (x + op_w * 0.10, yb - op_h * 0.07)
                c1 = _cubic_bezier(p_top_curl, (x + op_w * 0.78, yt - op_h * 0.05), (x + op_w * 0.56, yt + op_h * 0.04), p_mid, 14)
                c2 = _cubic_bezier(p_mid, (x + op_w * 0.40, yb - op_h * 0.04), (x + op_w * 0.18, yb + op_h * 0.05), p_bot_curl, 14)
                pts = c1 + c2[1:]
                if style.hand:
                    jx = float(rng.uniform(-0.04, 0.04) * px)
                    pts = [(u + jx * math.sin(math.pi * i / len(pts)), v) for i, (u, v) in enumerate(pts)]
                _draw_stroke(draw, pts, sw * 1.1, r, hand=style.hand)
                if ub is not None:
                    ub.draw_fn(draw, x + op_w * 1.02, yt + ub.ascent * 0.28, r)
                if lb is not None:
                    lb.draw_fn(draw, x + op_w * 0.78, yb - lb.descent * 0.15, r)

            return Box(w=w, ascent=asc, descent=desc, draw_fn=_draw_int)

        if self.kind in ("sum", "prod"):
            op_h = px * 1.42
            op_w = px * 1.05
            w = max(op_w, lb.w if lb else 0.0, ub.w if ub else 0.0) + px * 0.12
            gap_y = px * 0.12
            asc = op_h * 0.52 + ((gap_y + ub.h) if ub else 0.0)
            desc = op_h * 0.48 + ((gap_y + lb.h) if lb else 0.0)

            def _draw_sp(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
                ox = x + 0.5 * (w - op_w)
                yt = axis_y - op_h * 0.50
                yb = axis_y + op_h * 0.50
                if self.kind == "sum":
                    p0 = (ox + op_w * 0.92, yt + op_h * 0.14)
                    p1 = (ox + op_w * 0.90, yt)
                    p2 = (ox + op_w * 0.08, yt)
                    p3 = (ox + op_w * 0.52, axis_y)
                    p4 = (ox + op_w * 0.08, yb)
                    p5 = (ox + op_w * 0.90, yb)
                    p6 = (ox + op_w * 0.92, yb - op_h * 0.14)
                    pts = (
                        _wobbly_pts(r, p0, p1, wob * 0.3, 2)
                        + _wobbly_pts(r, p1, p2, wob * 0.6, 5)[1:]
                        + _wobbly_pts(r, p2, p3, wob * 0.6, 5)[1:]
                        + _wobbly_pts(r, p3, p4, wob * 0.6, 5)[1:]
                        + _wobbly_pts(r, p4, p5, wob * 0.6, 5)[1:]
                        + _wobbly_pts(r, p5, p6, wob * 0.3, 2)[1:]
                    )
                    _draw_stroke(draw, pts, sw, r, hand=style.hand)
                else:
                    # Big product Pi
                    _draw_stroke(draw, _wobbly_pts(r, (ox + op_w * 0.06, yt), (ox + op_w * 0.94, yt), wob * 0.6, 6), sw * 1.1, r, hand=style.hand)
                    _draw_stroke(draw, _wobbly_pts(r, (ox + op_w * 0.24, yt), (ox + op_w * 0.24, yb), wob * 0.6, 6), sw, r, hand=style.hand)
                    _draw_stroke(draw, _wobbly_pts(r, (ox + op_w * 0.76, yt), (ox + op_w * 0.76, yb), wob * 0.6, 6), sw, r, hand=style.hand)
                if ub is not None:
                    ub.draw_fn(draw, x + 0.5 * (w - ub.w), yt - gap_y - ub.descent, r)
                if lb is not None:
                    lb.draw_fn(draw, x + 0.5 * (w - lb.w), yb + gap_y + lb.ascent, r)

            return Box(w=w, ascent=asc, descent=desc, draw_fn=_draw_sp)

        # "lim" operator with lower limit underneath
        tb = Tok("lim", kind="func").layout(style, scale, rng)
        w = max(tb.w, lb.w if lb else 0.0) + px * 0.10
        gap_y = px * 0.08
        asc = tb.ascent
        desc = tb.descent + ((gap_y + lb.h) if lb else 0.0)

        def _draw_lim(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            tb.draw_fn(draw, x + 0.5 * (w - tb.w), axis_y, r)
            if lb is not None:
                lb.draw_fn(draw, x + 0.5 * (w - lb.w), axis_y + tb.descent + gap_y + lb.ascent, r)

        return Box(w=w, ascent=asc, descent=desc, draw_fn=_draw_lim)


@dataclass
class Matrix(MNode):
    rows: list[list[MNode]]
    left: str = "("
    right: str = ")"

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        cell_s = max(0.62, scale * 0.84)
        grid = [[cell.layout(style, cell_s, rng) for cell in row] for row in self.rows]
        n_rows = len(grid)
        n_cols = max(len(r) for r in grid)
        col_w = [max((grid[r][c].w if c < len(grid[r]) else 0.0) for r in range(n_rows)) for c in range(n_cols)]
        row_asc = [max(b.ascent for b in r) for r in grid]
        row_desc = [max(b.descent for b in r) for r in grid]
        gap_x = style.base_px * scale * 0.42
        gap_y = style.base_px * scale * 0.22
        inner_w = sum(col_w) + gap_x * max(0, n_cols - 1) + style.base_px * scale * 0.16
        inner_h = sum(row_asc[i] + row_desc[i] for i in range(n_rows)) + gap_y * max(0, n_rows - 1)

        inner_box = Box(
            w=inner_w,
            ascent=inner_h * 0.5,
            descent=inner_h * 0.5,
            draw_fn=lambda d, x, axis_y, r: _draw_grid(d, x, axis_y, r),
        )

        def _draw_grid(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            cy = axis_y - inner_h * 0.5
            for ri in range(n_rows):
                row_axis = cy + row_asc[ri]
                cx = x + style.base_px * scale * 0.08
                for ci in range(len(grid[ri])):
                    b = grid[ri][ci]
                    b.draw_fn(draw, cx + 0.5 * (col_w[ci] - b.w), row_axis, r)
                    cx += col_w[ci] + gap_x
                cy += row_asc[ri] + row_desc[ri] + gap_y

        # Wrap grid in stretched Delim
        class _BoxNode(MNode):
            def layout(self, _s: RenderStyle, _sc: float, _r: np.random.Generator) -> Box:
                return inner_box

        return Delim(_BoxNode(), left=self.left, right=self.right).layout(style, scale, rng)


@dataclass
class Arrow(MNode):
    kind: str = "->"  # "->", "=>", "<=>", "|->"

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        px = style.base_px * scale
        sw = max(1.2, style.stroke_w * (0.85 if style.hand else 0.58) * max(0.75, scale))
        w = px * (1.25 if self.kind == "<=>" else 1.08)
        asc = px * 0.36
        desc = px * 0.32
        wob = style.stroke_w * 0.28 * style.hand_jitter if style.hand else 0.0

        def _draw(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            x0, x1 = x + px * 0.12, x + w - px * 0.12
            ah = px * 0.24
            if self.kind in ("->", "|->"):
                _draw_stroke(draw, _wobbly_pts(r, (x0, axis_y), (x1, axis_y), wob, 6), sw, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (x1 - ah, axis_y - ah * 0.72), (x1, axis_y), wob * 0.4, 3), sw, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (x1 - ah, axis_y + ah * 0.72), (x1, axis_y), wob * 0.4, 3), sw, r, hand=style.hand)
                if self.kind == "|->":
                    _draw_stroke(draw, _wobbly_pts(r, (x0, axis_y - ah * 0.65), (x0, axis_y + ah * 0.65), wob * 0.4, 3), sw, r, hand=style.hand)
            else:
                dy = max(sw * 1.15, px * 0.10)
                sx0 = x0 + (ah * 0.45 if self.kind == "<=>" else 0.0)
                sx1 = x1 - ah * 0.45
                _draw_stroke(draw, _wobbly_pts(r, (sx0, axis_y - dy), (sx1, axis_y - dy), wob * 0.7, 6), sw * 0.85, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (sx0, axis_y + dy), (sx1, axis_y + dy), wob * 0.7, 6), sw * 0.85, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (x1 - ah * 1.1, axis_y - ah * 0.95), (x1, axis_y), wob * 0.4, 3), sw * 0.9, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (x1 - ah * 1.1, axis_y + ah * 0.95), (x1, axis_y), wob * 0.4, 3), sw * 0.9, r, hand=style.hand)
                if self.kind == "<=>":
                    _draw_stroke(draw, _wobbly_pts(r, (x0 + ah * 1.1, axis_y - ah * 0.95), (x0, axis_y), wob * 0.4, 3), sw * 0.9, r, hand=style.hand)
                    _draw_stroke(draw, _wobbly_pts(r, (x0 + ah * 1.1, axis_y + ah * 0.95), (x0, axis_y), wob * 0.4, 3), sw * 0.9, r, hand=style.hand)

        return Box(w=w, ascent=asc, descent=desc, draw_fn=_draw)


@dataclass
class Accent(MNode):
    inner: MNode
    kind: str = "vec"  # "vec", "bar", "hat"

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        ib = self.inner.layout(style, scale, rng)
        px = style.base_px * scale
        sw = max(1.0, style.stroke_w * 0.72 * max(0.75, scale))
        top_h = px * 0.24
        asc = ib.ascent + top_h
        wob = style.stroke_w * 0.22 * style.hand_jitter if style.hand else 0.0

        def _draw(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            ib.draw_fn(draw, x, axis_y, r)
            y_acc = axis_y - ib.ascent - top_h * 0.45
            x0, x1 = x + ib.w * 0.08, x + ib.w * 0.92
            if self.kind == "bar":
                _draw_stroke(draw, _wobbly_pts(r, (x0, y_acc), (x1, y_acc), wob, 4), sw, r, hand=style.hand)
            elif self.kind == "hat":
                xm = 0.5 * (x0 + x1)
                _draw_stroke(draw, _wobbly_pts(r, (x0, y_acc + top_h * 0.35), (xm, y_acc - top_h * 0.25), wob, 3), sw, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (xm, y_acc - top_h * 0.25), (x1, y_acc + top_h * 0.35), wob, 3), sw, r, hand=style.hand)
            else:
                _draw_stroke(draw, _wobbly_pts(r, (x0, y_acc), (x1, y_acc), wob, 4), sw, r, hand=style.hand)
                ah = max(2.5, px * 0.14)
                _draw_stroke(draw, _wobbly_pts(r, (x1 - ah, y_acc - ah * 0.6), (x1, y_acc), wob * 0.3, 2), sw, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (x1 - ah, y_acc + ah * 0.6), (x1, y_acc), wob * 0.3, 2), sw, r, hand=style.hand)

        return Box(w=ib.w, ascent=asc, descent=ib.descent, draw_fn=_draw)


@dataclass
class Boxed(MNode):
    inner: MNode
    kind: str = "box"  # "box" or "double_underline"

    def layout(self, style: RenderStyle, scale: float, rng: np.random.Generator) -> Box:
        ib = self.inner.layout(style, scale, rng)
        px = style.base_px * scale
        sw = max(1.2, style.stroke_w * 0.80 * max(0.75, scale))
        pad = px * 0.22
        wob = style.stroke_w * 0.42 * style.hand_jitter if style.hand else 0.0
        if self.kind == "double_underline":
            asc = ib.ascent
            desc = ib.descent + px * 0.32

            def _draw_ul(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
                ib.draw_fn(draw, x, axis_y, r)
                y1 = axis_y + ib.descent + px * 0.10
                y2 = y1 + max(sw * 1.8, px * 0.12)
                _draw_stroke(draw, _wobbly_pts(r, (x - px * 0.08, y1), (x + ib.w + px * 0.08, y1), wob, 7), sw, r, hand=style.hand)
                _draw_stroke(draw, _wobbly_pts(r, (x - px * 0.04, y2), (x + ib.w + px * 0.05, y2), wob, 7), sw, r, hand=style.hand)

            return Box(w=ib.w + px * 0.16, ascent=asc, descent=desc, draw_fn=_draw_ul)

        w = ib.w + 2 * pad
        asc = ib.ascent + pad
        desc = ib.descent + pad

        def _draw_box(draw: ImageDraw.ImageDraw, x: float, axis_y: float, r: np.random.Generator) -> None:
            ib.draw_fn(draw, x + pad, axis_y, r)
            x0, x1 = x + pad * 0.25, x + w - pad * 0.25
            y0, y1 = axis_y - asc + pad * 0.25, axis_y + desc - pad * 0.25
            _draw_stroke(draw, _wobbly_pts(r, (x0, y0), (x1, y0), wob, 7), sw, r, hand=style.hand)
            _draw_stroke(draw, _wobbly_pts(r, (x1, y0), (x1, y1), wob, 6), sw, r, hand=style.hand)
            _draw_stroke(draw, _wobbly_pts(r, (x1, y1), (x0, y1), wob, 7), sw, r, hand=style.hand)
            _draw_stroke(draw, _wobbly_pts(r, (x0, y1), (x0, y0), wob, 6), sw, r, hand=style.hand)

        return Box(w=w, ascent=asc, descent=desc, draw_fn=_draw_box)


# ---------------------------------------------------------------------------
# Parameterized Realistic Math Derivation & Proof Templates
# ---------------------------------------------------------------------------


def _v(s: str) -> Tok:
    return Tok(s, "var")


def _n(s: str) -> Tok:
    return Tok(s, "num")


def _op(s: str) -> Tok:
    return Tok(s, "op")


def _fn(s: str) -> Tok:
    return Tok(s, "func")


def _build_derivation_steps(rng: np.random.Generator, topic: str) -> list[tuple[str, MNode | None]]:
    """Return a coherent sequence of (alignment_tag, MNode) lines for a real math derivation."""
    a = str(int(rng.integers(2, 7)))
    b = str(int(rng.integers(2, 6)))
    c = str(int(rng.integers(2, 9)))
    var = str(rng.choice(["x", "t", "u", "s"]))
    idx = str(rng.choice(["n", "k", "j", "m"]))
    grk = str(rng.choice(["α", "β", "λ", "ω", "θ"]))

    if topic == "calculus_integral":
        return [
            ("eq", Row([
                _v("I"), _op("="),
                BigOp("int", _n("0"), _v("∞")),
                SubSup(_v("e"), sup=Row([_op("−"), _v(grk), SubSup(_v(var), sup=_n("2"))])),
                _fn(f"d{var}"),
            ])),
            ("cont", Row([
                Arrow("=>"), SubSup(_v("I"), sup=_n("2")), _op("="),
                BigOp("int", _n("0"), _v("∞")), BigOp("int", _n("0"), _v("∞")),
                SubSup(_v("e"), sup=Row([_op("−"), _v(grk), Delim(Row([SubSup(_v("x"), sup=_n("2")), _op("+"), SubSup(_v("y"), sup=_n("2"))]))])),
                _fn("dx dy"),
            ])),
            ("cont", Row([
                _op("="),
                BigOp("int", _n("0"), Frac(_v("π"), _n("2"))),
                BigOp("int", _n("0"), _v("∞")),
                SubSup(_v("e"), sup=Row([_op("−"), _v(grk), SubSup(_v("r"), sup=_n("2"))])),
                _v("r"), _fn("dr dθ"),
                _op("="), Frac(_v("π"), Row([_n("4"), _v(grk)])),
            ])),
            ("box", Row([
                Arrow("=>"),
                Boxed(Row([_v("I"), _op("="), Frac(_n("1"), _n("2")), Sqrt(Frac(_v("π"), _v(grk)))]), kind=str(rng.choice(["box", "double_underline"]))),
            ])),
        ]

    if topic == "series_limit":
        return [
            ("eq", Row([
                SubSup(_v("S"), sub=_v(idx)), _op("="),
                BigOp("sum", Row([_v("k"), _op("="), _n("0")]), _v(idx)),
                SubSup(_v("r"), sup=_v("k")),
                _op("="),
                Frac(Row([_n("1"), _op("−"), SubSup(_v("r"), sup=Row([_v(idx), _op("+"), _n("1")]))]), Row([_n("1"), _op("−"), _v("r")])),
            ])),
            ("cont", Row([
                BigOp("lim", Row([_v(idx), Arrow("->"), _v("∞")])),
                SubSup(_v("S"), sub=_v(idx)),
                _op("="),
                Frac(_n("1"), Row([_n("1"), _op("−"), _v("r")])),
                Tok(" , ", "op"),
                Delim(_v("r"), "|", "|"), _op("<"), _n("1"),
            ])),
            ("eq", Row([
                _v("f"), Delim(_v(var)), _op("="),
                BigOp("sum", Row([_v(idx), _op("="), _n("0")]), _v("∞")),
                Frac(Row([SubSup(_v("f"), sup=Delim(_v(idx))), Delim(_n("0"))]), Row([_v(idx), _op("!")])),
                SubSup(_v(var), sup=_v(idx)),
            ])),
            ("cont", Row([
                BigOp("lim", Row([_v(var), Arrow("->"), _n("0")])),
                Frac(Row([_fn("sin"), Delim(Row([_n(a), _v(var)]))]), Row([_n(b), _v(var)])),
                _op("="),
                Boxed(Frac(_n(a), _n(b)), kind="double_underline"),
            ])),
        ]

    if topic == "linear_algebra":
        return [
            ("eq", Row([
                _v("A"), _op("="),
                Matrix([
                    [_n(a), Row([_op("−"), _n(b)])],
                    [_n(b), _n(c)],
                ], left="[", right="]"),
                Tok(" , ", "op"),
                _fn("det"), Delim(Row([_v("A"), _op("−"), _v("λ"), _v("I")])), _op("="), _n("0"),
            ])),
            ("cont", Row([
                Matrix([
                    [Row([_n(a), _op("−"), _v("λ")]), Row([_op("−"), _n(b)])],
                    [_n(b), Row([_n(c), _op("−"), _v("λ")])],
                ], left="|", right="|"),
                _op("="),
                Delim(Row([_n(a), _op("−"), _v("λ")])), Delim(Row([_n(c), _op("−"), _v("λ")])),
                _op("+"), SubSup(_n(b), sup=_n("2")), _op("="), _n("0"),
            ])),
            ("eq", Row([
                SubSup(_v("λ"), sub=_n("1,2")), _op("="),
                Frac(
                    Row([_n(str(int(a) + int(c))), _op("±"), Sqrt(Row([SubSup(Delim(Row([_n(a), _op("−"), _n(c)])), sup=_n("2")), _op("−"), _n("4"), _op("·"), SubSup(_n(b), sup=_n("2"))]))]),
                    _n("2"),
                ),
            ])),
            ("cont", Row([
                Delim(Row([Accent(_v("u"), "vec"), Tok(",", "op"), Accent(_v("v"), "vec")]), "⟨", "⟩"),
                _op("≤"),
                Delim(Accent(_v("u"), "vec"), "‖", "‖"), _op("·"), Delim(Accent(_v("v"), "vec"), "‖", "‖"),
            ])),
        ]

    if topic == "pde_physics":
        return [
            ("eq", Row([
                Frac(Row([_op("∂"), _v("u")]), Row([_op("∂"), _v("t")])),
                _op("="),
                _v(grk),
                Frac(Row([SubSup(_op("∂"), sup=_n("2")), _v("u")]), Row([_op("∂"), SubSup(_v("x"), sup=_n("2"))])),
                _op("+"),
                _v("f"), Delim(Row([_v("x"), Tok(",", "op"), _v("t")])),
            ])),
            ("cont", Row([
                Accent(_v("f"), "hat"), Delim(_v("ω")),
                _op("="),
                Frac(_n("1"), Sqrt(Row([_n("2"), _v("π")]))),
                BigOp("int", Row([_op("−"), _v("∞")]), _v("∞")),
                _v("f"), Delim(_v("t")),
                SubSup(_v("e"), sup=Row([_op("−"), _v("i"), _v("ω"), _v("t")])),
                _fn("dt"),
            ])),
            ("eq", Row([
                Frac(_fn("d"), _fn("dt")),
                Delim(Frac(Row([_op("∂"), _v("L")]), Row([_op("∂"), Accent(_v("q"), "bar")]))),
                _op("−"),
                Frac(Row([_op("∂"), _v("L")]), Row([_op("∂"), _v("q")])),
                _op("="), _n("0"),
            ])),
            ("cont", Row([
                Arrow("=>"),
                Boxed(Row([_v("E"), _op("="), Sqrt(Row([SubSup(Delim(Row([_v("p"), _v("c")])), sup=_n("2")), _op("+"), SubSup(Delim(Row([_v("m"), SubSup(_v("c"), sup=_n("2"))])), sup=_n("2"))]))]), kind="box"),
            ])),
        ]

    if topic == "probability":
        return [
            ("eq", Row([
                _v("P"), Delim(Row([_v("A"), _op("|"), _v("B")])),
                _op("="),
                Frac(
                    Row([_v("P"), Delim(Row([_v("B"), _op("|"), _v("A")])), _v("P"), Delim(_v("A"))]),
                    Row([BigOp("sum", _v(idx)), _v("P"), Delim(Row([_v("B"), _op("|"), SubSup(_v("A"), sub=_v(idx))])), _v("P"), Delim(SubSup(_v("A"), sub=_v(idx)))]),
                ),
            ])),
            ("eq", Row([
                _v("p"), Delim(_v(var)), _op("="),
                Frac(_n("1"), Row([_v("σ"), Sqrt(Row([_n("2"), _v("π")]))])),
                _fn("exp"),
                Delim(Row([_op("−"), Frac(SubSup(Delim(Row([_v(var), _op("−"), _v("μ")])), sup=_n("2")), Row([_n("2"), SubSup(_v("σ"), sup=_n("2"))]))])),
            ])),
            ("cont", Row([
                _fn("Var"), Delim(_v("X")),
                _op("="),
                _v("E"), Delim(SubSup(_v("X"), sup=_n("2")), "[", "]"),
                _op("−"),
                SubSup(Delim(Row([_v("E"), Delim(_v("X"), "[", "]")])), sup=_n("2")),
            ])),
            ("cont", Row([
                Arrow("<=>"),
                Accent(_v("X"), "bar"), _op("="),
                Frac(_n("1"), _v("n")),
                BigOp("sum", Row([_v("i"), _op("="), _n("1")]), _v("n")),
                SubSup(_v("X"), sub=_v("i")),
            ])),
        ]

    # "analysis_proof" / quadratic & inequalities
    return [
        ("eq", Row([
            _op("∀"), _v("ε"), _op(">"), _n("0"), Tok(" , ", "op"),
            _op("∃"), _v("δ"), _op(">"), _n("0"), Tok(" : ", "op"),
            Delim(Row([_v(var), _op("−"), SubSup(_v(var), sub=_n("0"))]), "|", "|"),
            _op("<"), _v("δ"),
            Arrow("=>"),
            Delim(Row([_v("f"), Delim(_v(var)), _op("−"), _v("f"), Delim(SubSup(_v(var), sub=_n("0")))]), "|", "|"),
            _op("<"), _v("ε"),
        ])),
        ("eq", Row([
            SubSup(_v(var), sub=_n("1,2")), _op("="),
            Frac(Row([_op("−"), _v("b"), _op("±"), Sqrt(Row([SubSup(_v("b"), sup=_n("2")), _op("−"), _n("4"), _v("a"), _v("c")]))]), Row([_n("2"), _v("a")])),
        ])),
        ("cont", Row([
            BigOp("prod", Row([_v("k"), _op("="), _n("1")]), _v("n")),
            Delim(Row([_n("1"), _op("+"), SubSup(_v("a"), sub=_v("k"))])),
            _op("≥"),
            _n("1"), _op("+"),
            BigOp("sum", Row([_v("k"), _op("="), _n("1")]), _v("n")),
            SubSup(_v("a"), sub=_v("k")),
        ])),
        ("cont", Row([
            BigOp("sum", Row([_v("n"), _op("="), _n("1")]), _v("∞")),
            Frac(_n("1"), SubSup(_v("n"), sup=_n("2"))),
            _op("="),
            Boxed(Frac(SubSup(_v("π"), sup=_n("2")), _n("6")), kind="double_underline"),
        ])),
    ]


HEBREW_MATH_HEADERS = [
    "משפט:",
    "הוכחה:",
    "נחשב את האינטגרל:",
    "תהי פונקציה גזירה ברציפות:",
    "נניח בשלילה כי:",
    "לפי משפט קושי-שוורץ:",
    "נציב ונפשט:",
    "מכאן נובע:",
    "תרגיל:",
    "פתרון:",
]

EN_HAND_HEADERS = [
    "Proof:",
    "Claim:",
    "Recall:",
    "Step 1:",
    "Substitute:",
    "Check:",
    "By integration by parts:",
    "Hence we obtain:",
    "Example 2.4:",
]

TYPESET_PROSE_LINES = [
    ("Theorem 2.3.", "Let f : ℝ → ℝ be continuously differentiable on [a, b] and"),
    ("Lemma 1.4.", "Suppose the sequence is bounded and monotone with limit L."),
    ("Proof.", "Fix ε > 0 and choose N ∈ ℕ such that for all n ≥ N we have"),
    ("Proposition 3.1.", "For every λ > 0 the integral converges uniformly and satisfies"),
    ("", "Applying the change of variables u = r cos θ, v = r sin θ yields"),
    ("", "Comparing coefficients on both sides of the identity, we conclude that"),
    ("", "Since the norm is strictly positive for nonzero vectors, it follows that"),
]


def _draw_math_sketch(
    rng: np.random.Generator,
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    size: float,
    sw: float,
    font: ImageFont.FreeTypeFont,
) -> None:
    """Draw a small authentic hand-drawn marginal diagram (curve + axes, triangle, or unit circle)."""
    kind = str(rng.choice(["curve_axes", "right_triangle", "unit_circle"]))
    wob = sw * 0.45
    if kind == "curve_axes":
        ox, oy = x0 + size * 0.18, y0 + size * 0.78
        ax_x1, ax_y0 = x0 + size * 0.94, y0 + size * 0.12
        _draw_stroke(draw, _wobbly_pts(rng, (x0 + size * 0.08, oy), (ax_x1, oy), wob, 6), sw, rng, hand=True)
        _draw_stroke(draw, _wobbly_pts(rng, (ox, y0 + size * 0.90), (ox, ax_y0), wob, 6), sw, rng, hand=True)
        ah = size * 0.07
        _draw_stroke(draw, [(ax_x1 - ah, oy - ah * 0.6), (ax_x1, oy), (ax_x1 - ah, oy + ah * 0.6)], sw, rng, hand=True)
        _draw_stroke(draw, [(ox - ah * 0.6, ax_y0 + ah), (ox, ax_y0), (ox + ah * 0.6, ax_y0 + ah)], sw, rng, hand=True)
        # Draw bell curve or parabola
        pts = []
        mode = int(rng.integers(0, 2))
        for i in range(28):
            t = i / 27.0
            px = ox + size * 0.06 + t * size * 0.66
            if mode == 0:
                val = math.exp(-((t - 0.45) * 3.4) ** 2)
                py = oy - val * size * 0.52
            else:
                val = 0.55 * (1.0 - (2.0 * t - 1.0) ** 2) + 0.10
                py = oy - val * size * 0.58
            pts.append((px, py))
        _draw_stroke(draw, pts, sw * 1.15, rng, hand=True)
        # Hatching under curve (integral area!)
        for hi in range(5, 22, 3):
            px, py = pts[hi]
            _draw_stroke(draw, _wobbly_pts(rng, (px, py + sw * 1.5), (px - size * 0.05, oy - sw), wob * 0.4, 3), sw * 0.65, rng, hand=True)
        draw.text((ax_x1 - size * 0.10, oy + size * 0.04), "x", font=font, fill=255)
        draw.text((ox - size * 0.16, ax_y0), "y", font=font, fill=255)
    elif kind == "right_triangle":
        pA = (x0 + size * 0.14, y0 + size * 0.80)
        pB = (x0 + size * 0.86, y0 + size * 0.80)
        pC = (x0 + size * 0.86, y0 + size * 0.22)
        _draw_stroke(draw, _wobbly_pts(rng, pA, pB, wob, 6), sw, rng, hand=True)
        _draw_stroke(draw, _wobbly_pts(rng, pB, pC, wob, 6), sw, rng, hand=True)
        _draw_stroke(draw, _wobbly_pts(rng, pC, pA, wob, 7), sw, rng, hand=True)
        # Right angle box
        sq = size * 0.12
        _draw_stroke(draw, [(pB[0] - sq, pB[1]), (pB[0] - sq, pB[1] - sq), (pB[0], pB[1] - sq)], sw * 0.8, rng, hand=True)
        draw.text((pA[0] + size * 0.18, pA[1] - size * 0.20), "θ", font=font, fill=255)
        draw.text((0.5 * (pA[0] + pB[0]), pB[1] + size * 0.03), "a", font=font, fill=255)
        draw.text((pB[0] + size * 0.04, 0.5 * (pB[1] + pC[1])), "b", font=font, fill=255)
    else:
        cx, cy = x0 + size * 0.50, y0 + size * 0.50
        rad = size * 0.34
        _draw_stroke(draw, _wobbly_pts(rng, (cx - rad * 1.25, cy), (cx + rad * 1.25, cy), wob, 6), sw * 0.85, rng, hand=True)
        _draw_stroke(draw, _wobbly_pts(rng, (cx, cy - rad * 1.25), (cx, cy + rad * 1.25), wob, 6), sw * 0.85, rng, hand=True)
        circ = [(cx + (rad + float(rng.uniform(-wob, wob))) * math.cos(2 * math.pi * i / 36),
                 cy + (rad + float(rng.uniform(-wob, wob))) * math.sin(2 * math.pi * i / 36)) for i in range(37)]
        _draw_stroke(draw, circ, sw, rng, hand=True)
        ang = float(rng.uniform(0.45, 1.15))
        px, py = cx + rad * math.cos(ang), cy - rad * math.sin(ang)
        _draw_stroke(draw, _wobbly_pts(rng, (cx, cy), (px, py), wob * 0.5, 5), sw * 1.1, rng, hand=True)
        draw.text((px + size * 0.03, py - size * 0.12), "r", font=font, fill=255)


def draw_math_foreground(
    rng: np.random.Generator,
    H: int,
    W: int,
    line_ys: list[float],
    line_spacing: float,
    stroke_scale: str,
    crisp_mode: bool = False,
    hebrew_font_bytes: bytes | None = None,
    hebrew_font_label: str = "",
    hebrew_char_blacklist: frozenset[str] = frozenset(),
    prefer_typeset: bool | None = None,
    pad: int = 0,
    baselines_out: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, str, list[tuple[int, int, int, int]]]:
    """Render a realistic handwritten math notebook or typeset math proof canvas."""
    fonts = _math_font_manifest()
    if not fonts:
        raise FileNotFoundError(f"Math font pack missing in {MATH_FONT_DIR}")

    hand_fonts = [f for f in fonts if f["style"] in ("hand", "hand_greek")]
    hand_greek = [f for f in fonts if f["id"] == "playpen_sans"] or [f for f in fonts if f["style"] == "hand_greek"] or hand_fonts
    ts_reg = [f for f in fonts if f["style"] == "typeset_regular"]
    ts_ita = [f for f in fonts if f["style"] == "typeset_italic"]
    ts_math = [f for f in fonts if f["style"] == "typeset_math"]

    if prefer_typeset is None:
        mode = str(rng.choice(["hand_en", "hand_hebrew", "typeset_proof"], p=[0.42, 0.28, 0.30]))
    elif prefer_typeset:
        mode = "typeset_proof"
    else:
        mode = "hand_hebrew" if (hebrew_font_bytes is not None and rng.random() < 0.42) else "hand_en"

    if mode == "hand_hebrew" and hebrew_font_bytes is None:
        mode = "hand_en"

    is_hand = mode != "typeset_proof"
    ss = 3 if stroke_scale == "micro" else 2
    canvas = Image.new("L", (W * ss, H * ss), 0)
    draw = ImageDraw.Draw(canvas)

    size_mult = {"micro": (0.76, 0.88), "fine": (0.64, 0.78), "medium": (0.66, 0.82), "thick": (0.72, 0.88)}[stroke_scale]
    eff_spacing = max(line_spacing, 24.0)
    min_px = 16
    base_px = max(float(min_px), eff_spacing * float(rng.uniform(*size_mult))) * ss
    stroke_w = max(1.6, base_px * (float(rng.uniform(0.055, 0.082)) if is_hand else float(rng.uniform(0.042, 0.058))))

    if is_hand:
        hf = hand_fonts[int(rng.integers(0, len(hand_fonts)))]
        gf = hand_greek[int(rng.integers(0, len(hand_greek)))]
        mf = ts_math[0] if ts_math else gf
        style = RenderStyle(
            hand=True,
            ss=ss,
            base_px=base_px,
            stroke_w=stroke_w,
            text_font_path=hf["path"],
            italic_font_path=hf["path"],
            bold_font_path=hf["path"],
            greek_font_path=gf["path"],
            math_font_path=mf["path"],
            hebrew_font_bytes=hebrew_font_bytes,
            hebrew_font_label=hebrew_font_label,
            hebrew_char_blacklist=hebrew_char_blacklist,
            hand_jitter=float(rng.uniform(0.7, 1.3)),
        )
        source_desc = f"math_{mode}:{hf['file']}" + (f"+{hebrew_font_label}" if mode == "hand_hebrew" else "")
    else:
        idx_t = int(rng.integers(0, len(ts_reg)))
        rf = ts_reg[idx_t]
        itf = ts_ita[min(idx_t, len(ts_ita) - 1)]
        mf = ts_math[0] if ts_math else rf
        style = RenderStyle(
            hand=False,
            ss=ss,
            base_px=base_px,
            stroke_w=stroke_w,
            text_font_path=rf["path"],
            italic_font_path=itf["path"],
            bold_font_path=rf["path"],
            greek_font_path=mf["path"],
            math_font_path=mf["path"],
            hand_jitter=0.0,
        )
        source_desc = f"math_typeset:{rf['file']}"

    topics = ["calculus_integral", "series_limit", "linear_algebra", "pde_physics", "probability", "analysis_proof"]
    rng.shuffle(topics)

    word_boxes: list[tuple[int, int, int, int]] = []
    # Keep math framing cleanly inside the visible (post-crop) area so equations/headers aren't sliced in half
    vis_l = pad * ss
    vis_r = (W - pad) * ss
    vis_t = pad * ss
    vis_b = (H - pad) * ss
    vis_w = max(120.0 * ss, vis_r - vis_l)
    vis_h = max(120.0 * ss, vis_b - vis_t)

    margin_l = vis_l + float(rng.uniform(10, 22)) * ss
    margin_r = (W * ss - vis_r) + float(rng.uniform(10, 22)) * ss
    usable_w = max(80.0 * ss, W * ss - margin_l - margin_r)

    # Optional marginal sketch tucked cleanly inside the visible area on ~35% of handwritten pages
    sketch_rect: tuple[float, float, float, float] | None = None
    if is_hand and (vis_w / ss) >= 320 and (vis_h / ss) >= 320 and rng.random() < 0.35:
        sk_sz = float(rng.uniform(0.24, 0.32) * min(vis_w, vis_h))
        sk_x = vis_r - float(rng.uniform(8, 16)) * ss - sk_sz
        sk_y = vis_t + float(rng.uniform(0.10, 0.56) * (vis_h - sk_sz))
        sk_font = _load_font(style.greek_font_path, max(10, int(round(base_px * 0.72))))
        _draw_math_sketch(rng, draw, sk_x, sk_y, sk_sz, stroke_w * 0.95, sk_font)
        sketch_rect = (sk_x, sk_y, sk_x + sk_sz, sk_y + sk_sz)

    # Walk down the visible page placing coherent derivations + prose/headers aligned to notebook lines
    vis_lines = [ly for ly in line_ys if pad <= ly <= H - pad]
    y_cursor = (vis_lines[0] * ss) if vis_lines else (vis_t + base_px * 1.2)
    y_cursor = max(y_cursor, vis_t + base_px * 0.9)
    prev_bottom = vis_t
    y_limit = vis_b - base_px * 0.55
    eq_num = int(rng.integers(1, 5))
    sec_num = int(rng.integers(1, 6))
    topic_idx = 0

    def _snap_to_line(y_val: float, ascent: float) -> float:
        """Optionally snap equation axis near a ruled line without ever colliding with the previous line."""
        if not line_ys or not is_hand:
            return y_val
        best = min(line_ys, key=lambda ly: abs(ly * ss - y_val)) * ss
        min_safe_axis = prev_bottom + ascent + base_px * 0.24
        if abs(best - y_val) < line_spacing * ss * 0.38 and best >= min_safe_axis:
            return best + float(rng.uniform(-0.06, 0.06) * line_spacing * ss)
        return max(y_val, min_safe_axis)

    while y_cursor < y_limit:
        topic = topics[topic_idx % len(topics)]
        topic_idx += 1

        # 1. Optional header / prose line before the derivation
        if mode == "typeset_proof":
            lead, prose = TYPESET_PROSE_LINES[int(rng.integers(0, len(TYPESET_PROSE_LINES)))]
            p_px = int(round(base_px * 0.90))
            pf = _load_font(style.text_font_path, p_px)
            bf = _load_font(style.text_font_path, p_px, weight=700)
            itf = _load_font(style.italic_font_path, p_px)
            mf_p = _load_font(style.math_font_path, p_px)
            cx = margin_l
            line_y = max(y_cursor, prev_bottom + base_px * 1.05)
            cur_line_x0 = cx
            cur_line_x1 = cx
            if lead:
                f_lead = itf if lead == "Proof." else bf
                draw.text((cx, line_y - base_px * 0.72), lead, font=f_lead, fill=255)
                cx += float(f_lead.getlength(lead + "  "))
                cur_line_x1 = cx
            for w_tok in prose.split(" "):
                # Fallback to STIXTwoMath for math symbols (∈, ℕ, ℝ, →, ≥) unsupported by EBGaramond
                use_math = any(not _font_supports_char(style.text_font_path, ch) for ch in w_tok)
                wf = mf_p if use_math else pf
                tw = float(wf.getlength(w_tok + " "))
                if cx + tw > W * ss - margin_r:
                    if baselines_out is not None and cur_line_x1 > cur_line_x0 + 8 * ss:
                        baselines_out.append({
                            "pts": np.array([[cur_line_x0 / ss, line_y / ss], [cur_line_x1 / ss, line_y / ss]], dtype=np.float32),
                            "flat_y": float(line_y / ss),
                            "rtl": False,
                        })
                    line_y += base_px * 1.18
                    if line_y >= y_limit:
                        cur_line_x1 = cur_line_x0
                        break
                    cx = margin_l
                    cur_line_x0 = cx
                draw.text((cx, line_y - base_px * 0.72), w_tok, font=wf, fill=255)
                cx += tw
                cur_line_x1 = cx
            if baselines_out is not None and cur_line_x1 > cur_line_x0 + 8 * ss:
                baselines_out.append({
                    "pts": np.array([[cur_line_x0 / ss, line_y / ss], [cur_line_x1 / ss, line_y / ss]], dtype=np.float32),
                    "flat_y": float(line_y / ss),
                    "rtl": False,
                })
            prev_bottom = line_y + base_px * 0.32
            y_cursor = prev_bottom + max(line_spacing * ss * 0.45, base_px * 0.55)
        elif mode == "hand_hebrew" and style.hebrew_font_bytes is not None:
            raw_hdr = HEBREW_MATH_HEADERS[int(rng.integers(0, len(HEBREW_MATH_HEADERS)))]
            if style.hebrew_char_blacklist:
                raw_hdr = " ".join("".join(c for c in raw_hdr if c not in style.hebrew_char_blacklist).split())
            hdr_vis = _hebrew_visual(raw_hdr) if raw_hdr else ""
            hf_heb = _load_font(style.hebrew_font_bytes, int(round(base_px * 1.02)))
            hbb = hf_heb.getbbox(hdr_vis) if hdr_vis else None
            if hbb is not None and hbb[2] > hbb[0] and hbb[3] > hbb[1]:
                hw = hbb[2] - hbb[0]
                hh = hbb[3] - hbb[1]
                line_y = max(y_cursor, prev_bottom + hh + base_px * 0.24)
                right_edge = (sketch_rect[0] - 10 * ss) if (sketch_rect and sketch_rect[1] - hh < line_y < sketch_rect[3] + hh) else (W * ss - margin_r)
                hx = max(margin_l, right_edge - hw - float(rng.uniform(0, 14)) * ss)
                hy = line_y - hh * 0.85
                draw.text((hx - hbb[0], hy - hbb[1]), hdr_vis, font=hf_heb, fill=255)
                word_boxes.append((int(hx / ss), int(hy / ss), int((hx + hw) / ss), int((hy + hh) / ss)))
                if baselines_out is not None and hw > 8 * ss:
                    by_hdr = (hy + hh * 0.86) / ss
                    baselines_out.append({
                        "pts": np.array([[hx / ss, by_hdr], [(hx + hw) / ss, by_hdr]], dtype=np.float32),
                        "flat_y": float(by_hdr),
                        "rtl": True,
                    })
                prev_bottom = hy + hh
                y_cursor = prev_bottom + max(line_spacing * ss * 0.38, base_px * 0.45)
        elif rng.random() < 0.72:
            hdr = EN_HAND_HEADERS[int(rng.integers(0, len(EN_HAND_HEADERS)))]
            hf_en = _load_font(style.text_font_path, int(round(base_px * 0.98)))
            hbb = hf_en.getbbox(hdr)
            if hbb is not None:
                hw = hbb[2] - hbb[0]
                hh = hbb[3] - hbb[1]
                line_y = max(y_cursor, prev_bottom + hh + base_px * 0.24)
                hx = margin_l + float(rng.uniform(-2, 10)) * ss
                hy = line_y - hh * 0.85
                draw.text((hx - hbb[0], hy - hbb[1]), hdr, font=hf_en, fill=255)
                word_boxes.append((int(hx / ss), int(hy / ss), int((hx + hw) / ss), int((hy + hh) / ss)))
                if baselines_out is not None and hw > 8 * ss:
                    by_hdr = (hy + hh * 0.86) / ss
                    baselines_out.append({
                        "pts": np.array([[hx / ss, by_hdr], [(hx + hw) / ss, by_hdr]], dtype=np.float32),
                        "flat_y": float(by_hdr),
                        "rtl": False,
                    })
                prev_bottom = hy + hh
                y_cursor = prev_bottom + max(line_spacing * ss * 0.38, base_px * 0.45)

        # 2. Place multi-step 2D equations for this topic
        steps = _build_derivation_steps(rng, topic)
        for tag, node in steps:
            if node is None or y_cursor >= y_limit:
                break
            avail_w = usable_w
            if sketch_rect is not None and (y_cursor + base_px * 2.0 > sketch_rect[1]) and (y_cursor - base_px * 1.4 < sketch_rect[3]):
                avail_w = max(80.0 * ss, sketch_rect[0] - margin_l - 10 * ss)

            box = node.layout(style, 1.0, rng)
            if box.w > avail_w * 0.95:
                sc = max(0.56, (avail_w * 0.93) / max(box.w, 1.0))
                box = node.layout(style, sc, rng)

            axis_y = _snap_to_line(max(y_cursor + box.ascent * 0.65, prev_bottom + box.ascent + base_px * 0.28), box.ascent)
            if axis_y + box.descent > vis_b - 6 * ss:
                y_cursor = y_limit + 1.0
                break

            if mode == "typeset_proof":
                eq_x = margin_l + max(0.0, 0.5 * (avail_w - box.w))
            elif tag == "cont":
                eq_x = margin_l + min(max(0.0, avail_w - box.w), float(rng.uniform(0.06, 0.14) * avail_w))
            elif tag == "box":
                eq_x = margin_l + max(0.0, 0.5 * (avail_w - box.w)) + float(rng.uniform(-10, 10)) * ss
                eq_x = float(np.clip(eq_x, margin_l, max(margin_l, margin_l + avail_w - box.w)))
            else:
                eq_x = margin_l + min(max(0.0, avail_w - box.w), float(rng.uniform(0.0, 0.05) * avail_w))

            pad_e = int(round(base_px * 0.35))
            ew = int(math.ceil(box.w)) + 2 * pad_e
            eh = int(math.ceil(box.h)) + 2 * pad_e
            e_img = Image.new("L", (max(4, ew), max(4, eh)), 0)
            e_draw = ImageDraw.Draw(e_img)
            box.draw_fn(e_draw, float(pad_e), float(pad_e) + box.ascent, rng)

            if is_hand and not crisp_mode:
                ang = float(rng.uniform(-2.0, 2.0))
                if abs(ang) > 0.35:
                    e_img = e_img.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False)

            px0 = int(round(eq_x - pad_e))
            py0 = int(round(axis_y - box.ascent - pad_e))
            x1_c, y1_c = max(0, px0), max(0, py0)
            x2_c, y2_c = min(W * ss, px0 + e_img.width), min(H * ss, py0 + e_img.height)
            if x2_c > x1_c and y2_c > y1_c:
                sub = e_img.crop((x1_c - px0, y1_c - py0, x2_c - px0, y2_c - py0))
                dst = canvas.crop((x1_c, y1_c, x2_c, y2_c))
                merged = Image.fromarray(np.maximum(np.asarray(dst), np.asarray(sub)), mode="L")
                canvas.paste(merged, (x1_c, y1_c))
                word_boxes.append((int(x1_c / ss), int(y1_c / ss), int(x2_c / ss), int(y2_c / ss)))
                if baselines_out is not None and box.w > 8 * ss:
                    by_eq = (axis_y + base_px * 0.22) / ss
                    baselines_out.append({
                        "pts": np.array([[eq_x / ss, by_eq], [(eq_x + box.w) / ss, by_eq]], dtype=np.float32),
                        "flat_y": float(by_eq),
                        "rtl": (mode == "hand_hebrew"),
                    })

            if mode == "typeset_proof" and rng.random() < 0.72:
                tag_str = f"({sec_num}.{eq_num})"
                eq_num += 1
                tf = _load_font(style.text_font_path, int(round(base_px * 0.84)))
                tw = float(tf.getlength(tag_str))
                tx = W * ss - margin_r - tw
                if tx > eq_x + box.w + 8 * ss:
                    draw.text((tx, axis_y - base_px * 0.42), tag_str, font=tf, fill=255)

            prev_bottom = axis_y + box.descent
            y_cursor = prev_bottom + max(base_px * 0.42, line_spacing * ss * 0.35)

        # Optional QED box / מ.ש.ל. at end of proof block
        if y_cursor < y_limit - base_px * 0.5:
            if mode == "typeset_proof":
                qsz = base_px * 0.52
                qx = W * ss - margin_r - qsz
                qy = max(prev_bottom + base_px * 0.15, y_cursor - qsz * 0.4)
                if qy + qsz < vis_b - 6 * ss:
                    draw.rectangle([qx, qy, qx + qsz, qy + qsz], outline=255, width=max(1, int(round(stroke_w * 0.75))))
                    prev_bottom = qy + qsz
            elif mode == "hand_hebrew" and style.hebrew_font_bytes is not None and rng.random() < 0.65:
                raw_msl = "מ.ש.ל."
                if style.hebrew_char_blacklist:
                    raw_msl = "".join(c for c in raw_msl if c not in style.hebrew_char_blacklist)
                if raw_msl:
                    hf_heb = _load_font(style.hebrew_font_bytes, int(round(base_px * 0.92)))
                    msl = _hebrew_visual(raw_msl)
                    qy = prev_bottom + base_px * 0.15
                    if qy + base_px < vis_b - 6 * ss:
                        draw.text((margin_l + 6 * ss, qy), msl, font=hf_heb, fill=255)
                        prev_bottom = qy + base_px * 0.95
            y_cursor = prev_bottom + base_px * 0.55

    arr = np.asarray(canvas.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    # Restore solid stroke cores for thin hairline fractions / serif proofs after supersampled downsample
    pos = arr[arr > 0.12]
    if pos.size > 0:
        p92 = float(np.percentile(pos, 92))
        if p92 < 0.88:
            arr = np.clip((arr / max(p92, 0.35)) ** 0.85, 0.0, 1.0)
        pos2 = arr[arr > 0.12]
        if stroke_scale != "micro" and pos2.size > 0 and float(np.median(pos2)) < 0.52:
            arr = np.clip(np.maximum(arr, gaussian_filter(arr, sigma=0.40) * 1.32), 0.0, 1.0)

    return arr, source_desc, word_boxes
