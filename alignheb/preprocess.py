"""Rectify ORLI line polygons into an RTL strip, without reversing pixels."""
import base64
import io

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates


def png_url(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_strip(image, lines, ink_alpha=None, height=32, gap=12):
    """Warp along each baseline with isotropic scale and mask outside its polygon.

    Height is the entire polygon envelope, not a measured glyph x-height.
    The alpha map is a model prediction, not actual/ground-truth ink.
    """
    height = max(16, min(96, int(height)))
    gap = max(0, min(200, int(gap)))
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    alpha = None
    if ink_alpha is not None:
        a = np.asarray(ink_alpha, dtype=np.float32).squeeze()
        if a.ndim == 2:
            alpha = np.asarray(Image.fromarray(a, mode="F").resize((w, h), Image.Resampling.BILINEAR))
            alpha = np.clip(alpha, 0, 1)
    tiles = []
    for line in lines:
        pts = np.asarray(line["baseline_px"], dtype=float)
        poly = np.asarray(line["polygon_px"], dtype=float)
        if len(pts) < 2 or len(poly) < 3:
            continue
        if pts[-1, 0] < pts[0, 0]:
            pts = pts[::-1]
        delta = np.diff(pts, axis=0)
        dist = np.r_[0., np.cumsum(np.linalg.norm(delta, axis=1))]
        if dist[-1] < 1:
            continue
        # Project polygon vertices onto nearest baseline point to obtain the
        # perpendicular envelope, retaining descenders and nonrectangular edges.
        nearest = np.argmin(((poly[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2), axis=1)
        tang = np.gradient(pts, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
        normal = np.column_stack((-tang[:, 1], tang[:, 0]))
        offsets = ((poly - pts[nearest]) * normal[nearest]).sum(axis=1)
        top, bottom = float(offsets.min()), float(offsets.max())
        span = max(2., bottom - top)
        width = max(1, min(30000, round(dist[-1] * height / span)))
        xq = np.linspace(0, dist[-1], width)
        bx = np.interp(xq, dist, pts[:, 0])
        by = np.interp(xq, dist, pts[:, 1])
        nx = np.interp(xq, dist, normal[:, 0])
        ny = np.interp(xq, dist, normal[:, 1])
        yy = np.linspace(top, bottom, height)[:, None]
        xs = bx[None, :] + yy * nx[None, :]
        ys = by[None, :] + yy * ny[None, :]
        coords = np.array([ys, xs])
        mask_img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask_img).polygon([tuple(p) for p in poly], fill=255)
        inside = map_coordinates(np.asarray(mask_img, dtype=np.float32), coords, order=1, mode="constant", cval=0) / 255.
        sample = map_coordinates(gray, coords, order=1, mode="constant", cval=255)
        # Normalize local paper brightness while preserving grayscale texture.
        valid = sample[inside > .5]
        white = max(1., float(np.percentile(valid, 90))) if valid.size else 255.
        norm = np.clip(sample * 255. / white, 0, 255)
        norm = norm * inside + 255 * (1 - inside)
        if alpha is not None:
            ink = map_coordinates(alpha, coords, order=1, mode="constant", cval=0) * inside
        else:
            ink = np.clip((255. - norm) / 160., 0, 1) * inside
        tiles.append((line, Image.fromarray(norm.astype("uint8")), Image.fromarray((255 * (1 - ink)).astype("uint8"))))

    total = sum(t[1].width for t in tiles) + gap * max(0, len(tiles) - 1)
    total = max(total, 1)
    gray_strip = Image.new("L", (total, height), 255)
    ink_strip = Image.new("L", (total, height), 255)
    x = total
    entries = []
    for line, g, ink in tiles:
        x -= g.width
        gray_strip.paste(g, (x, 0))
        ink_strip.paste(ink, (x, 0))
        entries.append({"id": line["line_id"], "order": line["order"], "x": x, "width": g.width,
                        "gray": png_url(g), "ink": png_url(ink)})
        x -= gap
    return {"width": total, "height": height, "gap": gap, "lines": entries,
            "gray": png_url(gray_strip), "ink": png_url(ink_strip),
            "ink_source": "ORLI predicted soft ink" if alpha is not None else "Estimated from grayscale darkness"}
