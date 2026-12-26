"""Native-resolution Sinai PAGE preprocessing for the revised JEPA experiment.

This module is deliberately independent of the v1 cache and never reads labels,
transcripts, or predicted geometry. Values are float32 ink: 0 paper, 1 black.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

SAMPLES = Path(__file__).resolve().parent / "samples" / "sinai"
HEIGHT, WIDTH = 192, 384


def read_page(xml_path):
    """Load only human PAGE line IDs and polygons, validating the image geometry."""
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    if not root.tag.startswith("{http://schema.primaresearch.org/PAGE/"):
        raise ValueError(f"Not PAGE XML: {xml_path}")
    page = root.find("{*}Page")
    if page is None:
        raise ValueError("Missing PAGE Page")
    name = page.get("imageFilename", "")
    if not name or Path(name).name != name:
        raise ValueError("Invalid PAGE image filename")
    image_path = xml_path.parent / name
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("L")
    if image.size != (int(page.get("imageWidth")), int(page.get("imageHeight"))):
        raise ValueError(f"PAGE image dimensions disagree: {xml_path}")
    lines = []
    for line in page.findall(".//{*}TextLine"):
        coords = line.find("{*}Coords")
        if coords is None or not line.get("id"):
            raise ValueError("Missing line polygon or ID")
        try:
            points = np.array([tuple(map(int, pair.split(",")))
                               for pair in coords.get("points", "").split()], dtype=np.int32)
        except ValueError as exc:
            raise ValueError("Invalid polygon") from exc
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError("Invalid polygon")
        lines.append((line.get("id"), points))
    return image, lines


def prepare_line(image, points, height=HEIGHT, body_target=80):
    """Extract and normalize a line without intermediate resizing or upsampling.

    The polygon is the authoritative boundary. A single float32 LANCZOS
    downsample fits the complete polygon vertically; thin/faint values are not
    thresholded. The body estimate determines scale but never crops the polygon.
    """
    if height < 1 or body_target <= 0:
        raise ValueError("Invalid target dimensions")
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
        raise ValueError("Invalid polygon")
    x0 = max(0, math.floor(float(points[:, 0].min())))
    y0 = max(0, math.floor(float(points[:, 1].min())))
    x1 = min(image.width, math.ceil(float(points[:, 0].max())) + 1)
    y1 = min(image.height, math.ceil(float(points[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Empty polygon bounding box")
    raw = image.convert("L").crop((x0, y0, x1, y1))
    mask = Image.new("L", raw.size)
    ImageDraw.Draw(mask).polygon([(int(x - x0), int(y - y0)) for x, y in points], fill=255)
    inside = np.asarray(mask) > 0
    if not inside.any():
        raise ValueError("Polygon has no pixels")
    gray = np.asarray(raw, dtype=np.float32)
    # Estimate illumination using only polygon pixels, so dark neighboring lines
    # and the artificial polygon edge cannot contaminate the local background.
    sigma = max(3., raw.height / 7.)
    weights = ndimage.gaussian_filter(inside.astype(np.float32), sigma, mode="nearest")
    paper = ndimage.gaussian_filter(gray * inside, sigma, mode="nearest") / np.maximum(weights, 1e-6)
    darkness = np.maximum(paper - gray, 0)
    darkness[~inside] = 0
    contrast = max(8., float(np.percentile(darkness[inside], 99.5)))
    ink = np.clip(darkness / contrast, 0, 1).astype(np.float32)
    row_weights = ink.sum(axis=1, dtype=np.float64)
    if row_weights.sum() > 0:
        cumulative = np.cumsum(row_weights)
        lo = int(np.searchsorted(cumulative, cumulative[-1] * .08))
        hi = int(np.searchsorted(cumulative, cumulative[-1] * .92))
        body = hi - lo + 1
    else:
        body = raw.height
    scale = min(1., body_target / max(body, 1), height / raw.height)
    out_w = max(1, round(raw.width * scale))
    out_h = max(1, min(height, round(raw.height * scale)))
    if (out_w, out_h) != raw.size:
        ink = np.asarray(Image.fromarray(ink, mode="F").resize(
            (out_w, out_h), Image.Resampling.LANCZOS), dtype=np.float32)
        ink = np.clip(ink, 0, 1)
    strip = np.zeros((height, out_w), dtype=np.float32)
    top = (height - out_h) // 2
    strip[top:top + out_h] = ink
    output_weights = strip.sum(axis=1, dtype=np.float64)
    if output_weights.sum() > 0:
        output_cumulative = np.cumsum(output_weights)
        output_body = (int(np.searchsorted(output_cumulative, output_cumulative[-1] * .92))
                       - int(np.searchsorted(output_cumulative, output_cumulative[-1] * .08)) + 1)
    else:
        output_body = 0
    return strip, raw, mask, {
        "bbox_xyxy": [x0, y0, x1, y1], "crop_size_wh": list(raw.size),
        "scale_requested": scale, "scale_xy": [out_w / raw.width, out_h / raw.height],
        "body_px_original": body, "body_px_actual_output": output_body,
        "output_size_wh": [out_w, height], "contrast": contrast,
    }


def training_window(strip, x=0, width=WIDTH):
    """Return an actual float32 (1,H,W) training window; right-pad with paper.

    x is the left edge in normalized strip pixels. Windows are explicit slices,
    so callers can cover long lines with overlapping windows without rescaling.
    """
    strip = np.asarray(strip)
    if strip.ndim != 2 or strip.dtype != np.float32:
        raise ValueError("strip must be a 2-D float32 array")
    if width <= 0 or x < 0 or x >= strip.shape[1]:
        raise ValueError("Invalid window position or width")
    result = np.zeros((1, strip.shape[0], width), dtype=np.float32)
    count = min(width, strip.shape[1] - x)
    result[0, :, :count] = strip[:, x:x + count]
    return result


def tensor_png(tensor):
    """Visualize float32 ink as black-on-white, with only 8-bit quantization."""
    a = np.asarray(tensor)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError("Expected HxW or 1xHxW")
    return Image.fromarray(np.rint((1 - np.clip(a, 0, 1)) * 255).astype(np.uint8))
