"""Build an unlabeled stroke-JEPA cache from Sinai human PAGE line polygons.

Run: .venv/bin/python -m alignheb.jepa_data
No transcripts, word annotations, or predicted polygons are used.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage


HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples" / "sinai"
OUTPUT = HERE / ".jepa" / "sinai.npz"


def line_ink(image, points):
    """Mask a polygon, subtract local paper, and fit its ink into a 32px strip."""
    w, h = image.size
    x0 = max(0, int(np.floor(points[:, 0].min())))
    y0 = max(0, int(np.floor(points[:, 1].min())))
    x1 = min(w, int(np.ceil(points[:, 0].max())) + 1)
    y1 = min(h, int(np.ceil(points[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Empty polygon bounding box")
    crop = image.crop((x0, y0, x1, y1))
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).polygon([(int(x - x0), int(y - y0)) for x, y in points], fill=255)

    # Work at a consistent resolution for both camera and scanned originals.
    scale = min(1.0, 160.0 / crop.height)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    gray = np.asarray(crop.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    inside = np.asarray(mask.resize(size, Image.Resampling.NEAREST)) > 0

    # Estimate paper without making the polygon boundary into a dark edge.
    # A broad Gaussian follows illumination while retaining local thin strokes.
    sigma = max(3.0, size[1] / 7.0)
    paper = ndimage.gaussian_filter(gray, sigma=sigma, mode="nearest")
    darkness = np.maximum(paper - gray, 0)
    values = darkness[inside]
    if not values.size:
        raise ValueError("Polygon has no pixels")
    # Suppress low-amplitude paper texture, not faint strokes: noise is estimated
    # from the lower half, while contrast is set by the darker upper tail.
    floor = max(2.0, float(np.percentile(values, 50)) * 1.4)
    contrast = max(8.0, float(np.percentile(values, 98)) - floor)
    ink = np.clip((darkness - floor) * (220.0 / contrast), 0, 255)
    ink[~inside] = 0

    # Weighted vertical quantiles estimate the body robustly against isolated
    # specks. Preserve ALL pixels vertically by reducing scale when needed.
    weights = np.maximum(ink - 20, 0).sum(axis=1)
    if weights.sum() > 0:
        cumulative = np.cumsum(weights)
        lo = int(np.searchsorted(cumulative, cumulative[-1] * 0.08))
        hi = int(np.searchsorted(cumulative, cumulative[-1] * 0.92))
        body = max(1, hi - lo + 1)
        factor = min(16.0 / body, 30.0 / size[1])
    else:
        factor = min(1.0, 30.0 / size[1])
    out_w = max(1, round(size[0] * factor))
    out_h = max(1, min(30, round(size[1] * factor)))
    resized = Image.fromarray(np.uint8(np.rint(ink))).resize(
        (out_w, out_h), Image.Resampling.LANCZOS
    )
    result = np.zeros((32, out_w), dtype=np.uint8)
    top = (32 - out_h) // 2
    result[top:top + out_h] = np.asarray(resized)
    return result


def build(samples=SAMPLES, output=OUTPUT):
    xmls = sorted(samples.glob("*.xml"))
    if not xmls:
        raise ValueError(f"No PAGE XML files in {samples}")
    chunks, offsets, pages, ids = [], [0], [], []
    for index, xml in enumerate(xmls, 1):
        candidates = [samples / (xml.stem + ext) for ext in (".jpg", ".jpeg")]
        image_path = next((p for p in candidates if p.is_file()), None)
        if image_path is None:
            raise ValueError(f"Missing image for {xml}")
        root = ET.parse(xml).getroot()
        if not root.tag.startswith("{http://schema.primaresearch.org/PAGE/"):
            raise ValueError(f"Not PAGE XML: {xml}")
        page = root.find("{*}Page")
        with Image.open(image_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("L")
        if image.size != (int(page.get("imageWidth")), int(page.get("imageHeight"))):
            raise ValueError(f"EXIF-oriented image dimensions do not match {xml}")
        if page.get("imageFilename") != image_path.name:
            raise ValueError(f"Image filename does not match {xml}")
        for line in page.findall(".//{*}TextLine"):
            coords = line.find("{*}Coords")
            line_id = line.get("id")
            if coords is None or not line_id:
                raise ValueError(f"Missing polygon or line ID in {xml}")
            points = np.array([list(map(int, p.split(","))) for p in coords.get("points", "").split()])
            if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
                raise ValueError(f"Invalid polygon for {xml}:{line_id}")
            strip = line_ink(image, points)
            chunks.append(strip.ravel())
            offsets.append(offsets[-1] + strip.size)
            pages.append(xml.stem)
            ids.append(line_id)
        print(f"{index}/{len(xmls)} pages, {len(ids)} lines", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, ink=np.concatenate(chunks), offsets=np.array(offsets, dtype=np.int64),
                        pages=np.array(pages), ids=np.array(ids))
    print(f"Saved {output}: {len(pages)} lines across {len(xmls)} pages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=SAMPLES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.samples, args.output)
