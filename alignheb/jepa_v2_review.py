"""Build a standalone native-pixel review: python -m alignheb.jepa_v2_review."""

import argparse
import html
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from alignheb import jepa_v2_data as data

OUTPUT = Path(__file__).resolve().parent / ".jepa" / "v2"


def build(samples=data.SAMPLES, output=OUTPUT, pages=8, lines_per_page=3):
    samples, output = Path(samples), Path(output)
    xmls = sorted(samples.glob("*.xml"))
    if not xmls or pages < 1 or lines_per_page < 1:
        raise ValueError("Need PAGE XML files and positive sample counts")
    # Evenly spaced page/line positions are deterministic and avoid a single
    # consecutive block of manuscript pages.
    selected = [xmls[i] for i in np.linspace(0, len(xmls) - 1, min(pages, len(xmls)), dtype=int)]
    # Find a genuinely small source polygon without decoding every page image.
    smallest = None
    smallest_wide = None
    for xml in xmls:
        page = ET.parse(xml).getroot().find("{*}Page")
        for i, line in enumerate(page.findall(".//{*}TextLine")):
            coords = line.find("{*}Coords")
            if coords is None:
                continue
            points = [pair.split(",") for pair in coords.get("points", "").split()]
            if len(points) < 3:
                continue
            ys = [int(p[1]) for p in points]
            xs = [int(p[0]) for p in points]
            candidate = (max(ys) - min(ys) + 1, str(xml), i)
            if smallest is None or candidate < smallest:
                smallest = candidate
            if max(xs) - min(xs) + 1 >= 128 and (smallest_wide is None or candidate < smallest_wide):
                smallest_wide = candidate
    smallest = smallest_wide or smallest
    if smallest is None:
        raise ValueError("No PAGE line polygons")
    low_xml = Path(smallest[1])
    if low_xml not in selected:
        selected[-1] = low_xml
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for page_index, xml in enumerate(selected):
        image, lines = data.read_page(xml)
        if not lines:
            continue
        indices = list(np.linspace(0, len(lines) - 1, min(lines_per_page, len(lines)), dtype=int))
        if xml == low_xml and smallest[2] not in indices:
            indices.append(smallest[2])
            indices.sort()
        for line_index in indices:
            line_id, points = lines[line_index]
            strip, raw, mask, meta = data.prepare_line(image, points)
            # Center the reviewed window in long lines to show real content,
            # while recording its exact location for reproducibility.
            x = max(0, (strip.shape[1] - data.WIDTH) // 2)
            tensor = data.training_window(strip, x)
            prefix = f"p{page_index:02d}-l{line_index:03d}"
            paths = {stage: f"{prefix}-{stage}.png" for stage in
                     ("raw", "polygon", "raw-window", "polygon-window", "normalized", "tensor")}
            raw.save(output / paths["raw"])
            polygon = Image.new("L", raw.size, 255)
            polygon.paste(raw, mask=mask)
            polygon.save(output / paths["polygon"])
            # Show the matching source interval at source resolution; rounding
            # outwards retains edge pixels touched by the downsampled window.
            sx = meta["scale_xy"][0]
            left = max(0, math.floor(x / sx))
            right = min(raw.width, math.ceil(min(x + data.WIDTH, strip.shape[1]) / sx))
            raw.crop((left, 0, right, raw.height)).save(output / paths["raw-window"])
            polygon.crop((left, 0, right, raw.height)).save(output / paths["polygon-window"])
            data.tensor_png(strip).save(output / paths["normalized"])
            data.tensor_png(tensor).save(output / paths["tensor"])
            entries.append({"page": xml.stem, "line_id": line_id, "line_index": int(line_index),
                            "polygon_px": points.tolist(), "window_x": x,
                            "source_window_x_range": [left, right],
                            "low_resolution_example": bool(xml == low_xml and line_index == smallest[2]),
                            "tensor_shape": list(tensor.shape), "tensor_dtype": str(tensor.dtype),
                            "tensor_range": [float(tensor.min()), float(tensor.max())],
                            "files": paths, **meta})
        print(f"{xml.stem}: {len(indices)} lines", flush=True)
    manifest = {"schema": "alignheb-jepa-v2-review/1", "source": "human PAGE polygons only",
                "window_ink_convention": "float32 0=paper 1=black",
                "pages": len({e["page"] for e in entries}), "lines": len(entries), "entries": entries}
    (output / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
    cards = []
    for e in entries:
        imgs = "".join(f'<figure><figcaption>{html.escape(stage)} '
                       f'<a href="{html.escape(path)}">PNG</a></figcaption>'
                       f'<img src="{html.escape(path)}" alt="{html.escape(stage)}"></figure>'
                       for stage, path in e["files"].items())
        summary = (f'{e["page"]} · {e["line_id"]} · crop {e["crop_size_wh"]} · '
                   f'scale {e["scale_xy"]} · body {e["body_px_actual_output"]}px · '
                   f'window x={e["window_x"]}')
        cards.append(f'<section><h2>{html.escape(summary)}</h2>{imgs}</section>')
    document = """<!doctype html><html><head><meta charset="utf-8"><title>JEPA v2 native-pixel review</title>
<style>body{font:15px system-ui;margin:24px;background:#eee;color:#222}section{background:white;padding:12px;margin:18px 0}h2{font-size:15px}figure{margin:12px 0;overflow:auto;border:1px solid #ccc}figcaption{position:sticky;left:0;background:#eee;padding:4px}img{display:block;max-width:none;image-rendering:auto}label{margin-right:20px}body.hide-raw figure:has(img[alt=raw]),body.hide-polygon figure:has(img[alt=polygon]),body.hide-raw-window figure:has(img[alt=raw-window]),body.hide-polygon-window figure:has(img[alt=polygon-window]),body.hide-normalized figure:has(img[alt=normalized]),body.hide-tensor figure:has(img[alt=tensor]){display:none}</style></head><body>
<h1>JEPA v2 · native pixels</h1><p>Images are displayed one image pixel per CSS pixel; scroll horizontally. The tensor PNG quantizes the actual float32 training window (black ink, white paper). No display enlargement.</p>
<nav>""" + "".join(f'<label><input type="checkbox" checked onchange="document.body.classList.toggle(\'hide-{s}\',!this.checked)">{s}</label>' for s in ("raw", "polygon", "raw-window", "polygon-window", "normalized", "tensor")) + '</nav>' + "".join(cards) + "</body></html>"
    (output / "index.html").write_text(document, encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=data.SAMPLES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--pages", type=int, default=8)
    parser.add_argument("--lines-per-page", type=int, default=3)
    args = parser.parse_args()
    result = build(args.samples, args.output, args.pages, args.lines_per_page)
    print(f"Saved {result['lines']} lines from {result['pages']} pages to {args.output}")
