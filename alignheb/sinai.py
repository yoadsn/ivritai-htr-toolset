"""Import Sinai PAGE XML and compare real cutouts with a rendered transcript."""

import argparse
import base64
import io
import json
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.optimize import linear_sum_assignment

from alignheb import control, visual
from alignheb.preprocess import make_strip


SAMPLES = Path(__file__).resolve().parent / "samples" / "sinai"
MODEL = "v6_final"
MATCH_IOU = 0.30
_ORLI_LOCK = Lock()


def catalog():
    return [xml.stem for xml in sorted(SAMPLES.glob("*.xml"))
            if any((SAMPLES / (xml.stem + ext)).is_file() for ext in (".jpg", ".jpeg"))]


def sample_path(sample, suffix):
    if sample not in catalog():
        raise ValueError("Unknown Sinai sample")
    if suffix == ".jpg":
        return next(SAMPLES / (sample + ext) for ext in (".jpg", ".jpeg")
                    if (SAMPLES / (sample + ext)).is_file())
    return SAMPLES / (sample + suffix)


def _order(element):
    match = re.search(r"readingOrder\s*\{\s*index:\s*(\d+)", element.get("custom", ""))
    return int(match[1]) if match else float("inf")


def _points(element, name):
    child = element.find(f"{{*}}{name}")
    return [list(map(int, pair.split(","))) for pair in (child.get("points", "") if child is not None else "").split()]


def _image(sample):
    with Image.open(sample_path(sample, ".jpg")) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def read_page(sample):
    xml_path = sample_path(sample, ".xml")
    root = ET.parse(xml_path).getroot()
    if not root.tag.startswith("{http://schema.primaresearch.org/PAGE/") or not root.tag.endswith("}PcGts"):
        raise ValueError("Expected PAGE XML")
    page = root.find("{*}Page")
    image_path = sample_path(sample, ".jpg")
    size = [int(page.get(key)) for key in ("imageWidth", "imageHeight")]
    if list(_image(sample).size) != size or page.get("imageFilename") != image_path.name:
        raise ValueError("PAGE coordinates do not match the EXIF-oriented source image")
    region_order = {ref.get("regionRef"): int(ref.get("index"))
                    for ref in page.findall("{*}ReadingOrder/.//{*}RegionRefIndexed")}
    lines = []
    for region in sorted(page.findall("{*}TextRegion"),
                         key=lambda r: region_order.get(r.get("id"), _order(r))):
        for line in sorted(region.findall("{*}TextLine"), key=_order):
            equivalents = sorted(line.findall("{*}TextEquiv"), key=lambda e: int(e.get("index", 0)))
            lines.append({
                "id": line.get("id"), "region_id": region.get("id"), "order": len(lines),
                "text": equivalents[0].findtext("{*}Unicode", "") if equivalents else "",
                "polygon_px": _points(line, "Coords"), "baseline_px": _points(line, "Baseline"),
            })
    return {"schema": "alignheb-page/1", "image": image_path.name, "source_xml": xml_path.name,
             "image_size_px": size, "coordinate_system": "EXIF-oriented image pixels, origin top left",
            "source_status": root.find("{*}Metadata/{*}TranskribusMetadata").get("status"),
            "lines": lines}


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_page(sample):
    page = read_page(sample)
    _write_json(sample_path(sample, ".json"), page)
    sample_path(sample, ".txt").write_text(
        "\n".join(line["text"] for line in page["lines"]) + "\n", encoding="utf-8")


def match_cutouts(cutouts, annotations, size):
    """One-to-one polygon matching, without text or an assumed shared order."""
    scale = min(1, 800 / max(size))
    dims = tuple(round(side * scale) for side in size)

    def mask(line):
        image = Image.new("1", dims)
        ImageDraw.Draw(image).polygon(
            [(x * scale, y * scale) for x, y in line["polygon_px"]], fill=1)
        return np.asarray(image)

    source, target = [mask(line) for line in cutouts], [mask(line) for line in annotations]
    iou = np.zeros((len(source), len(target)))
    for i, a in enumerate(source):
        for j, b in enumerate(target):
            intersection = np.count_nonzero(a & b)
            if intersection:
                iou[i, j] = intersection / np.count_nonzero(a | b)
    # Prefer more eligible pairs before maximizing total overlap.
    scores = np.where(iou >= MATCH_IOU, 1 + iou / (1 + min(iou.shape)), 0)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    matches = [None] * len(source)
    for i, j in zip(rows, cols):
        if scores[i, j]:
            matches[i] = {"page_index": int(j), "iou": float(iou[i, j])}
    return matches


def transcript_for(lines):
    words, spans, omitted = [], [], []
    for line in lines:
        start = len(words)
        for token in line["text"].split():
            word = "".join(c for c in token if c in control.LETTERS)
            if word:
                words.append(word)
            else:
                omitted.append({"line_id": line["id"], "token": token})
        spans.append([start, len(words)])
    return words, spans, omitted


def score_matched(pred, truth, page_indices):
    paired = [(p, t) for p, t in zip(pred, truth) if t is not None]
    errors = [abs(pred[i][1] - truth[i][1]) for i in range(len(pred) - 1)
              if page_indices[i] is not None and page_indices[i + 1] == page_indices[i] + 1]
    return {
        "exact_spans": sum(p == t for p, t in paired), "lines": len(paired),
        "exact_boundaries": errors.count(0), "boundaries": len(errors),
        "boundary_abs_error_sum": sum(errors),
        "correct_words": sum(max(0, min(b, y) - max(a, x)) for (a, b), (x, y) in paired),
        "words": sum(b - a for _, (a, b) in paired),
    }


@lru_cache(maxsize=3)
def _orli_cutouts(sample):
    from orli_ft.donated_align import get_orli_pipeline
    from orli_ft.pipeline import build_unlabeled_cutouts_from_predictions

    image = _image(sample)
    pipe = get_orli_pipeline(MODEL)
    pred = pipe.infer_raw(image, max_lines=128, return_ink_mask=True)
    result = build_unlabeled_cutouts_from_predictions(
        image, pred["polylines_px"], alpha_np=pred["ink_alpha"],
        eos_reached=pred["eos_reached"], poly_mode="auto", model_id=MODEL,
        include_crops=False, include_mask_previews=False, include_raw_preview=False,
    )
    return result["lines"], pred["ink_alpha"]


def _ink_image(url, model_mask):
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as ink:
        if model_mask:
            # Trim faint model probability tails before tight ink bounding boxes.
            return ink.convert("L").point(lambda v: 255 if v >= 235 else v)
        return ink.convert("L")


def export_orli(sample):
    """Export ORLI geometry and PAGE matches without running text alignment."""
    page = read_page(sample)
    image = _image(sample)
    with _ORLI_LOCK:
        detected, alpha = _orli_cutouts(sample)
    strip = make_strip(image, detected, alpha)
    lookup = {line["line_id"]: line for line in detected}
    lines = []
    for tile in strip["lines"]:
        bbox = ImageOps.invert(_ink_image(tile["ink"], alpha is not None)).getbbox()
        if bbox:
            line = lookup[tile["id"]]
            lines.append({"id": line["line_id"], "polygon_px": line["polygon_px"],
                          "baseline_px": line["baseline_px"], "width": bbox[2] - bbox[0]})
    matches = match_cutouts(lines, page["lines"], image.size)
    words, spans, omitted = transcript_for(page["lines"])
    indices = [match["page_index"] if match else None for match in matches]
    for match in matches:
        if match is not None:
            match["page_line_id"] = page["lines"][match["page_index"]]["id"]
    used = {line["id"] for line in lines}
    record = {
        "schema": "alignheb-orli-matches/1", "sample": sample, "orli_model": MODEL,
        "ink_source": strip["ink_source"], "page_size": page["image_size_px"],
        "page_annotation": sample + ".json", "min_polygon_iou": MATCH_IOU,
        "matches": matches, "missed_annotations": [i for i in range(len(page["lines"])) if i not in indices],
        "unused_cutouts": [line["line_id"] for line in detected if line["line_id"] not in used],
        "gt_spans": [spans[i] if i is not None else None for i in indices],
        "words": words, "omitted_tokens": omitted, "lines": lines,
    }
    _write_json(sample_path(sample, ".orli.json"), record)
    return record


def experiment(sample, source, font_id=None, *, cap=False):
    if source not in {"orli", "page"}:
        raise ValueError("Expected ORLI or PAGE cuts")
    page = read_page(sample)
    annotations = page["lines"]
    font = (control.eligible_fonts()[0] if not font_id else
            next((f for f in control.eligible_fonts() if f["id"] == font_id), None))
    if font is None:
        raise ValueError("Choose an eligible Hebrew handwriting font")
    image = _image(sample)
    # Share ink extraction across both conditions; only the cutout geometry differs.
    with _ORLI_LOCK:
        detected, alpha = _orli_cutouts(sample)
    cutouts = detected if source == "orli" else [dict(line, line_id=line["id"]) for line in annotations]
    strip = make_strip(image, cutouts, alpha)
    lookup = {line["line_id"]: line for line in cutouts}
    used, images, widths = [], [], []
    for tile in strip["lines"]:
        ink = _ink_image(tile["ink"], alpha is not None)
        bbox = ImageOps.invert(ink).getbbox()
        if bbox:
            used.append(lookup[tile["id"]])
            images.append(ink)
            widths.append(bbox[2] - bbox[0])
    if not images:
        raise ValueError("No usable ink cutouts")
    words, page_spans, omitted = transcript_for(annotations)
    reference, intervals = visual.render_reference(words, font["id"])
    predictions, details = visual._solve(images, reference, intervals, widths, words, font["id"], True, cap=cap)
    # Geometry is used only after all predictions, for scoring and inspection.
    matches = (match_cutouts(used, annotations, image.size) if source == "orli" else
               [{"page_index": line["order"], "iou": 1.0} for line in used])
    indices = [m["page_index"] if m else None for m in matches]
    gt = [page_spans[i] if i is not None else None for i in indices]
    matched = set(i for i in indices if i is not None)
    used_ids = {line["line_id"] for line in used}
    return {
        "dataset": "sinai", "sample": sample, "cutout_source": source,
        "source_font": "Sinai manuscript", "reference_font": font["label"],
        "ink_source": strip["ink_source"], "orli_model": MODEL if source == "orli" else None,
        "page_size": page["image_size_px"], "annotations": annotations, "matches": matches,
        "missed_annotations": [i for i in range(len(annotations)) if i not in matched],
        "omitted_tokens": omitted, "words": words, "transcript": words, "changed_indices": [],
        "gt_spans": gt, "word_ranges": intervals, "reference_png": visual.png_url(reference),
        "lines": [{"id": line["line_id"], "polygon_px": line["polygon_px"],
                   "baseline_px": line["baseline_px"], "png": visual.png_url(ink), "width": width}
                  for line, ink, width in zip(used, images, widths)],
        "unused_cutouts": [line["line_id"] for line in cutouts if line["line_id"] not in used_ids],
        "results": {method: {"spans": spans, "counts": score_matched(spans, gt, indices),
                             **details.get(method, {})} for method, spans in predictions.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Also run and export the ORLI matches")
    parser.add_argument("--export-orli", action="store_true", help="Export ORLI matches without alignment")
    args = parser.parse_args()
    for sample in catalog():
        export_page(sample)
        if args.export_orli and not args.evaluate:
            record = export_orli(sample)
            print(sample, f"{sum(m is not None for m in record['matches'])}/{len(record['matches'])} matched", flush=True)
        if args.evaluate:
            result = experiment(sample, "orli")
            keys = ("sample", "orli_model", "ink_source", "page_size", "matches",
                    "missed_annotations", "unused_cutouts", "gt_spans", "words", "omitted_tokens")
            record = {key: result[key] for key in keys}
            record["schema"] = "alignheb-orli-matches/1"
            record["page_annotation"] = sample + ".json"
            record["min_polygon_iou"] = MATCH_IOU
            for match in record["matches"]:
                if match is not None:
                    match["page_line_id"] = result["annotations"][match["page_index"]]["id"]
            record["lines"] = [{k: v for k, v in line.items() if k != "png"} for line in result["lines"]]
            _write_json(sample_path(sample, ".orli.json"), record)
            print(sample, {k: v["counts"] for k, v in result["results"].items()}, flush=True)


if __name__ == "__main__":
    main()
