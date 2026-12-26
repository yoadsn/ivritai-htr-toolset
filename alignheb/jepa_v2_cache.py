"""Lossless, streaming cache of native-resolution JEPA line strips.

Build with ``python -m alignheb.jepa_v2_cache``. The v1 cache is untouched.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .jepa_v2_data import HEIGHT, WIDTH, SAMPLES, prepare_line, read_page, training_window

CACHE = Path(__file__).resolve().parent / ".jepa" / "v2"
SPLITS = ("train", "later", "other")


def split_page(page):
    """The page partition used by jepa.split, without importing torch."""
    n = int(page.split("_", 1)[0])
    if 81 <= n <= 96:
        return "later"
    if 98 <= n <= 103 or 119 <= n <= 121 or 128 <= n <= 139:
        return "other"
    return "train"


def build(samples=SAMPLES, output=CACHE):
    """Stream all PAGE polygons into a flat float32 file and JSON metadata."""
    samples, output = Path(samples), Path(output)
    xmls = sorted(samples.glob("*.xml"))
    if not xmls:
        raise ValueError(f"No PAGE XML files in {samples}")
    output.mkdir(parents=True, exist_ok=True)
    # Metadata is published last. Existing readers retain their old mapping.
    tmp = output / "ink.f32.tmp"
    records = []
    offset = 0
    try:
        with tmp.open("wb") as dest:
            for index, xml in enumerate(xmls, 1):
                image, lines = read_page(xml)
                for line_id, points in lines:
                    strip, _, _, info = prepare_line(image, points)
                    strip.tofile(dest)
                    records.append({"page": xml.stem, "id": line_id, "offset": offset,
                                    "width": strip.shape[1],
                                    "body": info["body_px_actual_output"],
                                    "split": split_page(xml.stem)})
                    offset += strip.size
                print(f"{index}/{len(xmls)} pages, {len(records)} lines", flush=True)
        if not records:
            raise ValueError("No lines found")
        metadata = {"version": 2, "height": HEIGHT, "dtype": "float32",
                    "size": offset, "lines": records}
        meta_tmp = output / "cache.json.tmp"
        meta_tmp.write_text(json.dumps(metadata), encoding="utf-8")
        os.replace(tmp, output / "ink.f32")
        os.replace(meta_tmp, output / "cache.json")
    finally:
        tmp.unlink(missing_ok=True)
    return metadata


class Windows:
    """Random fixed-width windows sampled uniformly by line, then position."""

    def __init__(self, split, cache=CACHE):
        if split not in SPLITS:
            raise ValueError(f"Invalid split: {split}")
        cache = Path(cache)
        metadata = json.loads((cache / "cache.json").read_text(encoding="utf-8"))
        if metadata["version"] != 2 or metadata["height"] != HEIGHT or metadata["dtype"] != "float32":
            raise ValueError("Incompatible JEPA cache")
        if (cache / "ink.f32").stat().st_size != metadata["size"] * 4:
            raise ValueError("Incomplete JEPA cache")
        self.ink = np.memmap(cache / "ink.f32", dtype=np.float32, mode="r")
        self.lines = [line for line in metadata["lines"] if line["split"] == split]
        self.pages = np.array([line["page"] for line in self.lines])

    def __len__(self):
        return len(self.lines)

    def window(self, i, rng):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        line = self.lines[i]
        width = line["width"]
        x = int(rng.integers(max(1, width - WIDTH + 1)))
        start = line["offset"]
        strip = self.ink[start:start + HEIGHT * width].reshape(HEIGHT, width)
        return training_window(strip, x), line["body"], min(width, WIDTH)

    def batch(self, n, rng):
        if n < 0:
            raise ValueError("Batch size must be nonnegative")
        if not self.lines and n:
            raise ValueError("Cannot sample an empty split")
        images = np.empty((n, 1, HEIGHT, WIDTH), dtype=np.float32)
        bodies = np.empty(n, dtype=np.int32)
        widths = np.empty(n, dtype=np.int32)
        for j, i in enumerate(rng.integers(len(self), size=n) if n else ()):
            images[j], bodies[j], widths[j] = self.window(int(i), rng)
        return images, bodies, widths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=SAMPLES)
    parser.add_argument("--output", type=Path, default=CACHE)
    args = parser.parse_args()
    build(args.samples, args.output)
