"""Inference and visualizations for prepared pairs; run with ORLI's isolated Python."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from server import predict

OUTPUT = Path(__file__).parent / "outputs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--max-lines", type=int, default=96)
    args = parser.parse_args()
    results = {}
    for name in ("hebrew", "english", "exotic"):
        results[name] = {}
        for variant in ("raw", "clean"):
            path = OUTPUT / f"{name}_{variant}.png"
            im = Image.open(path).convert("RGB")
            result = predict(im, args.model, args.device, args.max_lines)
            results[name][variant] = result
            canvas = im.copy()
            draw = ImageDraw.Draw(canvas)
            font = ImageFont.load_default()
            for line in result["lines"]:
                points = [tuple(p) for p in line["baseline"]]
                if not points:
                    continue
                draw.line(points, fill="#ee3156", width=3)
                x, y = points[0]
                draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill="#111827")
                draw.text((x, y), str(line["order"]), font=font, fill="white", anchor="mm")
            canvas.save(OUTPUT / f"{name}_{variant}_orli.png")
            print(f"{name} / {variant}: {len(result['lines'])} lines, {result['seconds']} s", flush=True)
        (OUTPUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
