"""Create a small reproducible raw-vs-InkSep suite using existing checkpoints.

Run from the repository root with: .venv/bin/python archive/orli-comparison/prepare.py
"""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workbench.viewer import run_pipeline_inference

OUTPUT = Path(__file__).parent / "outputs"
RUNS = ROOT / "ink_sep" / "runs"
STAGE1 = "20261211_stage1_v2_ink_region_convnext"
STAGE2 = "v14b-stage2-scratch"


def english_page() -> str:
    """A deliberately simple English handwriting-like page, not a dataset GT."""
    im = Image.new("RGB", (480, 640), "#f8f5ed")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(str(ROOT / "document_synth/fonts/math/PatrickHand-Regular.ttf"), 26)
    for i, line in enumerate((
        "The quiet river bends by the hill",
        "A small bird crosses the morning",
        "Notes from a long journey home",
        "We followed the old winding road",
        "The clouds gather over the valley",
        "Tomorrow we will write again",
    )):
        draw.text((36, 72 + i * 76), line, fill="#202d43", font=font)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def runic_page() -> str:
    """Runic glyphs in the repository's bundled Unicode font."""
    im = Image.new("RGB", (480, 640), "#f7f4eb")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(str(ROOT / "document_synth/fonts/exotic/NotoSansRunic-Regular.ttf"), 28)
    for i, line in enumerate((
        "ᚠᚢᚦᚨᚱᚲ ᚷᚹᚺᚾᛁᛃ",
        "ᛇᛈᛉᛊᛏᛒᛖᛗ ᛚᛜᛞ",
        "ᚹᛁᛏᛚᛁᛖ ᚠᚢᚦᚨᚱ",
        "ᛒᛖᚱᚲᚨᚾᚨ ᛗᚨᚾᚾᚨᛉ",
        "ᚷᛖᛒᛟ ᛊᛟᚹᛁᛚᛟ",
        "ᚺᚨᚷᚨᛚᚨᛉ ᛁᛊᚨᛉ",
    )):
        draw.text((36, 72 + i * 76), line, fill="#202d43", font=font)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    OUTPUT.mkdir(exist_ok=True)
    # Keep the inference-only experiment scoped to its selected, completed
    # checkpoints; unrelated synchronized Cloud Run statuses may still say
    # "running" and block the viewer's global training guard.
    local_runs = OUTPUT / "runs"
    local_runs.mkdir(exist_ok=True)
    for run_id in (STAGE1, STAGE2):
        link = local_runs / run_id
        if not link.exists():
            link.symlink_to(RUNS / run_id, target_is_directory=True)
    cases = {
        "hebrew": {"sample_id": "stage1_val:19"},  # full dense Hebrew
        "english": {"uploaded_image": english_page(), "uploaded_name": "english_hand_page.png"},
        "exotic": {"uploaded_image": runic_page(), "uploaded_name": "runic_page.png"},
    }
    manifest = {}
    for name, source in cases.items():
        print(f"InkSep pipeline: {name}", flush=True)
        payload = {
            **source, "stage1_run_id": STAGE1, "stage2_run_id": STAGE2,
            "stage1_checkpoint": "best", "stage2_checkpoint": "best",
            "roi_thresh": 0.25, "roi_pad": 40,
        }
        result = run_pipeline_inference(payload, runs_dir=local_runs)
        for variant, key in (("raw", "input"), ("clean", "pred_alpha")):
            encoded = result["files"][key].split(",", 1)[1]
            (OUTPUT / f"{name}_{variant}.png").write_bytes(base64.b64decode(encoded))
        manifest[name] = {"source": source.get("sample_id", f"generated {name} page"),
                          "stage1": STAGE1, "stage2": STAGE2,
                          "inksep_stats": result["stats"]}
        (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(cases)} pairs in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
