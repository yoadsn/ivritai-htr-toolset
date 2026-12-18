#!/usr/bin/env bash
# Run inside the ROCm checkout, using a HIP PyTorch environment shared with InkSep.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${PYTHON:-.venv/bin/python}
artifact=${ORLI_ARTIFACT:-dist/orli-v2-cutout}
run=${RUN_NAME:-$(date +%Y%m%d_%H%M%S)_orli_layout}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1

"$python" - "$artifact" <<'PY'
import hashlib, json, sys
from pathlib import Path
import torch
from document_synth.synth import _hebrew_font_catalog
from orli_ft.model import OrliModel
from ink_sep import model

if not torch.version.hip or not torch.cuda.is_available():
    sys.exit("Requires a ROCm PyTorch build and an accessible AMD GPU")
print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0), flush=True)
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
with (root / "model.safetensors").open("rb") as f:
    if not manifest["enable_ink_mask"] or hashlib.file_digest(f, "sha256").hexdigest() != manifest["weights_sha256"]:
        sys.exit("Expected verified ORLI cutout weights")
if not _hebrew_font_catalog()[0]:
    sys.exit("Missing Hebrew handwriting fonts")
PY

mkdir -p orli_ft/runs
mkdir "orli_ft/runs/$run"
exec "$python" -u -m orli_ft.train --device cuda --precision bf16 \
    --run-name "$run" --pretrained "$artifact" --enable-ink-mask \
    --freeze-encoder --grad-checkpoint --image-size 1920x1440 \
    --lr 5e-6 --mask-lr-mult 1 --reg-lr-mult 1.5 --warmup-steps 30 \
    --steps 1000 --batch-size 1 --grad-accum 4 --num-workers 3 \
    --layout-ratio 0.35 --eval-every 100 --seed 379 "$@"
