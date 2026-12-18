#!/usr/bin/env bash
# Use the wheel channel compatible with the host driver, e.g. rocm7.2.
set -euo pipefail
cd "$(dirname "$0")/.."
backend=${1:?Usage: bash scripts/setup_rocm.sh rocmX.Y}
[[ $backend =~ ^rocm[0-9]+(\.[0-9]+)+$ ]] || exit 2
if [[ -e .venv ]]; then
    echo "Use a fresh checkout or move the existing .venv aside first." >&2
    exit 1
fi
uv venv --python 3.13 .venv
# Resolve torch and torchvision together. The workbench's generic lock can
# otherwise replace HIP wheels with the default Linux PyTorch distribution.
uv pip install --python .venv/bin/python --torch-backend "$backend" \
    'torch>=2.6' torchvision 'timm>=1.0' 'safetensors>=0.4.5' \
    'numpy>=2' 'pillow>=11' 'scipy>=1.16' 'scikit-image>=0.25'
uv pip check --python .venv/bin/python
.venv/bin/python - <<'PY'
import torch
import ink_sep.train, orli_ft.train
if not torch.version.hip or not torch.cuda.is_available():
    raise SystemExit("No HIP device available. Check the wheel, driver and /dev/kfd permissions.")
x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
(x @ x.T).float().mean().backward()
if not x.grad.isfinite().all():
    raise SystemExit("Non-finite BF16 gradients")
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.hip)
PY
uv pip freeze --python .venv/bin/python > .venv/rocm-packages.txt
