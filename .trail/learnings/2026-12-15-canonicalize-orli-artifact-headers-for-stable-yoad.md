---
title: Canonicalize ORLI artifact headers for stable checksums
author: Yoad
date: 2026-12-15
branch: main
id: l-52b23058
scope: repo
status: active
src: agent
touches:
  - ".dockerignore"
  - README.md
  - experiments/orli/FINETUNING.md
  - experiments/orli/README.md
  - experiments/orli/evaluate.py
  - experiments/orli/prepare.py
  - experiments/orli/server.py
  - experiments/orli/test_server.py
  - hebrew_bezier/FORWARD_SYNTHESIS_PLAN.md
  - hebrew_bezier/generate.py
---

## Decided
- Canonicalize the safetensors JSON header before computing the inference artifact SHA256. Hashes must identify identical model artifacts reproducibly across packaging runs.
## Tried and ruled out
- Relying on `safetensors.torch.save_file` ordering: repeated packaging of the same checkpoint produced different SHA256 values even though all 676 tensors and metadata values compared equal. The metadata dictionary's serialization order changed.
## Watch out
- Only rewrite the JSON header; keep tensor offsets and payload unchanged. Padding the sorted JSON header to eight bytes and writing the original tensor data preserves the safetensors format.
## In the code:
- `orli_ft/package.py`: `_canonicalize_safetensors_header` after `save_safetensors`, before hashing.
- `orli_ft/test_orli_ft.py`: repeat-packaging checksum regression.
