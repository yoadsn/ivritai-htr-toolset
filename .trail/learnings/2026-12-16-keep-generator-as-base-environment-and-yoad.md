---
title: Keep generator as base environment and make model stacks opt-in
author: Yoad
date: 2026-12-16
branch: main
id: l-e19b2e3e
scope: repo
status: active
src: agent
touches:
  - README.md
  - ink_sep/test_cloud_train.py
  - inksep/gcp-train/README.md
  - orli_ft/README.md
  - pyproject.toml
  - uv.lock
  - workbench/test_boundaries.py
---

## Decided
- Keep the root environment sufficient for synthetic page generation, while making InkSep, ORLI inference, ORLI training, the unified workbench, ONNX export, and archived font tooling selectable extras. This lets a developer use the shared generator without installing the model stacks, while preserving one workbench when selected.
## Tried and ruled out
- Requiring torch, timm, and safetensors in the root dependencies: merely importing the generator then meant installing a large inference and training stack. A directory split alone did not express component dependencies.
## Watch out
- The root project remains a local environment manifest rather than a wheel that bundles every source tree. CUDA images use separate copy lists and Python runtime requirements. Test the component boundary at source import, Docker context, and API levels; a dependency extra alone does not prevent an accidental cross-import.
## In the code:
- `pyproject.toml`: generator base and component extras.
- `workbench/test_boundaries.py`: import, Docker input, and workbench API contracts.
- `README.md`: environment and optional-component commands.
