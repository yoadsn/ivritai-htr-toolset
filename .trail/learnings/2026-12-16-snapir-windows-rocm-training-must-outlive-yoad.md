---
title: Snapir Windows ROCm training must outlive the SSH job
author: Yoad
date: 2026-12-16
branch: main
id: l-6054c212
scope: repo
status: active
src: agent
touches:
  - document_synth/synth.py
  - orli_ft/README.md
  - orli_ft/data.py
  - orli_ft/test_orli_ft.py
  - orli_ft/train.py
  - workbench/viewer.html
  - workbench/viewer.py
---

## Decided
- Use remoteagent on snapir-server.local and C:\ml\ivritai-htr-toolset\.venv\Scripts\python.exe for both ORLI and InkSep. Kept the original C:\ml\ink-sep runs. Radeon 780M, Windows Python 3.12, torch 2.15.0+rocm10.2.0, torchvision 0.29.2, timm 1.0.32. Do not replace AMD torch with PyPI torch.
## Watch out
- The first detached cmd exited on disconnect. Python subprocess.Popen with CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP and stdin DEVNULL survived SSH disconnect for scripts/train_orli_rocm.cmd. Verify status.json and metrics.jsonl in orli_ft/runs/<name>.
- On the original w_n3, an 8 px vertical shift or Gaussian blur radius 1.4 each recovered the missing baseline near y=1281. Use the unmodified original as a separate probe.
