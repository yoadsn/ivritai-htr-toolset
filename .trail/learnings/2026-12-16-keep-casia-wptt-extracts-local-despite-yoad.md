---
title: Keep CASIA WPTT extracts local despite small size
author: Yoad
date: 2026-12-16
branch: main
id: l-804a02b8
scope: repo
status: active
src: agent
touches:
  - ARTIFACTS.md
  - README.md
  - document_synth/README.md
  - scripts/check_git_artifacts.py
  - scripts/pre-push
  - scripts/test_check_git_artifacts.py
---

## Decided
- The five CASIA `1241-P16.wptt` … `P20.wptt` files total only about 222 KiB, but are binary sample data, not source. Keep them untracked under `data/` (or `DOCUMENT_SYNTH_ASSET_ROOT/data/`) and document the official WPTT2.1-Test ZIP and local SHA-256 hashes.
- CASIA's academic research terms are not a blanket redistribution or commercial license. Review rights before embedding WPTT samples in a cloud training image or releasing derivatives.
## Watch out
- The generator's `casia_online` domain consumes these files directly and got 44 usable lines locally; removing them from Git must not remove its data path or imply archived viewer data is needed.
- A `.gitignore` only protects unstaged files. The artifact gate inspects Git's index and reachable objects, so force-adds and committed history cannot silently pass.
## In the code
- `ARTIFACTS.md`: provisioning and rights guidance.
- `document_synth/synth.py`: WPTT loader.
- `scripts/check_git_artifacts.py`: index and history check.
