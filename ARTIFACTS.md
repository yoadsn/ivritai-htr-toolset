# Local artifacts (not part of the source repository)

All paths below are relative to the repository root unless stated otherwise.
Copy `.env.example` to the gitignored `.env` for machine-specific model and
donation paths; never commit the filled-in file. Shell scripts load it locally;
export its values before running the Python training control CLI.
Keep the source checkout free of committed model weights, datasets, photos,
font binaries and generated outputs. A clone does not contain these files.
Do not use `git add -f` for them. Run `python3 scripts/check_git_artifacts.py`
before pushing; `git config core.hooksPath scripts` installs the local
pre-push hook. GitHub/remote CI should run the same check; hooks are not
server-side enforcement.

| Artifact | Local location / acquisition | Decision |
| --- | --- | --- |
| CASIA online page strokes | `data/1241-P16.wptt` through `1241-P20.wptt`, or `${DOCUMENT_SYNTH_ASSET_ROOT}/data/` with the same filenames. Extract these *members* from the official [WPTT2.1-Test archive](https://nlpr.ia.ac.cn/databases/Download/Online/WPTTData/WPTT2.1-Test.zip), linked on the [CASIA downloads page](https://nlpr.ia.ac.cn/databases/handwriting/Download.html). | Binary samples, 39–55 KiB each (~222 KiB together), not committed. Needed for real `casia_online` generator strokes; not needed for ORLI inference. Five local files supplied 44 usable lines. Check the [CASIA conditions](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html): academic research is free under terms, commercial use requires licensing; do not redistribute extracts or training images containing them without permission. |
| Other CASIA viewer inputs | `data/1241-P16.dgrl` … `1241-P20.dgrl`, `data/1241-f.gnt`, `data/1241.pot`. See [viewer provenance](archive/casia-viewer/README.md) and [official downloads](https://nlpr.ia.ac.cn/databases/handwriting/Download.html). | Optional archived viewer data; never Git. DGRL from HWDB2.1Test, GNT from Gnt1.1Test, POT from Pot1.1Test. Not required for generator WPTT domain. |
| Hebrew font collection | `${DOCUMENT_SYNTH_ASSET_ROOT:-repo root}/hebrew-fonts.zip` (local file ~61 MiB); optional `DOCUMENT_SYNTH_ASSET_ROOT` must also hold `data/`. | Source/download and redistribution license **not established**. Provision privately from a rights-cleared collection; do not publish the archive or assume the contents share a single license. |
| Curated math and exotic fonts | `document_synth/fonts/math/*.ttf`, `document_synth/fonts/exotic/*.ttf` and other font binaries in `document_synth/fonts/`. Individual source URLs, SHA-256 and licenses: [math manifest](document_synth/fonts/math/manifest.json), [exotic manifest](document_synth/fonts/exotic/manifest.json). | Local binaries; manifests are source. Fetch/extract each from its listed URL, verify hash, preserve train/holdout script split and license notices. Check each upstream license before repackaging. System fonts are machine-dependent. |
| Photographic surrounds | `document_synth/textures/photos_public_domain/` (~78 MiB locally). [Manifest](document_synth/textures/photos_public_domain/manifest.json) gives source page, image URL, SHA-256, and split for every image. | Download individually; leave binaries untracked and preserve splits. Review provenance terms before putting them in a container or release. Procedural surrounds work without them. |
| Real visual probes and donated images | `ink_sep/in_the_wild/` (including the baseline `0_p1.jpg`), and local donation export pointed to by `ORLI_DONATED_DIR`; `DOCUMENT_SYNTH_REAL_PAGE`/`DOCUMENT_SYNTH_WILD_DIR` override probe paths. Add new probe images directly to `ink_sep/in_the_wild/`; a manifest entry is optional. | Local-only; public source and contributor consent not established. Do not commit, share, or bundle in a registry image without review. Not training labels. |
| ORLI published base weights | `ORLI_BASE_WEIGHTS=/absolute/path/to/orli_base.safetensors`. Obtain via `kraken get 10.5281/zenodo.20558179` as described in [the archived setup](archive/orli-comparison/README.md); it prints the Kraken/HTRMoPo cache directory. | Cache outside Git. For this published weight version, archived ORLI comparison pins upstream commit `7996f29` and `bf16-true`. Check upstream model terms before redistribution. |
| ORLI finetune and serving artifact | `orli_ft/runs/<run>/checkpoints/*.safetensors`; package with `python -m orli_ft.package` into `dist/orli-v2-cutout/` (`model.safetensors`, `config.json`, `manifest.json`, inference Dockerfile). | Locally produced; no public URL for these custom weights. `manifest.json` records model SHA-256. Publish separately as a versioned model artifact only after rights review; inference image embeds selected artifact, not generator assets. |
| InkSep training and web models | `ink_sep/runs/<run>/checkpoints/*.pt`, snapshots under `ink_sep/runs/`, and `ink_sep/web_demo/models/*.onnx`. Cloud image expects `ink_sep/runs/20261209_stage1_v1_ink_region_convnext/checkpoints/best.pt`; see [Dockerfile](inksep/gcp-train/Dockerfile). | Locally trained/generated; no canonical public download. ONNX models are exported from selected checkpoints. Keep all binaries and snapshots out of Git; version/publish separately after reviewing the training inputs. |
| Archived outputs, feedback, run specs | `archive/hebrew_bezier/example_checked/`, `archive/orli-comparison/outputs/`, `ink_sep/feedback/`, `orli_ft/feedback/`, `inksep/gcp-train/runspecs/`. | Generated and sometimes user-provided; never commit without an explicit separate review. |

The five locally checked WPTT SHA-256 digests (compare after extracting
individual members from the official archive):

```text
1241-P16.wptt  5ecb3996d7f3f32af9c66c90257bb04dd29f13e04fcac7cc9f47250de12e76af
1241-P17.wptt  531cb4306cae84967ed10747646a49ab5747b0386620270cce24d6e87dfaf615
1241-P18.wptt  16b61ddcad73b29f4db2249b32d5782497a76c04200ecf8b36c1f47369dbfbba
1241-P19.wptt  f2792fbcb194fd4c55253e8f4dc0f3e291290830bf816c6eca2d583234d5aabf
1241-P20.wptt  58d3c42c5a6759332804aa288faad5181f4cc62ba8d8edffe02c97087a76fcae
```

**Container boundary:** `inksep/gcp-train/Dockerfile` deliberately copies
`data/`, `hebrew-fonts.zip`, local photos and fonts inside
`document_synth/`, `ink_sep/in_the_wild/` and a Stage 1 checkpoint. Its
`.dockerignore` is a build allowlist, *not* a rights filter. Do not deploy or
publish that image until CASIA licensing, font provenance and photo consent
are resolved. The ORLI inference Dockerfile copies only runtime source and
the chosen packaged model, which still needs its own release review.
