# Document Vision Lab

Modular monorepo for synthetic document pages, InkSep ink recovery, a Hebrew-finetuned
ORLI line model, and a unified **local development workbench**. The deployed ORLI
server is an inference-only consumer of a versioned model artifact, not of the
generator, InkSep, the viewer, or the donation website.

## Dependency boundaries

```text
document_synth ──────> ink_sep training ──> InkSep checkpoints ──> ONNX/WebGPU export
      │
      └──────────────> orli_ft training ──> ORLI checkpoint ──> pipeline ──> HTTP server
                                                     │             │
donated sample-page/1.0 JSON + photo ────────────────┘             │
workbench ───────────────────────> generator, InkSep, ORLI evaluation and pipeline
```

An arrow means *uses*. The ORLI inference branch (`orli_ft/model.py`,
`core/`, `seam_polygon.py`, `pipeline.py`, `server.py`) has no `document_synth`
or `ink_sep` import. `orli_ft/donated_align.py` is a **development integration**:
it uses generator font helpers for visual previews, and is not copied into the
inference image. Alignment and unlabeled cutouts share the same ORLI checkpoint.

| Area | Source | Entry point |
| --- | --- | --- |
| Synthetic documents / fonts / textures | `document_synth/` | `document_synth.synth.generate_full_page` |
| InkSep Stage 1/2 & ONNX WebGPU export | `ink_sep/` | `python -m ink_sep.train`, `python -m ink_sep.train_stage1`, `python -m ink_sep.export_onnx` |
| InkSep GCP training job | `inksep/gcp-train/` | `inksep/gcp-train/train` (submit incurs cloud costs) |
| ORLI finetuning + inference | `orli_ft/` | `python -m orli_ft.train`, `python -m orli_ft.pipeline` |
| L4 server + packaged artifact | `orli_ft/server.py`, `orli_ft/package.py` | `python -m orli_ft.server` |
| Unified local UI | `workbench/` | `python -m workbench.viewer --port 8002` |
| Historical prototypes | `archive/` | Not active dependencies |

Compatibility imports (`ink_sep.synth`, `ink_sep.page3d`, `ink_sep.math_render`,
`ink_sep.viewer`) and `python -m ink_sep.viewer` remain available while external
scripts migrate; new code should use `document_synth` and `workbench`.

## Local development

```bash
uv sync --extra workbench
uv run --extra workbench python -m workbench.viewer --port 8002
uv run --extra workbench python -m unittest ink_sep.test_synth ink_sep.test_model_and_train \
  ink_sep.test_stage1 ink_sep.test_cloud_train ink_sep.test_orli_viewer \
  orli_ft.test_orli_ft workbench.test_boundaries -q
```

Open <http://127.0.0.1:8002/>. The `#donated-align` and `#line-cutouts` tabs
use the same ORLI model. See [InkSep design](ink_sep/ARCHITECTURE_AND_HARNESS.md),
[ONNX/WebGPU export](ink_sep/WEB_EXPORT.md),
[GCP training](inksep/gcp-train/README.md), and
[ORLI training/server](orli_ft/README.md) for project-specific commands.
`uv sync` alone installs generator dependencies. Select `--extra inksep`,
`--extra orli-infer`, `--extra orli-train`, or `--extra workbench` for a
component; `--extra onnx` adds the ONNX export toolchain. For example,
`uv run --extra inksep --extra onnx python -m ink_sep.export_onnx`.
The root is a local environment manifest, not a wheel that bundles all
source trees: the CUDA images copy only their chosen source modules.
No GCP deployment or paid run occurs during local tests.

## Data and releases

See [local artifact inventory and acquisition](ARTIFACTS.md) before setting up
training or publishing anything. Run `python3 scripts/check_git_artifacts.py`
before committing/pushing; install the optional local push gate with
`git config core.hooksPath scripts`. This checks indexed and reachable
historical blobs (including reflogs), not just `.gitignore`. A forced
`git add -f` cannot bypass the check, but Git hooks are local and can be
disabled: enforce the same script in remote CI for a shared repository.

The Hebrew font ZIP, CASIA WPTT trajectories (`data/1241-P*.wptt`), real
sample photos, donation-site uploads, training runs, ONNX binaries, and
ORLI artifacts are **local inputs or outputs**, not source files in Git.
The generator's `casia_online` domain still uses the WPTT files; deleting
the retired CASIA *viewer* does not remove that data dependency. Set
`DOCUMENT_SYNTH_ASSET_ROOT` for a directory holding `hebrew-fonts.zip` and
`data/`; `DOCUMENT_SYNTH_REAL_PAGE` and `DOCUMENT_SYNTH_WILD_DIR` optionally
override local visual probes. Set `ORLI_DONATED_DIR` to inspect a local
donation-site export. Do not publish contributor images or font archives
 without checking their licenses and consent. Font and texture manifests
 record provenance; vendored ORLI code retains separate upstream license terms
 and notices in `THIRD_PARTY_NOTICES.md` and `LICENSES/`.

`orli_ft.package` writes a manifest with model SHA256 and schemas
`sample-page-aligned/1.0` and `line-cutouts/1.0`. Model weights and the
runtime container should be versioned/published separately from Git.
 Publishing the GCP Dockerfile publishes only build instructions, not the
 built image or locally supplied assets. Building and distributing that
 training image would require a separate rights and consent review because
 its build context includes training assets. The inference image copies only
 ORLI runtime code and its selected artifact.

 Asset-dependent tests skip when their local font, archive, or texture packs
 are absent from a source-only checkout. If part of a manifest-based pack is
 installed, the tests fail rather than silently skip; see `ARTIFACTS.md` for
 provisioning details. No placeholder fonts are used for glyph-coverage tests.
