# Synthetic document pages

Canonical generator: `document_synth.synth.generate_full_page` and
`SynthConfig`. Produces degraded RGB pages, foreground ink and skeleton
masks, distractor/page masks, and optionally ordered curved baselines.
`page3d.py` and `math_render.py` are generator internals, not model code.
`ink_sep.synth` is a compatibility alias to the **same module object**.

The font/texture manifests live under `document_synth/fonts/` and
`document_synth/textures/`; most actual binaries are gitignored local assets.
The Hebrew ZIP and CASIA WPTT files are looked up under the repository root
by default, or under `DOCUMENT_SYNTH_ASSET_ROOT`. This asset root must contain
`hebrew-fonts.zip` and `data/1241-P*.wptt` for full domain coverage.
`DOCUMENT_SYNTH_REAL_PAGE` and `DOCUMENT_SYNTH_WILD_DIR` configure visual
probes (not training labels). Train/holdout splits are defined in the
manifests; preserve those splits when provisioning a remote machine.
For official download locations, hashes and distribution restrictions, see
[the artifact inventory](../ARTIFACTS.md). In particular, WPTT is CASIA
binary sample data, not code, even though the five selected files are small.

The generator never imports InkSep or ORLI. Its public contract is tested by
`ink_sep.test_synth` and the ORLI training tests.
