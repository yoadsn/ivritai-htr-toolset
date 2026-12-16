# Third-party source and assets

The root `LICENSE` grants MIT terms only for source in this repository that
the project contributors own and can license. It does **not** relicense the
vendored ORLI sources, external dependencies, fonts, textures, data, or model
weights.

## Vendored ORLI core

`orli_ft/core/` is based on
[`mittagessen/orli`](https://github.com/mittagessen/orli), pinned to
[`7996f29edeee95aa9279136d204655fde3816ba1`](https://github.com/mittagessen/orli/tree/7996f29edeee95aa9279136d204655fde3816ba1).
The code is copied into this repository, not fetched as a runtime package.

- `fusion.py`, `metrics.py`, `modules/baseline.py`, and
  `modules/optimizer.py` are under the upstream project's Apache
  License 2.0; see [`LICENSES/ORLI-APACHE-2.0.txt`](LICENSES/ORLI-APACHE-2.0.txt).
  The existing per-file copyright notices remain in place.
- `modules/attention.py`, `feed_forward.py`, `fusion_layer.py`,
  `kv_cache.py`, `llama_components.py`, `model_utils.py`, `norms.py`,
  `position_embeddings.py`, `tanh_gate.py`, and
  `transformer.py` carry Meta's BSD-style copyright notices. The pinned
  upstream project identifies that license as BSD-3-Clause; see
  [`LICENSES/TORCHTUNE-BSD-3-CLAUSE.txt`](LICENSES/TORCHTUNE-BSD-3-CLAUSE.txt).
- `modules/__init__.py` and `assets/anchors.json` match the pinned upstream
  blobs; `fusion.py`, `metrics.py`, `modules/transformer.py`, and
  `core/__init__.py` differ. Modified source files have local change notices.

Other Python dependencies are installed separately via `pyproject.toml`
and `uv.lock`, not vendored here. Binary font, photo, dataset, and model
assets are **not** distributed in Git; consult `ARTIFACTS.md` and each
upstream's terms before obtaining or redistributing them.
