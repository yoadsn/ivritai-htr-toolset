# Photographic surrounds

`photos_public_domain/manifest.json` records each source image, its page and
download URL, the site's public-domain statement, SHA-256, and source-image
split. The original images are kept unmodified. Fabric's original manifest is
also retained for provenance; the top-level manifest defines the active split.

`SynthConfig.texture_split` selects `train` (default), `holdout`, or `off`.
Where a scene has a surround, 35% of those surrounds use a photograph from
the selected split; the rest remain procedural. Cropping, orientation,
brightness, page geometry, shadows, and camera degradation vary per scene.
Surround pixels are distractors, not textual ink. The split is by image, not
crop: don't move variants or crops of a source image across splits.

The existing fixed validation examples and snapshot probes explicitly use
`off` so earlier run comparisons remain meaningful. To test the new photo
domain, generate separate labeled scenes with `texture_split="holdout"`;
do not treat training-image crops as an independent test. The single glass
source has no held-out glass counterpart. Copy this directory and the manifest
to the training machine before enabling photos. The trainer accepts
`--texture-split off` for procedural-only runs.
