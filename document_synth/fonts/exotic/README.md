# Exotic & Dead-Language / Conlang Font Pack

Curated **SIL Open Font License 1.1** font pack providing unseen script geometries
(spiky conlangs, calligraphic Elvish, ancient wedges, angular runes, shorthand, and
pictographic bronze-age scripts) as an extra script-agnosticism augmentation and
zero-shot out-of-distribution evaluation dimension for `InkSepUNet`.

## Splits (`manifest.json`)

The 15 fonts are strictly split by **script** with zero overlap between `train` and `holdout`:

- **`train` (11 fonts, 9 scripts)** — used during v7+ training (`--exotic-split train`) and Synth Lab (`domain="exotic_scripts"`):
  - **Conlangs**: `Klingon-pIqaD-HaSta.ttf`, `Klingon-pIqaD-vaHbo.ttf` (Klingon *pIqaD*, CSUR `U+F8D0–U+F8F9`), `AlcarinTengwar-Regular.ttf`, `TengwarNenya.ttf` (Tolkien Tengwar, CSUR `U+E000–U+E07F`), `NotoSansShavian-Regular.ttf` (Shavian)
  - **Dead / Historical**: `NotoSansCuneiform-Regular.ttf` (Cuneiform), `NotoSansRunic-Regular.ttf` (Runic), `NotoSansPhoenician-Regular.ttf` (Phoenician), `NotoSansImperialAramaic-Regular.ttf` (Imperial Aramaic), `NotoSansOgham-Regular.ttf` (Ogham), `NotoSansDuployan-Regular.ttf` (Duployan shorthand)
- **`holdout` (4 fonts, 4 completely unseen scripts)** — reserved strictly for zero-shot OOD script evaluation (`SynthConfig(domain="exotic_scripts", exotic_split="holdout")`):
  - `NotoSansLinearB-Regular.ttf` (Mycenaean Linear B)
  - `NotoSansEgyptianHieroglyphs-Regular.ttf` (Egyptian Hieroglyphs)
  - `NotoSansGlagolitic-Regular.ttf` (Old Church Slavonic Glagolitic)
  - `NotoSansGothic-Regular.ttf` (Wulfila Gothic)

## Provenance & Verification

Every file's `source_url`, `license`, `license_url`, `sha256`, and verified non-tofu `charset`
are stored in `manifest.json`. Because all fonts are SIL OFL 1.1 (not licensed OS system
fonts), this folder can be provisioned on a training machine after verifying the manifest hashes.
