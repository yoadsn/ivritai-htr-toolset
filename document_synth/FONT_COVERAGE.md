# Hebrew handwriting font coverage

Run `python -m document_synth.font_coverage` to inspect the local
`hebrew-fonts.zip`, or add `--json` for a machine-readable per-font report.
The audit checks the cmap, whether Pillow's BASIC layout produces a nonempty
glyph mask, and the generator's character blacklist. It does not judge glyph
appearance, contextual shaping or bidirectional ordering.

An audit of the current archive found 231 handwriting faces, of which 112 are
eligible for HTR generation (one regular face per writer, with all Hebrew
letters and no blacklisted letters). Among the 112 eligible faces:

| Character | Coverage issue | Faces |
| --- | --- | ---: |
| ASCII double quote `"` | missing | 3 |
| Hebrew gershayim `״` | missing | 8 |
| ASCII apostrophe `'` | missing | 7 |
| Hebrew geresh `׳` | missing | 8 |
| Each digit `0`–`9` | missing | 1 |
| Hyphen `-` | missing | 1 |
| Period `.` | blacklisted | 5 |
| Comma `,` | blacklisted | 3 |
| Each parenthesis `(` and `)` | blacklisted | 1 |

All other characters in the audit's expected range passed these checks for
every eligible face. Counts describe faces, not distinct writers affected by
any issue; a face may have several gaps. Archive updates can change them.

External corpus input normalizes `״` to ASCII `"` and `׳` to ASCII `'`
before checking font support. Thus, the relevant character for a corpus word
such as `כי״ל` is the ASCII double quote. The following eligible faces lack it:

- `fonts/ohaviyagenut/OHAviyaGenut-Regular.otf`
- `fonts/ohshanigabay/OhShaniGabay-Regular.otf`
- `fonts/ohshaulmoyal/OHShaulMoyal-Regular.otf`

## Rendering fallback

HTR pages and line crops use the selected writer's glyph whenever it is
usable. For a missing, blank, blacklisted or unrenderable glyph in the expected
range, they substitute one glyph from a handwriting donor at the same font
size and baseline. Line fitting and ink measurement use the same substitution
as rendering. External corpus targets retain the substituted character in its
normalized form (for example, `כי"ל`).

The renderer assigns one donor per character for a writer split. It chooses
the first usable font in archive-path order among training writers, then
considers held-out writers only for characters no training font can supply.
With the current archive and default split, **OH AdiLeon Regular** covers the
entire expected range, so no held-out donor is needed.

Glyph fallback is separate from bidirectional ordering. The visual-order code
still treats comma-separated digit groups as separate runs.
