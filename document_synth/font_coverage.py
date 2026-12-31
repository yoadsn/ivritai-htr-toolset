"""Audit handwriting font glyphs used by the Hebrew HTR generator.

Run ``python -m document_synth.font_coverage`` for a per-character and per-font
report, or add ``--json`` for machine-readable output. This is a coverage
probe, not a visual assessment of glyph shape or bidirectional text layout.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json

from fontTools.ttLib import TTFont
from PIL import ImageFont

from document_synth.htr_font import glyph_issue
from document_synth.htr_lines import HTR_FONT_CHARS, eligible_hebrew_fonts
from document_synth.synth import _font_char_blacklist, _hebrew_font_bytes, _hebrew_font_catalog


# The generator normalizes Hebrew punctuation to ASCII for external corpora,
# but mixed tokens can use geresh directly. Report both original characters too.
EXPECTED_CHARS = HTR_FONT_CHARS


def inspect_font(data: bytes, blacklist: frozenset[str], chars: str = EXPECTED_CHARS) -> dict[str, str]:
    """Return issues by character: missing cmap, blank glyph, blacklist or error."""
    with TTFont(io.BytesIO(data), lazy=True) as tt:
        cmap = tt.getBestCmap() or {}
    font = ImageFont.truetype(io.BytesIO(data), 48, layout_engine=ImageFont.Layout.BASIC)
    issues = {}
    for char in chars:
        issue = glyph_issue(font, cmap, blacklist, char)
        if issue:
            issues[char] = issue
    return issues


def audit_fonts() -> dict:
    hand, _ = _hebrew_font_catalog()
    if not hand:
        raise RuntimeError("Hebrew handwriting font archive unavailable or empty")
    eligible = {f["path"] for f in eligible_hebrew_fonts()}
    fonts = []
    for path in hand:
        try:
            issues = inspect_font(_hebrew_font_bytes(path), _font_char_blacklist(path))
            fonts.append({"path": path, "eligible": path in eligible, "issues": issues})
        except Exception as exc:
            fonts.append({"path": path, "eligible": path in eligible, "error": str(exc)})
    return {"expected_chars": EXPECTED_CHARS, "fonts": fonts}


def print_report(report: dict) -> None:
    fonts = report["fonts"]
    print(f"Handwriting fonts: {len(fonts)}; HTR eligible: {sum(f['eligible'] for f in fonts)}")
    print("Coverage includes cmap, nonempty Pillow BASIC glyph, and generator blacklist.")
    print('External corpus normalizes ׳/״ to ASCII apostrophe/quote before font filtering.')
    for label, selected in (("all", fonts), ("HTR eligible", [f for f in fonts if f["eligible"]])):
        checked = [f for f in selected if "issues" in f]
        print(f"\nCharacters with issues ({label}; {len(checked)} checked):")
        for char in report["expected_chars"]:
            counts = Counter(f["issues"][char] for f in checked if char in f["issues"])
            if counts:
                print(f"  {char!r} U+{ord(char):04X}: " + ", ".join(
                    f"{reason}={count}" for reason, count in sorted(counts.items())
                ))
    print("\nPer-font issues:")
    for font in fonts:
        marker = " [HTR eligible]" if font["eligible"] else ""
        if "error" in font:
            print(f"  {font['path']}{marker}: ERROR {font['error']}")
        elif font["issues"]:
            issues = ", ".join(f"{char!r} U+{ord(char):04X}={reason}"
                               for char, reason in font["issues"].items())
            print(f"  {font['path']}{marker}: {issues}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Output full machine-readable report")
    args = parser.parse_args()
    report = audit_fonts()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
