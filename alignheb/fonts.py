"""Font catalog shared with the existing Hebrew handwriting synthesizer."""
from functools import lru_cache
import hashlib
import io
from pathlib import PurePosixPath

from fontTools.ttLib import TTFont

from document_synth.synth import _font_char_blacklist, _hebrew_font_bytes, _hebrew_font_catalog


@lru_cache(maxsize=1)
def handwriting_fonts():
    hand, _ = _hebrew_font_catalog()
    return [{"id": str(i), "label": PurePosixPath(path).stem, "path": path}
            for i, path in enumerate(hand)]


def font_bytes(font_id):
    try:
        i = int(font_id)
    except (ValueError, TypeError):
        raise ValueError("Invalid font ID") from None
    fonts = handwriting_fonts()
    if i < 0 or i >= len(fonts) or str(i) != str(font_id):
        raise ValueError("Unknown font ID")
    return _hebrew_font_bytes(fonts[i]["path"])


@lru_cache(maxsize=256)
def font_info(font_id):
    data = font_bytes(font_id)
    font = TTFont(io.BytesIO(data), lazy=True)
    try:
        cmap = sorted((font.getBestCmap() or {}).keys())
    finally:
        font.close()
    entry = handwriting_fonts()[int(font_id)]
    return {"id": font_id, "archive_path": entry["path"],
            "sha256": hashlib.sha256(data).hexdigest(), "codepoints": cmap,
            "blacklist": "".join(sorted(_font_char_blacklist(entry["path"])))}
