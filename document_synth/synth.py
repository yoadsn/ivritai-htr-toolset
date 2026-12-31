"""Synthetic document-page patch generator for learned perceptual ink separation.

Generates paired (degraded RGB raster, clean foreground textual ink alpha_gt,
Gaussian centerline skel_gt, hard-negative media distractor_gt) patches with
explicit domain controls so users can inspect weak points and collect feedback.

Option A Visual Rule (Purely Visual Textual Signal vs. Coincidental Media):
- KEEP (alpha_gt = 1): All foreground textual ink & hand-drawn marks on paper
  (handwriting, annotations/diagrams, printed headers/titles, table column
  headings, stamped text, adjacent-page text).
- REMOVE (alpha_gt = 0, distractor_gt = 1): All coincidental physical/digital
  media (paper grain, shadows, rulings, grids, table grid lines, decorative
  rules, stamp box frames & dotted leaders, highlighter washes, bleed-through,
  stains/creases, desk/fabric/floral surrounds, fingers, binder holes, spiral
  coils, UI chrome, QR/barcodes, corner icons, page-edge seams).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import glob
import io
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import struct
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_propagation,
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
)
from skimage.morphology import skeletonize

from document_synth.crossouts import (
    CROSSOUT_MODES, CROSSOUT_STYLES, draw_crossout, draw_replacement, plan_crossout,
)
from document_synth.htr_font import draw_htr_text
from document_synth.overcrops import word_ink_points
from document_synth.page3d import BG_DEPTH_MODES, PAGE_3D_MODES, render_page_3d

ROOT = Path(__file__).resolve().parent.parent
ASSET_ROOT = Path(os.environ.get("DOCUMENT_SYNTH_ASSET_ROOT", ROOT)).expanduser()
HEBREW_ZIP = ASSET_ROOT / "hebrew-fonts.zip"
DATA_DIR = ASSET_ROOT / "data"
IN_THE_WILD_DIR = Path(
    os.environ.get("DOCUMENT_SYNTH_WILD_DIR", ROOT / "ink_sep" / "in_the_wild")
).expanduser()
REAL_PAGE = Path(os.environ.get("DOCUMENT_SYNTH_REAL_PAGE", IN_THE_WILD_DIR / "0_p1.jpg")).expanduser()
TEXTURE_DIR = Path(__file__).resolve().parent / "textures" / "photos_public_domain"
EXOTIC_FONT_DIR = Path(__file__).resolve().parent / "fonts" / "exotic"

DOMAINS = (
    "mixed",
    "hebrew_hand",
    "hebrew_all",
    "multiscript",
    "math_notes",
    "exotic_scripts",
    "casia_online",
    "asemic",
    "digital_notes",
    "pure_negative",
)
PENS = ("auto", "ballpoint", "gel", "fountain", "graphite", "faint_pencil", "stylus")
STROKE_SCALES = ("auto", "micro", "fine", "medium", "thick")
RULINGS = (
    "auto",
    "ruled",
    "ruled_hard",
    "ruled_hanging",
    "grid",
    "dense_grid",
    "printed_table",
    "shaded_bands",
    "index_card",
    "dots",
    "blank",
)
BLEEDS = ("auto", "off", "light", "strong", "heavy")
CURLS = ("auto", "off", "mild", "strong")
CLUTTERS = (
    "auto",
    "off",
    "floral_desk",
    "stationery_cover",
    "woven_fabric",
    "binder_stacked",
    "printed_furniture",
    "stains_creases",
    "finger_shadow",
    "ui_chrome",
    "all_clutter",
)
ANNOTATIONS = ("auto", "off", "on")
MARGINALIA_MODES = ("off", "auto", "on")
DEGRADES = ("auto", "off", "mild", "heavy", "clean_digital", "crisp_scan")
COMPOSITIONS = (
    "patch",
    "auto",
    "page_on_surround",
    "sparse_partial",
    "full_dense",
    "two_page_spread",
    "digital_screen",
)

PRINTED_HEBREW_HEADERS = [
    "רישום מעקב טיפולים",
    "רשימת תאריכים והערות",
    "כסלו תרצ\"ט",
    "יום שלישי",
    "יום רביעי",
    "מצלומי משק משואות",
    "תאריך",
    "תמונה מס׳",
    "הענף",
    "הנושא:",
    "הערות כלליות",
    "מספר סידורי",
    "סיכום פגישה",
    "מחברת חכמה לכתיבה",
]

PRINTED_LATIN_HEADERS = [
    "December 1938",
    "6 Tuesday",
    "7 Wednesday",
    "Page 14",
    "Date:",
    "Subject:",
    "Ref. No. 402",
    "Notes & Follow-up",
    "Form B-12",
]

# 27 Hebrew letters (including all 5 final forms ך ם ן ף ץ) + 10 digits = 37 classes
SYNTH_CHAR_VOCAB: str = "אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789"
_SYNTH_CHAR_TO_ID: dict[str, int] = {c: i for i, c in enumerate(SYNTH_CHAR_VOCAB)}

_BASE_HEBREW_WORDS = [
    "רעיונות", "תחילתה", "של", "ידידות", "מופלאה", "האם", "גברים", "יכולים",
    "להראות", "את", "החולשה", "שלהם", "הרגע", "הזה", "קורה", "ממש", "בפגישה",
    "אני", "מתמקדת", "פה", "אבל", "הוא", "לא", "עושה", "זה", "בדרך", "אחרת",
    "משכנע", "אותו", "בטלפתיה", "שאין", "סיכוי", "לעקוב", "אחרי", "במצב",
    "מוות", "בעצם", "מה", "שקורה", "מההתחלה", "אדם", "רגיל", "שהרגשות",
    "שלו", "שולטים", "בו", "ברור", "בהתחלה", "נראה", "שזה", "מוציא", "מכלל",
    "שליטה", "ומערער", "החיבור", "לעולם", "החיצוני", "מציע", "לו", "משענת",
    "רגשית", "ומלמד", "לשלוט", "ברגשות", "וכך", "גם", "בכוחות", "האינטימיות",
    "ששניהם", "חולקים", "באה", "כאן", "מעניינת", "מבין", "רוב", "הדברים",
    "שהוא", "מרגיש", "צריך", "להיכנס", "לתוך", "הראש", "ולהבין", "לבד",
    "מעניין", "מאופיינת", "בין", "היתר", "באמפתיה", "גבוהה", "זאת", "תכונה",
    "שלא", "נוטים", "בדרך", "כלל", "לייחס", "לגברים", "כוח", "שעוזר", "להיות",
    "פתוח", "רגשית", "ובגלל", "קל", "יותר", "להיקשר", "לנשים", "בוקר", "טוב",
    "מחשבות", "יומן", "הערות", "פרק", "ראשון", "דוגמה", "כתיבה", "בעיפרון",
]

# Fixed, deduplicated word pool assembled from local transcript sources; the
# generator never reads the original transcripts at runtime.
HEBREW_WORDS = list(dict.fromkeys(
    _BASE_HEBREW_WORDS
    + Path(__file__).with_name("hebrew_words.txt").read_text(encoding="utf-8").splitlines()
))

_BASE_LATIN_WORDS = [
    "notes", "chapter", "draft", "morning", "because", "through", "between",
    "without", "always", "quiet", "light", "paper", "margin", "remember",
    "question", "sketch", "meaning", "pattern", "signal", "surface", "shadow",
    "rhythm", "writing", "around", "before", "simple", "energy", "window",
    "letter", "phrase", "memory", "garden", "motion", "thread", "stream",
    "detail", "reason", "moment", "change", "visual", "bridge", "method",
]

LATIN_WORDS = list(dict.fromkeys(
    _BASE_LATIN_WORDS
    + Path(__file__).with_name("english_words.txt").read_text(encoding="utf-8").splitlines()
))

CYRILLIC_WORDS = [
    "заметки", "утром", "страница", "письмо", "мысли", "свет", "бумага",
    "линия", "время", "вопрос", "пример", "глава", "тетрадь", "почерк",
    "тень", "слово", "текст", "смысл", "рядом", "после", "тихо",
]

GREEK_WORDS = [
    "σημειώσεις", "κεφάλαιο", "σκέψεις", "χαρτί", "γραμμή", "χρόνος",
    "φως", "λόγος", "κείμενο", "μορφή", "ρυθμός", "σελίδα", "γράμμα",
]

GEORGIAN_WORDS = [
    "შენიშვნები", "წერილი", "ფიქრები", "ქაღალდი", "ხაზი", "დრო",
    "სინათლე", "ტექსტი", "გვერდი", "ასო", "სიტყვა", "აზრი",
]

CJK_CHARS = (
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严"
)


HEBREW_MARGINALIA_HEADERS = [
    "רעיונות", "ירושלים", "הערות", "סיכום", "פרק א", "פרק ב", "מבוא",
    "המשך", "שאלה", "תשובה", "נושא", "יומן", "מחשבות", "כסלו", "ניסן",
    "חתור שלחור", "דף יומי", "סעיף א", "הקדמה", "תוכנית", "פגישה",
]
HEBREW_INTERLINEAR = [
    "לא רק", "אלא", "גם", "אבל", "מגביר", "מאוד", "בעיקר", "כאן",
    "עוד", "למשל", "רק", "לא", "כן", "כלומר", "או", "שוב", "(??)", "כן/לא",
]
HEBREW_FOLIOS = [
    "דף א", "דף ב", "דף ג", "דף ח", "יב:", "יד:", "כו:", "לב:", "מא:",
    "17", "24", "42", "12", "1938", "עמ 4", "עמ 12", "סעיף 3",
]
HEBREW_MARGIN_NOTES = [
    "חשוב", "ראה כאן", "לבדוק", "הערה", "נב:", "שים לב", "עיין",
    "השוואה", "מקור", "להוסיף", "תזכורת", "ברור", "ספק", "מפתח",
]
LATIN_INTERLINEAR = [
    "not only", "also", "very", "here", "see p.4", "(?)", "or", "but", "again", "note",
]
LATIN_FOLIOS = ["p. 4", "p. 12", "17", "24", "42", "1938", "Ch. 2", "§3", "12/4"]


@dataclass
class SynthConfig:
    seed: int = 42
    size: int = 384
    domain: str = "mixed"
    pen: str = "auto"
    stroke_scale: str = "auto"
    ruling: str = "auto"
    bleed: str = "auto"
    curl: str = "auto"
    clutter: str = "auto"
    annotations: str = "auto"
    degrade: str = "auto"
    composition: str = "patch"
    texture_split: str = "train"
    exotic_split: str = "train"
    hard_shadows: bool = True
    page_3d: str = "auto"
    bg_depth: str = "auto"
    allow_surround: bool = True
    return_baselines: bool = False
    return_char_map: bool = False
    marginalia: str = "off"
    layout: str = "off"
    allow_curl_rot90: bool = True
    crossouts: str = "off"
    crossout_style: str = "auto"
    crossout_rate: float = 0.18  # Fraction of body lines eligible for a deletion when enabled.

    def validate(self) -> "SynthConfig":
        if self.size not in (256, 384, 512):
            raise ValueError(f"Unsupported size: {self.size}")
        checks = (
            ("domain", self.domain, DOMAINS),
            ("pen", self.pen, PENS),
            ("stroke_scale", self.stroke_scale, STROKE_SCALES),
            ("ruling", self.ruling, RULINGS),
            ("bleed", self.bleed, BLEEDS),
            ("curl", self.curl, CURLS),
            ("clutter", self.clutter, CLUTTERS),
            ("annotations", self.annotations, ANNOTATIONS),
            ("degrade", self.degrade, DEGRADES),
            ("composition", self.composition, COMPOSITIONS),
            ("page_3d", self.page_3d, PAGE_3D_MODES),
            ("bg_depth", self.bg_depth, BG_DEPTH_MODES),
            ("marginalia", self.marginalia, MARGINALIA_MODES),
            ("layout", self.layout, ("off", "alternating", "a4", "a5", "note", "note_list", "list", "prose_list")),
            ("crossouts", self.crossouts, CROSSOUT_MODES),
            ("crossout_style", self.crossout_style, CROSSOUT_STYLES),
        )
        for name, val, allowed in checks:
            if val not in allowed:
                raise ValueError(f"Unsupported {name}: {val!r}")
        if self.texture_split not in ("train", "holdout", "off"):
            raise ValueError(f"Unsupported texture_split: {self.texture_split!r}")
        if self.exotic_split not in ("train", "holdout", "off"):
            raise ValueError(f"Unsupported exotic_split: {self.exotic_split!r}")
        if not 0.0 <= self.crossout_rate <= 1.0:
            raise ValueError("crossout_rate must be between 0 and 1")
        return self


# Per-font character blacklist (default empty) so every handwriting font stays in the pool
# while skipping only characters that render as .notdef tofu boxes or empty blanks in that face.
# Keys match normalized lowercase substrings of the font filename/archive path.
FONT_CHAR_BLACKLIST: dict[str, frozenset[str]] = {
    "alemnewemanuelfeleke": frozenset("0123456789'"),
    "ohaviyagenut": frozenset("\"'"),
    "ohdvirrahamim": frozenset("/"),
    "oheitanrosenzweig": frozenset("/"),
    "oheyalmeirberkowitz": frozenset(".,"),
    "ohinbarhaiman": frozenset("()/"),
    "ohlivnatlevi": frozenset("'"),
    "ohmaayanidan": frozenset("."),
    "ohmattyweiss": frozenset("בגדהוזחיךכםמןנסעפצקרשת.,:-"),
    "ohmoshebaron": frozenset(".,"),
    "ohnivraviv": frozenset("ירת.,:"),
    "ohnoytiferetzafrani": frozenset("בגדהוזחיךכםמןנסעפקרת0123456789.,:-\"/"),
    "ohomrischwartz": frozenset("'"),
    "ohshanigabay": frozenset("\"'"),
    "ohshaulmoyal": frozenset("-\"'"),
    "ohshayshamriz": frozenset("."),
    "ohsivanweil": frozenset("'"),
    "ohzivpepeshapira": frozenset(".,"),
}

_HEBREW_ALPHABET: tuple[str, ...] = tuple(chr(c) for c in range(0x05D0, 0x05EB))


def _font_char_blacklist(font_name: str) -> frozenset[str]:
    """Return blacklisted characters for a font path/name (empty by default)."""
    if not font_name:
        return frozenset()
    norm = font_name.lower().replace(" ", "").replace("_", "").replace("-", "")
    out: set[str] = set()
    for key, chars in FONT_CHAR_BLACKLIST.items():
        if key in norm:
            out.update(chars)
    return frozenset(out)


def _filter_blacklisted_chars(text: str, blacklist: frozenset[str]) -> str:
    """Strip blacklisted characters from text while collapsing redundant spaces."""
    if not blacklist or not text:
        return text
    cleaned = "".join(ch for ch in text if ch not in blacklist)
    return " ".join(cleaned.split())


@lru_cache(maxsize=1)
def _hebrew_font_catalog() -> tuple[list[str], list[str]]:
    if not HEBREW_ZIP.is_file():
        return [], []
    hand, other = [], []
    with zipfile.ZipFile(HEBREW_ZIP) as zf:
        for name in sorted(zf.namelist()):
            if name.startswith("__MACOSX") or not name.lower().endswith((".ttf", ".otf")):
                continue
            low = name.lower()
            if "handjet" in low or "colored" in low or "oh_alemnewemanuelfeleke" in low:
                # Skip pixel/emoji-color fonts and the corrupt OTF duplicate of AlemnewEmanuelFeleke
                # that raises OSError('array allocation size too large') in Linux Pillow 11.1;
                # the clean TTF version (Oh AlemnewEmanuelFeleke-Regular.ttf) stays in the pool.
                continue
            if any(tok in low for tok in ("/oh", "hand", "yad", "ktav", "script", "gveret", "amatic", "dana")):
                hand.append(name)
            else:
                other.append(name)
    return hand, other


@lru_cache(maxsize=1)
def _printed_hebrew_fonts() -> list[str]:
    """Clean printed Hebrew sans/serif fonts used for printed form headers, table headings, stamps, and hebrew_all."""
    _, other = _hebrew_font_catalog()
    preferred = [
        n for n in other
        if any(tok in n.lower() for tok in ("alef", "arimo", "assistant", "frankruhl", "heebo", "rubik", "notosans", "david", "miriam", "secular", "varela"))
        # These decorative Rubik faces create enormous text-mask allocations
        # in FreeType/Pillow for ordinary Hebrew headers on Linux.
        and ("rubik" not in n.lower() or "/rubik/" in n.lower())
    ]
    return preferred or other


@lru_cache(maxsize=64)
def _hebrew_font_bytes(name: str) -> bytes:
    with zipfile.ZipFile(HEBREW_ZIP) as zf:
        return zf.read(name)


@lru_cache(maxsize=1)
def _system_font_catalog() -> dict[str, list[str]]:
    """Use only project-owned font assets, never host OS fonts.

    Keep the selection stable across macOS, Windows and Linux. The Hebrew
    archive is handled separately by _hebrew_font_catalog().
    """
    font_dir = Path(__file__).resolve().parent / "fonts"
    all_paths = sorted(str(p) for p in font_dir.rglob("*") if p.suffix.lower() in (".ttf", ".ttc", ".otf"))

    def pick_exact_or_substr(
        substrs: tuple[str, ...],
        exact_stems: tuple[str, ...] = (),
        exclude_substrs: tuple[str, ...] = (),
    ) -> list[str]:
        out = []
        for p in all_paths:
            low = Path(p).name.lower()
            stem = Path(p).stem.lower()
            if any(ex in low for ex in exclude_substrs):
                continue
            if stem in exact_stems or any(s in low for s in substrs):
                out.append(p)
        return out

    def verify_script_glyphs(paths: list[str], sample_chars: str) -> list[str]:
        """Keep only fonts that actually render distinct, non-empty glyphs (rejects .notdef tofu & blanks)."""
        valid: list[str] = []
        for p in paths:
            try:
                f = ImageFont.truetype(p, 28)
                rendered = []
                for ch in sample_chars[:4]:
                    im = Image.new("L", (40, 40), 0)
                    ImageDraw.Draw(im).text((4, 4), ch, font=f, fill=255)
                    rendered.append(np.asarray(im))
                if all(np.array_equal(rendered[0], x) for x in rendered[1:]):
                    continue
                if float(np.mean(rendered[0] > 30)) < 0.005:
                    continue
                valid.append(p)
            except Exception:
                continue
        return valid

    raw = {
        "latin_hand": (
            pick_exact_or_substr(
                ("architectsdaughter", "indieflower", "patrickhand", "kalam", "caveat", "mynerve", "shadowsintolight", "playpensans"),
            ),
            "Hello",
        ),
        "latin_serif": (
            pick_exact_or_substr(
                ("ebgaramond", "stixtwotext"),
                exclude_substrs=("georgian",),
            ),
            "Hello",
        ),
        "latin_sans": (
            # Never reuse handwriting fonts (e.g. PlaypenSans) in printed-furniture latin_sans;
            # _load_printed_font() uses crisp printed serif/sans fonts only (EBGaramond, STIXTwoText).
            [],
            "Hello",
        ),
        "cyrillic": (
            pick_exact_or_substr(
                ("stixtwotext", "ebgaramond", "caveat", "playpensans"),
                exclude_substrs=("georgian",),
            ),
            "Привет",
        ),
        "greek": (
            pick_exact_or_substr(
                ("stixtwotext", "ebgaramond", "mynerve", "playpensans"),
                exclude_substrs=("georgian",),
            ),
            "Καλημέρα",
        ),
        "georgian": (
            pick_exact_or_substr(("georgian",)),
            "გამარჯობა",
        ),
        "cjk": (
            pick_exact_or_substr(("cjk", "hanunoo")),
            "漢字手寫",
        ),
    }
    return {k: verify_script_glyphs(paths, probe) for k, (paths, probe) in raw.items()}


@lru_cache(maxsize=4)
def _exotic_font_catalog(split: str = "train") -> tuple[dict[str, str], ...]:
    """Load curated SIL OFL dead-language & conlang fonts from document_synth/fonts/exotic/manifest.json."""
    if split == "off":
        return ()
    manifest_path = EXOTIC_FONT_DIR / "manifest.json"
    if not manifest_path.is_file():
        return ()
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries: list[dict[str, str]] = []
    for item in raw:
        if split != "all" and item.get("split") != split:
            continue
        fp = EXOTIC_FONT_DIR / item["file"]
        charset = item.get("charset", "")
        if fp.is_file() and len(charset) >= 8:
            entries.append(
                {
                    "id": str(item["id"]),
                    "script": str(item["script"]),
                    "category": str(item.get("category", "exotic")),
                    "split": str(item["split"]),
                    "file": str(item["file"]),
                    "path": str(fp),
                    "charset": charset,
                }
            )
    return tuple(entries)


@lru_cache(maxsize=1)
def _casia_wptt_lines() -> list[list[list[tuple[int, int]]]]:
    """Load real online handwritten lines from data/1241-P*.wptt."""
    lines: list[list[list[tuple[int, int]]]] = []
    for path in sorted(DATA_DIR.glob("1241-P*.wptt")):
        b = path.read_bytes()
        p = struct.unpack_from("<I", b, 0)[0]
        _, _, n_strokes = struct.unpack_from("<III", b, p)
        p += 12
        strokes = []
        for _ in range(n_strokes):
            cnt = struct.unpack_from("<H", b, p)[0]
            p += 2
            pts = []
            for _ in range(cnt):
                x, y = struct.unpack_from("<HH", b, p)
                p += 4
                pts.append((x, y))
            strokes.append(pts)
        n_lines = struct.unpack_from("<H", b, p)[0]
        p += 2
        for _ in range(n_lines):
            ns = struct.unpack_from("<H", b, p)[0]
            p += 2
            ids = struct.unpack_from("<" + "H" * ns, b, p)
            p += 2 * ns
            nc = struct.unpack_from("<H", b, p)[0]
            p += 2 + 2 * nc
            line_strokes = [strokes[i] for i in ids if i < len(strokes) and len(strokes[i]) >= 2]
            if len(line_strokes) >= 6:
                lines.append(line_strokes)
    return lines


def _load_pil_font(source: str | bytes, px_size: int, *, layout_engine=None) -> ImageFont.FreeTypeFont:
    px_size = max(10, int(round(px_size)))
    kwargs = {"layout_engine": layout_engine} if layout_engine is not None else {}
    if isinstance(source, bytes):
        return ImageFont.truetype(io.BytesIO(source), px_size, **kwargs)
    return ImageFont.truetype(source, px_size, **kwargs)


def _hebrew_visual_text(text: str) -> str:
    """Convert logical Hebrew string (with optional ASCII digits/parens) to LTR visual order for Pillow."""
    trans = str.maketrans("()", ")(")
    vis = []
    for tok in reversed(text.split(" ")):
        if not tok:
            continue
        if tok.isdigit() or all(ord(c) < 128 for c in tok):
            vis.append(tok)
        else:
            vis.append(tok.translate(trans)[::-1])
    return " ".join(vis)


def _sample_hebrew_line(
    rng: np.random.Generator,
    target_chars: int = 34,
    blacklist: frozenset[str] = frozenset(),
) -> str:
    allow_hyphen = "-" not in blacklist
    allowed_digits = [d for d in "0123456789" if d not in blacklist]
    allowed_punct = [p for p in (",", ".", ":", "?", "!") if p not in blacklist]
    allow_parens = "(" not in blacklist and ")" not in blacklist

    if blacklist:
        word_pool = [w for w in HEBREW_WORDS if not any(c in blacklist for c in w)]
        allowed_heb = [c for c in _HEBREW_ALPHABET if c not in blacklist]
    else:
        word_pool = HEBREW_WORDS
        allowed_heb = []

    parts = []
    length = 0
    while length < target_chars:
        r = rng.random()
        if r < 0.06 and parts and allow_hyphen:
            parts.append("-")
            length += 2
        elif r < 0.11 and allowed_digits:
            if len(allowed_digits) == 10:
                num = str(int(rng.integers(1, 99)))
            else:
                nd = int(rng.integers(1, 3))
                num = "".join(allowed_digits[int(rng.integers(0, len(allowed_digits)))] for _ in range(nd))
            parts.append(num)
            length += len(num) + 1
        else:
            if len(word_pool) >= 8:
                w = word_pool[int(rng.integers(0, len(word_pool)))]
            elif allowed_heb:
                # Partial-alphabet font (e.g. memorial fonts with a subset of letters):
                # synthesize natural word-length strings from its supported Hebrew glyphs.
                wlen = int(rng.integers(2, 6))
                w = "".join(allowed_heb[int(rng.integers(0, len(allowed_heb)))] for _ in range(wlen))
            elif word_pool:
                w = word_pool[int(rng.integers(0, len(word_pool)))]
            else:
                break
            if allowed_punct and rng.random() < 0.12:
                w = w + allowed_punct[int(rng.integers(0, len(allowed_punct)))]
            elif allow_parens and rng.random() < 0.06:
                w = f"({w})"
            parts.append(w)
            length += len(w) + 1
    return _hebrew_visual_text(" ".join(parts))


def _sample_latin_line(rng: np.random.Generator, words: list[str], target_chars: int = 34) -> str:
    parts = []
    length = 0
    while length < target_chars:
        w = words[int(rng.integers(0, len(words)))]
        if rng.random() < 0.14:
            w = w.capitalize()
        if rng.random() < 0.10:
            w += str(rng.choice([",", ".", ":", "?", ";"]))
        parts.append(w)
        length += len(w) + 1
    return " ".join(parts)


def _sample_cjk_line(rng: np.random.Generator, target_chars: int = 20) -> str:
    idx = rng.integers(0, len(CJK_CHARS), size=target_chars)
    chars = [CJK_CHARS[int(i)] for i in idx]
    if rng.random() < 0.4:
        pos = int(rng.integers(4, max(5, target_chars - 3)))
        chars.insert(pos, "，")
    return "".join(chars)


def _sample_exotic_line(rng: np.random.Generator, charset: str, script: str, target_chars: int = 26) -> str:
    """Assemble word-grouped text lines from a verified dead-language or conlang glyph inventory."""
    n = len(charset)
    if n == 0:
        return ""
    wide_glyphs = script in ("cuneiform", "egyptian_hieroglyphs", "linear_b")
    word_lo, word_hi = (2, 5) if wide_glyphs else (2, 8)
    parts: list[str] = []
    total = 0
    while total < target_chars:
        wlen = int(rng.integers(word_lo, word_hi + 1))
        idxs = rng.integers(0, n, size=wlen)
        w = "".join(charset[int(i)] for i in idxs)
        parts.append(w)
        total += wlen + 1
    return " ".join(parts)


def _smooth_noise(rng: np.random.Generator, h: int, w: int, scale: float) -> np.ndarray:
    """Fast smooth 2D Gaussian-like noise via upsampling a small random grid."""
    gh = max(2, int(round(h / scale)) + 2)
    gw = max(2, int(round(w / scale)) + 2)
    grid = rng.standard_normal((gh, gw)).astype(np.float32)
    img = Image.fromarray(grid, mode="F").resize((w, h), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    std = float(arr.std())
    return arr / max(std, 1e-5)


def _draw_asemic_foreground(
    rng: np.random.Generator,
    H: int,
    W: int,
    line_ys: list[float],
    line_spacing: float,
    stroke_px: float,
    baselines_out: list[dict] | None = None,
) -> np.ndarray:
    """Procedural oscillatory cursive spline trajectories obeying writing cadence."""
    ss = 2
    img = Image.new("L", (W * ss, H * ss), 0)
    draw = ImageDraw.Draw(img)
    x_h = line_spacing * float(rng.uniform(0.32, 0.48))
    slant = float(rng.uniform(-0.32, 0.32))
    w_draw = max(2, int(round(stroke_px * ss)))

    for base_y in line_ys:
        if rng.random() < 0.08:
            continue
        x = float(rng.uniform(8, 36))
        y_drift = float(rng.uniform(-2.0, 2.0))
        line_anchors: list[tuple[float, float]] = []
        while x < W - 18:
            n_osc = int(rng.integers(3, 10))
            pts = []
            phase = float(rng.uniform(0, 2 * math.pi))
            freq = float(rng.uniform(0.75, 1.35))
            t_total = n_osc * 2 * math.pi
            n_steps = max(24, n_osc * 12)
            word_advance = float(rng.uniform(0.55, 0.95)) * x_h * 0.72
            cx = x
            asc_idx = set(rng.choice(n_osc, size=min(n_osc, int(rng.integers(0, 3))), replace=False).tolist())
            desc_idx = set(rng.choice(n_osc, size=min(n_osc, int(rng.integers(0, 2))), replace=False).tolist())
            for k in range(n_steps):
                t = (k / (n_steps - 1)) * t_total
                osc_i = min(n_osc - 1, int(t / (2 * math.pi)))
                amp_up = x_h * (1.85 if osc_i in asc_idx else 0.75)
                amp_dn = x_h * (1.25 if osc_i in desc_idx else 0.30)
                s = math.sin(t * freq + phase)
                c = math.cos(t * freq * 0.92 + phase)
                dy = (-amp_up * max(0.0, s) + amp_dn * max(0.0, -s))
                dx = (t / (2 * math.pi)) * word_advance + 0.24 * x_h * c - slant * dy
                px = cx + dx
                py = base_y + y_drift + dy + 1.5 * math.sin(0.03 * px)
                pts.append((px * ss, py * ss))
            if len(pts) >= 2:
                draw.line(pts, fill=255, width=w_draw, joint="curve")
                if baselines_out is not None:
                    x_end = pts[-1][0] / ss
                    line_anchors.append((cx, base_y + y_drift + 1.5 * math.sin(0.03 * cx)))
                    line_anchors.append((x_end, base_y + y_drift + 1.5 * math.sin(0.03 * x_end)))
            # Occasional detached diacritic dot or crossbar above word
            if rng.random() < 0.35:
                mx = cx + float(rng.uniform(0.2, 0.8)) * n_osc * word_advance
                my = base_y - x_h * float(rng.uniform(0.95, 1.35))
                if rng.random() < 0.5:
                    r = max(1.5, w_draw * 0.65)
                    draw.ellipse((mx * ss - r, my * ss - r, mx * ss + r, my * ss + r), fill=255)
                else:
                    hl = float(rng.uniform(4, 10)) * ss
                    draw.line(((mx * ss - hl, my * ss), (mx * ss + hl, my * ss)), fill=255, width=w_draw)
            x = (pts[-1][0] / ss) + float(rng.uniform(0.55, 1.35)) * x_h
            y_drift += float(rng.uniform(-1.2, 1.2))
        if baselines_out is not None and len(line_anchors) >= 2:
            arr_pts = np.asarray(line_anchors, dtype=np.float32)
            baselines_out.append({"pts": arr_pts, "flat_y": float(np.median(arr_pts[:, 1])), "rtl": False})

    arr = np.asarray(img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def _draw_casia_foreground(
    rng: np.random.Generator,
    H: int,
    W: int,
    line_ys: list[float],
    line_spacing: float,
    stroke_px: float,
    baselines_out: list[dict] | None = None,
) -> np.ndarray:
    """Replay real CASIA online handwritten lines onto the working canvas."""
    pool = _casia_wptt_lines()
    if not pool:
        return _draw_asemic_foreground(rng, H, W, line_ys, line_spacing, stroke_px, baselines_out=baselines_out)
    ss = 2
    img = Image.new("L", (W * ss, H * ss), 0)
    draw = ImageDraw.Draw(img)
    target_h = line_spacing * float(rng.uniform(0.62, 0.92))
    # Cap CASIA stroke width proportionally to character height so dense CJK glyphs stay legible
    eff_stroke = min(stroke_px, max(1.3, target_h * 0.042))
    w_draw = max(2, int(round(eff_stroke * ss)))

    for base_y in line_ys:
        if rng.random() < 0.08:
            continue
        strokes = pool[int(rng.integers(0, len(pool)))]
        all_pts = np.asarray([pt for st in strokes for pt in st], dtype=np.float32)
        min_x, min_y = all_pts.min(axis=0)
        max_x, max_y = all_pts.max(axis=0)
        h_raw = max(1.0, float(max_y - min_y))
        scale = target_h / h_raw
        # Random horizontal crop start so we don't always show the beginning of the line
        w_scaled = float(max_x - min_x) * scale
        x_shift = float(rng.uniform(-max(0.0, w_scaled - W * 0.75), 24.0))
        y_center = base_y - target_h * 0.45
        for st in strokes:
            pts = [(((x - min_x) * scale + x_shift) * ss, ((y - min_y) * scale + y_center) * ss) for x, y in st]
            if len(pts) >= 2:
                draw.line(pts, fill=255, width=w_draw, joint="curve")
        if baselines_out is not None:
            tx = (all_pts[:, 0] - min_x) * scale + x_shift
            ty = (all_pts[:, 1] - min_y) * scale + y_center
            in_x = (tx >= 0.0) & (tx <= float(W - 1))
            if int(in_x.sum()) >= 4:
                x0 = float(tx[in_x].min())
                x1 = float(tx[in_x].max())
                if x1 > x0 + 8.0:
                    # Estimate gentle baseline along 8 horizontal bins (80th percentile y = bottom baseline of CJK glyphs)
                    edges = np.linspace(x0, x1, 9)
                    bpts = []
                    for bi in range(8):
                        m = in_x & (tx >= edges[bi]) & (tx <= edges[bi + 1] + 1e-3)
                        if int(m.sum()) >= 2:
                            bpts.append([0.5 * (edges[bi] + edges[bi + 1]), float(np.percentile(ty[m], 82))])
                    if len(bpts) >= 2:
                        bpts[0][0] = x0
                        bpts[-1][0] = x1
                        arr_pts = np.asarray(bpts, dtype=np.float32)
                        baselines_out.append({"pts": arr_pts, "flat_y": float(np.median(arr_pts[:, 1])), "rtl": False})
    arr = np.asarray(img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


_RTL_PAREN_TRANS = str.maketrans("()", ")(")
_HTR_DIGIT_RUN = re.compile(r"[0-9]+(?:\.[0-9]+)*")


def _htr_word_to_visual(word: str) -> str:
    """Convert a Hebrew token in an RTL line to the visual order for BASIC Pillow."""
    visual = word.translate(_RTL_PAREN_TRANS)[::-1]
    # The supported mixed forms use ASCII digit runs surrounded by Hebrew
    # letters or punctuation. The runs move right-to-left but digits within
    # each run, including decimal numbers, must still be drawn left-to-right.
    return _HTR_DIGIT_RUN.sub(lambda match: match[0][::-1], visual)


def _sample_mixed_htr_token(rng, supported_chars):
    """Return a Hebrew cue and one mixed, unspaced token using available glyphs."""
    digits = [c for c in "0123456789" if c in supported_chars]
    leads = [c for c in digits if c != "0"]
    if not leads:
        return None

    def number(length):
        return str(rng.choice(leads)) + "".join(rng.choice(digits, size=length - 1))

    geresh = "׳" if "׳" in supported_chars else "'" if "'" in supported_chars else ""
    kinds = ["section", "alphanumeric_id"]
    if "-" in supported_chars:
        kinds.append("hyphenated_id")
    if geresh:
        kinds.append("unit")
    kind = str(rng.choice(kinds))
    letter = str(rng.choice(list("אבגדהור")))
    if kind == "section":
        return "סעיף", number(int(rng.integers(1, 3))) + letter, kind
    if kind == "unit":
        return "אורך", number(int(rng.integers(1, 3))) + "מ" + geresh, kind
    if kind == "hyphenated_id":
        digits_part = number(int(rng.integers(2, 5)))
        token = digits_part + "-" + letter if rng.random() < 0.75 else letter + "-" + digits_part
        return "מספר", token, kind
    return "קוד", number(2) + letter + number(1), kind


def _is_regular_oh_handwriting_font(archive_path: str) -> bool:
    """Distinguish regular handwriting from printed faces in the same OH archive."""
    path = Path(archive_path)
    writer = path.parent.name.lower()
    name = path.stem.lower()
    return (
        writer.startswith("oh") and writer != "oh" and name.endswith("-regular")
        and not any(marker in name for marker in ("dfus", "serif", "graffiti", "stam"))
    )


def _default_htr_spec(seed: int) -> dict:
    """Supply an exact-text writer and body words for standalone crossout pages."""
    hand, _ = _hebrew_font_catalog()
    hebrew = set(_HEBREW_ALPHABET)
    writers = {}
    for path in hand:
        if _is_regular_oh_handwriting_font(path) and not (_font_char_blacklist(path) & hebrew):
            writers.setdefault(Path(path).parent.name, path)
    if not writers:
        raise ValueError("Hebrew handwriting fonts are required for crossout pages")
    rng = np.random.default_rng([seed, 0xC2056])
    font_path = str(rng.choice(list(writers.values())))
    blacklist = _font_char_blacklist(font_path)
    alphabet = hebrew - blacklist
    words = [word for word in HEBREW_WORDS if set(word) <= alphabet]
    if not words:
        raise ValueError(f"No supported Hebrew words for {font_path}")

    def sample_words(line_rng, target_chars):
        count = max(4, int(math.ceil(target_chars / 4)) + 3)
        return line_rng.choice(words, size=count).tolist(), "hebrew_words"

    return {"font_archive_path": font_path, "sample_words_fn": sample_words, "line_spacing_range": (46, 70)}


def _invert_elastic_points(pts: np.ndarray, dx: np.ndarray, dy: np.ndarray, H: int, W: int, n_iter: int = 4) -> np.ndarray:
    """Invert arr_out[y, x] = arr_in[y + dy(y, x), x + dx(y, x)] on an (N, 2) point array."""
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    xo = p[:, 0].copy()
    yo = p[:, 1].copy()
    for _ in range(n_iter):
        ddx = map_coordinates(dx, [np.clip(yo, 0, H - 1), np.clip(xo, 0, W - 1)], order=1, mode="nearest")
        ddy = map_coordinates(dy, [np.clip(yo, 0, H - 1), np.clip(xo, 0, W - 1)], order=1, mode="nearest")
        xo = p[:, 0] - ddx
        yo = p[:, 1] - ddy
    return np.stack([xo, yo], axis=-1).astype(np.float32)


def _render_htr_lines_onto_canvas(
    rng: np.random.Generator,
    canvas: Image.Image,
    H: int,
    W: int,
    ss: int,
    line_ys: list[float],
    line_spacing: float,
    font: ImageFont.FreeTypeFont,
    base_font_px: int,
    stroke_scale: str,
    hang_mode: bool,
    hang_top: bool,
    keep_crisp: bool,
    baseline_y_rel: float | None,
    htr_spec: dict,
    word_boxes: list[tuple[int, int, int, int]],
    raw_font_lines: list[dict],
    baselines_out: list[dict] | None,
) -> list[dict]:
    """Render exact-GT RTL Hebrew lines right-to-left with zero word clipping and full geometry tracking."""
    safe_x0, safe_x1 = htr_spec["safe_x_bounds"]
    sample_words_fn = htr_spec.get("sample_words_fn")
    sample_page_words_fn = htr_spec.get("sample_page_words_fn")
    crossout_mode = htr_spec["crossouts"]
    crossout_rng = htr_spec["crossout_rng"]
    dense_ink = htr_spec["crossout_dense_ink"]
    overcrop_rng = htr_spec["overcrop_rng"]
    overcrop_rate = htr_spec.get("overcrop_rate", 0.0)
    mixed_token_rng = htr_spec["mixed_token_rng"]
    mixed_token_rate = htr_spec.get("mixed_token_rate", 0.0)
    correction_rng = htr_spec.get("disfluency_rng")
    correction_mode = htr_spec.get("disfluency_mode", "mixed")
    alternate_font = htr_spec.get("disfluency_font")
    overwrite_face_rng = htr_spec.get("overwrite_face_rng")
    second_baseline_rng = htr_spec.get("second_baseline_rng")
    second_baseline_mode = htr_spec.get("second_baseline_mode")
    raw_htr_lines: list[dict] = []
    if safe_x1 - safe_x0 < max(80.0, line_spacing * 2.2):
        return raw_htr_lines

    page_words = None
    pending_words = []
    max_line_words = 14
    last_secondary_row = -2
    if sample_page_words_fn is not None:
        page_words, text_source = sample_page_words_fn(rng)

    # Measure constant non-ascender top for hang_top alignment so tall lameds rise naturally above the line
    ref_top_rel: float | None = None
    try:
        rbb_top = font.getbbox("בדהוחטכמנסעפצרת")
        if rbb_top is not None and rbb_top[3] > rbb_top[1]:
            ref_top_rel = float(rbb_top[1])
    except Exception:
        ref_top_rel = None
    if second_baseline_mode == "spillover":
        min_hebrew_top = min(font.getbbox(char)[1] for char in "אבגדהוזחטיכלמנסעפצקרשתךםןףץ")

    for row_index, base_y in enumerate(line_ys):
        if rng.random() < 0.05:
            continue
        # Leave an ordinary row between examples so the adjacent crop doesn't
        # show a second, unrelated correction as context.
        secondary = (second_baseline_rng is not None and row_index > last_secondary_row + 1
                     and second_baseline_rng.random() < htr_spec["second_baseline_rate"])
        span_x = safe_x1 - safe_x0
        rm_jitter = float(rng.uniform(0.0, min(26.0, 0.04 * span_x)))
        line_right = safe_x1 - rm_jitter
        # Mix realistic full lines (78%) and shorter paragraph-ending / phrase lines (22%)
        if rng.random() < 0.22:
            budget_frac = float(rng.uniform(0.28, 0.64))
        else:
            budget_frac = float(rng.uniform(0.74, 0.98))
        budget_px = max(line_spacing * 2.0, (line_right - safe_x0) * budget_frac)
        if secondary and second_baseline_mode == "spillover":
            budget_px = line_right - safe_x0
        line_left_lim = max(safe_x0, line_right - budget_px)

        if page_words is not None:
            # Keep a small lookahead for fit and correction planning. Only
            # advance the stream once the selected words are on the canvas.
            pending_words.extend(islice(page_words, max_line_words + 2 - len(pending_words)))
            if not pending_words:
                break
            cand_words = pending_words
        else:
            est_chars = max(12, int(round(budget_px / max(6.0, base_font_px * 0.44))))
            cand_words, text_source = sample_words_fn(rng, est_chars)
        if not cand_words:
            continue

        mixed_token = None
        if page_words is None and mixed_token_rng is not None and mixed_token_rng.random() < mixed_token_rate:
            mixed_token = _sample_mixed_htr_token(mixed_token_rng, htr_spec.get("mixed_token_chars", ""))
            if mixed_token is not None:
                cue, token, _ = mixed_token
                # Keep the cue next to its token and near the start, where the
                # fitted line is least likely to drop it for lack of space.
                offset = int(mixed_token_rng.integers(0, min(3, len(cand_words))))
                cand_words = [*cand_words[:offset], cue, token, *cand_words[offset:]]

        space_mult = rng.uniform(0.39, 0.60) if stroke_scale == "thick" else rng.uniform(0.30, 0.54)
        space_px = base_font_px * ss * float(space_mult)
        budget_ss = (line_right - line_left_lim) * ss

        # Fit whole logical Hebrew words right-to-left without ever clipping a word
        fitted: list[tuple[str, str, tuple[int, int, int, int], float]] = []
        used_ss = 0.0
        overflow_at = None
        for candidate_index, w_log in enumerate(cand_words):
            if not w_log:
                continue
            w_vis = _htr_word_to_visual(w_log)
            try:
                bb = font.getbbox(w_vis)
            except Exception:
                bb = None
            if bb is None or bb[2] <= bb[0] or bb[3] <= bb[1]:
                if page_words is not None:
                    break
                continue
            bw = float(bb[2] - bb[0])
            gap_before = space_px * float(rng.uniform(0.76, 1.32)) if fitted else 0.0
            if used_ss + gap_before + bw > budget_ss:
                overflow_at = candidate_index
                break
            fitted.append((w_log, w_vis, bb, gap_before))
            used_ss += gap_before + bw
            if len(fitted) >= max_line_words:
                break

        if not fitted:
            continue
        gt_text = " ".join(item[0] for item in fitted)
        if page_words is None and len(gt_text) < 3:
            continue
        mixed_meta = None
        if mixed_token is not None and mixed_token[1] in gt_text.split():
            mixed_meta = {"token": mixed_token[1], "kind": mixed_token[2]}

        edit = None
        if mixed_meta is None and crossout_mode != "off" and crossout_rng.random() < htr_spec["crossout_rate"]:
            edit = plan_crossout(
                crossout_rng, crossout_mode, fitted, cand_words, font, _htr_word_to_visual,
                space_px, budget_ss, dense_ink=dense_ink,
            )
            if edit is not None:
                fitted, start, stop, replacement, case = edit

        correction = None
        correction_index = None
        correction_meta = None
        if (correction_rng is not None and edit is None and mixed_meta is None
                and correction_rng.random() < htr_spec["disfluency_rate"]):
            from document_synth.disfluencies import plan_correction

            for i in correction_rng.permutation(len(fitted)):
                correction = plan_correction(correction_rng, correction_mode, fitted[i][0])
                if correction is not None:
                    correction_index = int(i)
                    break

        line_drift = 0.0 if keep_crisp else float(rng.uniform(-1.8, 1.8)) * ss
        if hang_mode:
            y_anchor = base_y * ss + (0.0 if hang_top else -base_font_px * ss * 0.78)
        else:
            y_anchor = (base_y - base_font_px * float(rng.uniform(0.72, 0.90))) * ss

        # Render all words of this line into temporary buffers FIRST so any failure leaves zero orphan ink
        staged: list[tuple[Image.Image, int, int, float, float, float, float, float]] = []
        track_glyphs = (not secondary and mixed_meta is None and edit is None
                        and correction is None and overcrop_rng is not None)
        glyph_points = [] if track_glyphs and overcrop_rng.random() < overcrop_rate else None
        cursor_r = line_right * ss
        ok_line = True
        for word_index, (w_log, w_vis, bbox, gap_before) in enumerate(fitted):
            cursor_r -= gap_before
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            wx_left_ss = cursor_r - bw
            wy = y_anchor + line_drift + float(rng.uniform(-1.5, 1.5)) * ss
            if hang_mode and hang_top and ref_top_rel is not None:
                wy = base_y * ss - ref_top_rel + float(rng.uniform(-1.2, 1.2)) * ss
            elif hang_mode and not hang_top and baseline_y_rel is not None:
                wy = base_y * ss - baseline_y_rel + float(rng.uniform(-1.2, 1.2)) * ss

            w_pad = 12 * ss
            w_img = Image.new("L", (bw + w_pad * 2, bh + w_pad * 2), 0)
            sw_font = 1 if (stroke_scale == "thick" and rng.random() < 0.30) else 0
            try:
                draw_htr_text(
                    ImageDraw.Draw(w_img),
                    (w_pad - bbox[0], w_pad - bbox[1]),
                    w_vis,
                    font=font,
                    fill=255,
                    stroke_width=sw_font,
                )
            except OSError:
                ok_line = False
                break

            if word_index == correction_index:
                from document_synth.disfluencies import OVERWRITE_MODES, render_font_correction

                alternate_letters = []
                if alternate_font is not None and correction.mode in OVERWRITE_MODES:
                    rate = htr_spec["overwrite_face_rate"]
                    alternate_letters = [
                        i for i in range(correction.start, correction.start + len(correction.intended))
                        if overwrite_face_rng.random() < rate
                    ]
                corrected = render_font_correction(
                    correction_rng, correction, w_vis, font, (w_pad - bbox[0], w_pad - bbox[1]),
                    sw_font, w_img, ss, alternate_font, alternate_letters,
                )
                if corrected is not None:
                    w_img = corrected
                    correction_meta = {
                        "mode": correction.mode, "word_index": word_index, "word": w_log,
                        "letter_index": correction.start, "intended": correction.intended,
                        "abandoned": correction.abandoned,
                        "overwrite_font": alternate_font.getname()[0] if alternate_letters else None,
                        "alternate_letter_indices": alternate_letters,
                        "backend": "font_masks",
                    }

            ang = 0.0 if keep_crisp else float(rng.uniform(-3.0, 3.0))
            px0 = int(round(wx_left_ss - w_pad))
            py0 = int(round(wy + bbox[1] - w_pad))
            if glyph_points is not None:
                points = word_ink_points(
                    font, w_vis, (w_pad - bbox[0], w_pad - bbox[1]), w_img, sw_font, ang, (px0, py0), ss,
                )
                if points is None:
                    glyph_points = None
                else:
                    glyph_points.append(points)
            if abs(ang) > 0.4:
                w_img = w_img.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False)
            w_bb = w_img.getbbox()
            if w_bb is None or w_bb[2] <= w_bb[0] or w_bb[3] <= w_bb[1]:
                ok_line = False
                break

            ink_x0_ss = px0 + w_bb[0]
            ink_y0_ss = py0 + w_bb[1]
            ink_x1_ss = px0 + w_bb[2]
            ink_y1_ss = py0 + w_bb[3]

            # Strict canvas interior check (never clip any glyph edge against canvas)
            if (
                ink_x0_ss < int(safe_x0 * ss) - 2 * ss
                or ink_x1_ss > int(safe_x1 * ss) + 2 * ss
                or ink_y0_ss < 4 * ss
                or ink_y1_ss > (H - 4) * ss
            ):
                ok_line = False
                break

            wx0_1x = float(ink_x0_ss) / float(ss)
            wy0_1x = float(ink_y0_ss) / float(ss)
            wx1_1x = float(ink_x1_ss) / float(ss)
            wy1_1x = float(ink_y1_ss) / float(ss)
            wy_top = float(wy + bbox[1]) / float(ss)
            wy_bot = float(wy + bbox[3]) / float(ss)
            if baseline_y_rel is not None:
                wy_base = float(np.clip((wy + baseline_y_rel) / float(ss), wy_top + 0.35 * (wy_bot - wy_top), wy_bot))
            else:
                wy_base = wy_top + 0.86 * (wy_bot - wy_top)

            staged.append((w_img, px0, py0, wx0_1x, wy0_1x, wx1_1x, wy1_1x, wy_base))
            cursor_r = wx_left_ss
            line_drift += float(rng.uniform(-0.9, 0.9)) * ss

        if not ok_line or not staged:
            continue

        secondary_meta = None
        secondary_tiles = []
        if secondary and edit is None and correction is None and mixed_meta is None and len(staged) >= 3:
            from document_synth.second_baseline import (
                INSERTION_MARKS, choose_insertion_span, insertion_tip_level, place_second_baseline,
            )

            sec_rng = second_baseline_rng
            span = None
            if second_baseline_mode == "insertion" and raw_htr_lines:
                span = choose_insertion_span(sec_rng, fitted, htr_spec.get("insertion_length", "mixed"))
            if span:
                start_word, stop_word = span
                right_word, left_word = staged[start_word - 1], staged[stop_word]
                # Close the space occupied by the inserted words, retaining a normal gap.
                shift_px = round((staged[start_word][5] - left_word[5]) * ss)
                shift = shift_px / ss
                anchor_x = (right_word[3] + left_word[5] + shift) / 2
                mark = htr_spec.get("insertion_mark", "mixed")
                if mark == "mixed":
                    mark = str(sec_rng.choice(INSERTION_MARKS[1:], p=[0.47, 0.28, 0.15, 0.10]))
                text = " ".join(unit[0] for unit in fitted[start_word:stop_word])
                main_words = staged[:start_word] + [
                    (img, px + shift_px, py, left + shift, top, right + shift, bot, baseline)
                    for img, px, py, left, top, right, bot, baseline in staged[stop_word:]
                ]
                tip_y = insertion_tip_level(right_word, left_word, ss)
                pose_seed = int(sec_rng.integers(0, 2**32))
                for rise in (0, 1.5, 3.0):
                    secondary_tiles = place_second_baseline(
                        np.random.default_rng(pose_seed), canvas, text, font, _htr_word_to_visual, ss,
                        x_limits=(safe_x0, line_right),
                        y_limits=(base_y - line_spacing * 0.99, tip_y - rise),
                        anchor_x=anchor_x, stroke_px=htr_spec["stroke_px"], mark=mark, parent_words=main_words,
                    )
                    if secondary_tiles:
                        break
                if secondary_tiles:
                    staged = main_words
                    secondary_meta = {"mode": "insertion", "style": mark, "text": text, "word_index": start_word}
            elif (second_baseline_mode == "spillover" and overflow_at is not None
                  and staged[-1][3] - safe_x0 < 0.95 * line_spacing):
                tail_x = max(safe_x0 + sec_rng.uniform(0.04, 0.15) * line_spacing,
                             staged[-1][3] - sec_rng.uniform(0.35, 0.65) * line_spacing)
                right = min(line_right, tail_x + sec_rng.uniform(1.35, 2.75) * line_spacing)
                bottom = max(word[6] for word in staged if word[3] < right)
                next_y = line_ys[row_index + 1] if row_index + 1 < len(line_ys) else base_y + line_spacing
                # Estimate the earliest possible start of the next row's tall letters.
                next_top = next_y + min_hebrew_top / ss
                if hang_mode and hang_top and ref_top_rel is not None:
                    next_top -= ref_top_rel / ss
                elif hang_mode and baseline_y_rel is not None:
                    next_top -= baseline_y_rel / ss
                else:
                    next_top -= base_font_px * 0.90
                lower_limit = min(next_top - 4, base_y + line_spacing * 0.82, H - 6)
                count = 2 if sec_rng.random() < 0.30 else 1
                for take in range(min(count, len(cand_words) - overflow_at), 0, -1):
                    tail = cand_words[overflow_at:overflow_at + take]
                    text = " ".join(tail)
                    secondary_tiles = place_second_baseline(
                        sec_rng, canvas, text, font, _htr_word_to_visual, ss,
                        x_limits=(tail_x, right), y_limits=(bottom + 1, lower_limit),
                        anchor_x=staged[-1][3] + 0.10 * line_spacing, stroke_px=htr_spec["stroke_px"],
                    )
                    if secondary_tiles:
                        secondary_meta = {"mode": "spillover", "text": text, "word_index": len(fitted)}
                        gt_text += " " + text
                        break

        words_lr = sorted(staged, key=lambda word: word[3])
        x_min_l = min(word[3] for word in words_lr)
        x_max_l = max(word[5] for word in words_lr)
        y_min_l = min(word[4] for word in words_lr)
        y_max_l = max(word[6] for word in words_lr)
        if x_max_l <= x_min_l + 6.0 or y_max_l <= y_min_l + 4.0:
            continue

        artifact = None
        extra_bounds = []
        if secondary_meta:
            last_secondary_row = row_index
        # A failed placement leaves the parent row and corpus cursor untouched.
        for mask, px, py, bounds in secondary_tiles or ():
            dst = canvas.crop((px, py, px + mask.width, py + mask.height))
            merged = Image.fromarray(np.maximum(np.asarray(dst), np.asarray(mask)), mode="L")
            canvas.paste(merged, (px, py))
            extra_bounds.append(bounds)
        if edit is not None:
            deleted_words = staged[start:stop]
            bounds = (
                min(word[3] for word in deleted_words), min(word[4] for word in deleted_words),
                max(word[5] for word in deleted_words), max(word[6] for word in deleted_words),
            )
            replacement_bounds = None
            if replacement:
                replacement_bounds = draw_replacement(
                    crossout_rng, canvas, replacement, bounds, font, _htr_word_to_visual, ss,
                )
            if not replacement or replacement_bounds is not None:
                style = htr_spec["crossout_style"]
                if style == "auto":
                    weights = [0.42, 0.26, 0.19, 0.03, 0.10] if case == "full_line" else [0.27, 0.23, 0.12, 0.20, 0.18]
                    if dense_ink:
                        weights = [0.70, 0.14, 0.04, 0.02, 0.10]
                        if case == "false_start":
                            weights = [0.26, 0.58, 0.04, 0.02, 0.10]
                    style = str(crossout_rng.choice(CROSSOUT_STYLES[1:], p=weights))
                extra_bounds.append(draw_crossout(
                    crossout_rng, canvas, bounds, deleted_words, style, htr_spec["stroke_px"], ss,
                    heavy_ink=dense_ink, tight_gap=case == "false_start",
                    above_bottom=replacement_bounds[3] if replacement_bounds is not None else None,
                ))
                if replacement_bounds is not None:
                    extra_bounds.append(replacement_bounds)
                words = [item[0] for item in fitted]
                gt_text = " ".join(words[:start] + replacement.split() + words[stop:])
                artifact = {
                    "type": "crossout",
                    "case": case,
                    "style": style,
                    "word_index": start,
                    "deleted": " ".join(words[start:stop]),
                    "replacement": replacement,
                }

        # Paste all verified words cleanly onto canvas
        line_word_anchors: list[tuple[float, float]] = []
        for w_img, px0, py0, wx0_1x, wy0_1x, wx1_1x, wy1_1x, wy_base in staged:
            x1_c = max(0, px0)
            y1_c = max(0, py0)
            x2_c = min(W * ss, px0 + w_img.width)
            y2_c = min(H * ss, py0 + w_img.height)
            if x2_c > x1_c and y2_c > y1_c:
                sub = w_img.crop((x1_c - px0, y1_c - py0, x2_c - px0, y2_c - py0))
                dst = canvas.crop((x1_c, y1_c, x2_c, y2_c))
                merged = Image.fromarray(np.maximum(np.asarray(dst), np.asarray(sub)), mode="L")
                canvas.paste(merged, (x1_c, y1_c))
            word_boxes.append((int(wx0_1x), int(wy0_1x), int(wx1_1x), int(wy1_1x)))
            line_word_anchors.append((wx0_1x, wy_base))
            line_word_anchors.append((wx1_1x, wy_base))

        if page_words is not None:
            # A false start adds one ink unit that is not a source word. It
            # can also push some fitted words onto the following row.
            consumed = len(fitted) - int(edit is not None and case == "false_start")
            if secondary_meta and secondary_meta["mode"] == "spillover":
                consumed += len(secondary_meta["text"].split())
            del pending_words[:consumed]

        w_cx = np.array([0.5 * (s[3] + s[5]) for s in words_lr], dtype=np.float32)
        w_yb = np.array([s[7] for s in words_lr], dtype=np.float32)
        contour_left = min([x_min_l] + [box[0] for box in extra_bounds])
        contour_right = max([x_max_l] + [box[2] for box in extra_bounds])
        if secondary_meta:
            # Pin the shoulders and edges of the extra ink while retaining the
            # fixed sample count used by both page projection paths.
            step = 0.16 * line_spacing
            knots = sorted({
                contour_left, contour_right,
                *(float(np.clip(x, contour_left, contour_right))
                  for left, _, right, _ in extra_bounds for x in (left - step, left, right, right + step)),
            })
            while len(knots) < 16:
                i = int(np.argmax(np.diff(knots)))
                knots.insert(i + 1, (knots[i] + knots[i + 1]) / 2)
            xs = np.array(knots, dtype=np.float32)
        else:
            xs = np.linspace(contour_left, contour_right, 16, dtype=np.float32)
        base_ys = np.interp(xs, w_cx, w_yb).astype(np.float32)
        line_asc = max(4.0, max(s[7] - s[4] for s in words_lr) + 1.5)
        line_desc = max(2.0, max(s[6] - s[7] for s in words_lr) + 1.5)

        top_pts = np.stack([xs, base_ys - line_asc], axis=-1).astype(np.float32)
        base_pts = np.stack([xs, base_ys], axis=-1).astype(np.float32)
        bot_pts = np.stack([xs, base_ys + line_desc], axis=-1).astype(np.float32)
        if secondary_meta:
            # Each segment's two vertices enclose all main-row ink crossing
            # that segment. A distant descender need not widen the whole crop.
            for i in range(len(xs)):
                x0, x1 = xs[max(0, i - 1)], xs[min(len(xs) - 1, i + 1)]
                nearby = [word for word in words_lr if word[3] <= x1 and word[5] >= x0]
                top_pts[i, 1] = min([base_ys[i] - 4, *(word[4] - 1.5 for word in nearby)])
                bot_pts[i, 1] = max([base_ys[i] + 2, *(word[6] + 1.5 for word in nearby)])
        for left, top, right, bottom in extra_bounds:
            # Widen the local crop band on both sides of the edit so interpolation
            # between contour samples also includes the ends of the added ink.
            if secondary_meta:
                lo = int(np.searchsorted(xs, left - 0.001))
                hi = int(np.searchsorted(xs, right + 0.001, side="right"))
            else:
                lo = max(0, int(np.searchsorted(xs, left, side="right")) - 1)
                hi = min(len(xs), int(np.searchsorted(xs, right)) + 1)
            top_pts[lo:hi, 1] = np.minimum(top_pts[lo:hi, 1], top - 2)
            bot_pts[lo:hi, 1] = np.maximum(bot_pts[lo:hi, 1], bottom + 2)
        # Leftmost word center (last logical word) and rightmost word center (first logical word)
        lw = words_lr[0]
        rw = words_lr[-1]
        end_pts = np.array(
            [
                [0.5 * (lw[3] + lw[5]), 0.5 * (lw[4] + lw[6])],
                [0.5 * (rw[3] + rw[5]), 0.5 * (rw[4] + rw[6])],
            ],
            dtype=np.float32,
        )
        if secondary_meta and secondary_meta["mode"] == "spillover":
            left, top, right, bottom = extra_bounds[0]
            end_pts[0] = (left + (right - left) * 0.20, (top + bottom) / 2)

        raw_htr_lines.append(
            {
                "text": gt_text,
                "text_source": text_source,
                "top_pts": top_pts,
                "base_pts": base_pts,
                "bot_pts": bot_pts,
                "end_pts": end_pts,
                "flat_y": float(np.median(base_ys)),
                "font_px": int(base_font_px),
                "line_spacing_px": float(line_spacing),
                **({"mixed_token": mixed_meta} if mixed_meta else {}),
                **({"glyph_points": np.concatenate(glyph_points)} if glyph_points else {}),
                **({"artifact": artifact} if artifact is not None else {}),
                **({"disfluency": correction_meta} if correction_meta is not None else {}),
                **({"second_baseline": secondary_meta} if secondary_meta else {}),
            }
        )
        if baselines_out is not None and len(line_word_anchors) >= 2:
            arr_pts = np.asarray(line_word_anchors, dtype=np.float32)
            raw_font_lines.append({"pts": arr_pts, "flat_y": float(np.median(arr_pts[:, 1])), "rtl": True})

    return raw_htr_lines


def _draw_font_foreground(
    rng: np.random.Generator,
    H: int,
    W: int,
    line_ys: list[float],
    line_spacing: float,
    script_kind: str,
    hang_on_line: bool,
    stroke_scale: str,
    crisp_mode: bool = False,
    exotic_split: str = "train",
    baselines_out: list[dict] | None = None,
    font_meta_out: dict | None = None,
    short_line_cfg: dict | None = None,
    body_rows: dict | None = None,
    markers: dict | None = None,
    char_pts_out: list[tuple[float, float, int]] | None = None,
    htr_spec: dict | None = None,
    htr_lines_out: list[dict] | None = None,
) -> tuple[np.ndarray, str, list[tuple[int, int, int, int]]]:
    """Render multi-line text using Hebrew, multi-script, or curated exotic/conlang fonts with natural jitter."""
    ss = 3 if stroke_scale == "micro" else 2
    canvas = Image.new("L", (W * ss, H * ss), 0)
    draw = ImageDraw.Draw(canvas)

    hand_heb, other_heb = _hebrew_font_catalog()
    sys_fonts = _system_font_catalog()

    font_label = "unknown"
    font_source: str | bytes | None = None
    lang = "hebrew"
    is_printed_font = False
    exotic_entry: dict[str, str] | None = None
    layout_engine = ImageFont.Layout.BASIC if htr_spec is not None else None

    if htr_spec is not None:
        choice = str(htr_spec["font_archive_path"])
        lang = "hebrew"
        font_label = Path(choice).name
        font_source = _hebrew_font_bytes(choice)
        is_printed_font = False
    elif script_kind == "exotic_scripts":
        ex_pool = _exotic_font_catalog(exotic_split if exotic_split != "off" else "train")
        if ex_pool:
            exotic_entry = ex_pool[int(rng.integers(0, len(ex_pool)))]
            lang = f"exotic:{exotic_entry['script']}"
            font_label = exotic_entry["file"]
            font_source = exotic_entry["path"]
            is_printed_font = exotic_entry["script"] in ("cuneiform", "egyptian_hieroglyphs", "linear_b", "runic", "gothic", "glagolitic")
    elif script_kind in ("hebrew_hand", "hebrew_all", "digital_notes"):
        lang = "hebrew" if script_kind != "digital_notes" or rng.random() < 0.72 else "latin"
        if lang == "hebrew":
            if script_kind == "hebrew_all":
                # Mix handwritten and printed Hebrew fonts cleanly (Option A: all foreground text is alpha_gt = 1)
                printed_heb = _printed_hebrew_fonts()
                use_printed = bool(printed_heb and rng.random() < 0.68)
                is_printed_font = use_printed
                pool = (printed_heb if use_printed else hand_heb) or (hand_heb + other_heb)
            else:
                pool = hand_heb if hand_heb else other_heb
            if pool:
                choice = pool[int(rng.integers(0, len(pool)))]
                font_label = Path(choice).name
                font_source = _hebrew_font_bytes(choice)
        else:
            pool = sys_fonts["latin_hand"]
            if pool:
                chosen = pool[int(rng.integers(0, len(pool)))]
                font_label = Path(chosen).name
                font_source = chosen
    else:
        # Multi-script foreground text: handwritten & printed Latin, Hebrew, Cyrillic, Greek, Georgian, CJK
        candidates = []
        if sys_fonts["latin_hand"]:
            candidates.extend([("latin", p) for p in sys_fonts["latin_hand"]] * 4)
        if sys_fonts["latin_serif"]:
            candidates.extend([("latin", p) for p in sys_fonts["latin_serif"]])
        if hand_heb:
            candidates.extend([("hebrew", f"zip:{p}") for p in hand_heb[:45]])
        if sys_fonts["cyrillic"]:
            candidates.extend([("cyrillic", p) for p in sys_fonts["cyrillic"]])
        if sys_fonts["greek"]:
            candidates.extend([("greek", p) for p in sys_fonts["greek"]])
        if sys_fonts["georgian"]:
            candidates.extend([("georgian", p) for p in sys_fonts["georgian"]])
        if sys_fonts["cjk"]:
            candidates.extend([("cjk", p) for p in sys_fonts["cjk"]])
        if candidates:
            lang, chosen = candidates[int(rng.integers(0, len(candidates)))]
            if chosen.startswith("zip:"):
                zname = chosen[4:]
                font_label = Path(zname).name
                font_source = _hebrew_font_bytes(zname)
            else:
                font_label = Path(chosen).name
                font_source = chosen

    if font_source is None:
        return _draw_asemic_foreground(rng, H, W, line_ys, line_spacing, 2.0), "asemic-fallback", []

    char_blacklist = _font_char_blacklist(font_label)
    size_mult = {"micro": (0.64, 0.78), "fine": (0.62, 0.78), "medium": (0.70, 0.88), "thick": (0.76, 0.96)}[stroke_scale]
    min_px = 11 if stroke_scale == "micro" else 14
    base_font_px = max(min_px, int(round(line_spacing * float(rng.uniform(*size_mult)))))
    try:
        font = _load_pil_font(font_source, base_font_px * ss, layout_engine=layout_engine)
        # Normalize undersized/oversized fonts (e.g. OHAnerShapiro-Serif renders at 0.41x nominal height)
        # so glyphs never shrink into fused blobs whose centerlines collapse to single horizontal lines
        if exotic_entry is not None:
            probe_word = exotic_entry["charset"][:4]
        elif lang == "hebrew":
            probe_word = _filter_blacklisted_chars("שלום", char_blacklist)
            if len(probe_word) < 2:
                probe_word = "".join(c for c in _HEBREW_ALPHABET if c not in char_blacklist)[:4] or "א"
        else:
            probe_word = _filter_blacklisted_chars(
                {
                    "latin": "Hamb",
                    "cyrillic": "Прив",
                    "greek": "Καλη",
                    "georgian": "გამა",
                    "cjk": "漢字",
                }.get(lang, "Hamb"),
                char_blacklist,
            ) or "H"
        pbb = font.getbbox(probe_word)
        if pbb is not None and pbb[3] > pbb[1]:
            actual_h = (pbb[3] - pbb[1]) / float(ss)
            target_h = max(float(min_px) * 0.92, line_spacing * float(rng.uniform(0.54, 0.70)))
            if actual_h < target_h * 0.78 or actual_h > line_spacing * 0.92:
                scale_fix = float(np.clip(target_h / max(actual_h, 2.0), 0.55, 2.6))
                base_font_px = max(min_px, int(round(base_font_px * scale_fix)))
                font = _load_pil_font(font_source, base_font_px * ss, layout_engine=layout_engine)
        if htr_spec is not None:
            # A reference word containing a lamed can look large enough even
            # when the bodies of its ordinary letters are tiny.
            body_boxes = [font.getbbox(char) for char in "בדהכמסר"]
            body_heights = [bottom - top for _, top, _, bottom in body_boxes]
            body_height = float(np.median(body_heights)) / ss
            min_body_height = max(19.0 if stroke_scale == "thick" else 16.0, 0.36 * line_spacing)
            if 0 < body_height < min_body_height:
                base_font_px = math.ceil(base_font_px * min(1.65, min_body_height / body_height))
                font = _load_pil_font(font_source, base_font_px * ss, layout_engine=layout_engine)
    except Exception:
        return _draw_asemic_foreground(rng, H, W, line_ys, line_spacing, 2.0), "asemic-fallback", []

    word_boxes: list[tuple[int, int, int, int]] = []
    # Align either right-justified (Hebrew / ancient Semitic) or left-justified (others) with jitter
    rtl = lang == "hebrew" or (exotic_entry is not None and exotic_entry["script"] in ("phoenician", "imperial_aramaic"))
    hang_mode = hang_on_line and rtl
    hang_top = bool(rng.random() < 0.65)
    add_niqqud = False if htr_spec is not None else bool(lang == "hebrew" and rng.random() < 0.24)
    keep_crisp = bool(crisp_mode or (is_printed_font and rng.random() < 0.70))

    # Measure exact typographic baseline y-offset (distance from draw.text y-origin to non-descender bottom)
    baseline_y_rel: float | None = None
    if baselines_out is not None or markers or htr_spec is not None:
        if lang == "hebrew":
            ref_str = _filter_blacklisted_chars("בדהוחטיכלמנסעפצרת", char_blacklist)[:6] or "מ"
        elif exotic_entry is not None:
            ref_str = exotic_entry["charset"][:4]
        else:
            ref_str = {
                "latin": "Hambx",
                "cyrillic": "Прив",
                "greek": "Καλη",
                "georgian": "გამა",
                "cjk": "漢字",
            }.get(lang, "Hambx")
        try:
            rbb = font.getbbox(ref_str)
            if rbb is not None and rbb[3] > rbb[1]:
                baseline_y_rel = float(rbb[3])
        except Exception:
            baseline_y_rel = None
    if font_meta_out is not None:
        font_meta_out.update(
            {
                "font_source": font_source,
                "font_label": font_label,
                "lang": lang,
                "rtl": bool(rtl),
                "char_blacklist": char_blacklist,
                "base_font_px": int(base_font_px),
                "is_printed_font": bool(is_printed_font),
                "keep_crisp": bool(keep_crisp),
                "exotic_entry": exotic_entry,
            }
        )

    short_line_map: dict[int, tuple[float, float, int]] = {}
    short_line_prefixes: dict[int, str] = {}
    skip_line_indices: set[int] = set()
    if short_line_cfg is not None and len(line_ys) >= 4:
        srng = short_line_cfg["rng"]
        xb0, xb1 = short_line_cfg["x_bounds"]
        spread_mid = short_line_cfg.get("spread_mid_x")
        if short_line_cfg.get("list_mode"):
            # Realistic short-line notebook layouts (shopping/todo lists, prose + short bulleted items,
            # scattered short lines) leaving empty half-rows & blank rows where verso bleed-through shows clearly.
            n_tot = len(line_ys)
            layout_kind = str(srng.choice(["full_short_list", "prose_then_short", "scattered_short"], p=[0.46, 0.34, 0.20]))
            span_lo, span_hi = (float(xb0), float(xb1))
            if spread_mid is not None:
                if srng.random() < 0.5:
                    span_lo, span_hi = float(spread_mid) + 22.0, float(xb1)
                else:
                    span_lo, span_hi = float(xb0), float(spread_mid) - 22.0
            use_bullets = bool(srng.random() < 0.52 and "-" not in char_blacklist)
            use_numbers = bool((not use_bullets) and srng.random() < 0.45 and "." not in char_blacklist and all(d not in char_blacklist for d in "123456789"))
            if layout_kind == "full_short_list":
                # Keep 50-85% of rows active as short right/left-aligned items; leave remaining bottom/top rows blank
                n_keep = max(3, int(round(n_tot * float(srng.uniform(0.45, 0.82)))))
                start_r = int(srng.integers(0, max(1, min(3, n_tot - n_keep + 1))))
                active_set = set(range(start_r, min(n_tot, start_r + n_keep)))
                for ci in range(n_tot):
                    if ci not in active_set:
                        skip_line_indices.add(ci)
                    else:
                        nw = int(srng.choice([1, 2, 3, 4, 5], p=[0.12, 0.26, 0.28, 0.22, 0.12]))
                        short_line_map[ci] = (span_lo, span_hi, nw)
                        item_k = ci - start_r + 1
                        if use_bullets:
                            short_line_prefixes[ci] = "-"
                        elif use_numbers and item_k <= 9:
                            short_line_prefixes[ci] = f"{item_k}."
            elif layout_kind == "prose_then_short":
                # Upper prose block + blank gap + 3-6 stacked very short 1-2 word items (like - צפון / - דרום / - מזרח / - מערב)
                n_prose = max(2, min(n_tot - 4, int(round(n_tot * float(srng.uniform(0.28, 0.48))))))
                gap = int(srng.integers(1, 3))
                n_items = max(2, min(6, n_tot - n_prose - gap))
                for ci in range(n_prose, min(n_tot, n_prose + gap)):
                    skip_line_indices.add(ci)
                for k_it, ci in enumerate(range(n_prose + gap, min(n_tot, n_prose + gap + n_items))):
                    nw = int(srng.choice([1, 2, 3], p=[0.48, 0.38, 0.14]))
                    short_line_map[ci] = (span_lo, span_hi, nw)
                    if use_bullets:
                        short_line_prefixes[ci] = "-"
                    elif use_numbers and (k_it + 1) <= 9:
                        short_line_prefixes[ci] = f"{k_it + 1}."
                for ci in range(n_prose + gap + n_items, n_tot):
                    skip_line_indices.add(ci)
            else:
                # Scattered short rows + a few blank rows across the notebook page
                for ci in range(n_tot):
                    u_s = float(srng.random())
                    if u_s < 0.22 and len(skip_line_indices) < max(1, n_tot - 3):
                        skip_line_indices.add(ci)
                    elif u_s < 0.78:
                        nw = int(srng.choice([1, 2, 3, 4], p=[0.24, 0.34, 0.26, 0.16]))
                        short_line_map[ci] = (span_lo, span_hi, nw)
        elif srng.random() < 0.72:
            max_short = min(3, max(1, len(line_ys) // 4))
            n_short = int(srng.integers(1, max_short + 1))
            cand_idx = list(range(len(line_ys)))
            chosen_idx = srng.choice(cand_idx, size=min(n_short, len(cand_idx)), replace=False).tolist()
            for ci in chosen_idx:
                nw = int(srng.choice([1, 2, 3, 4], p=[0.22, 0.36, 0.26, 0.16]))
                if spread_mid is not None:
                    if srng.random() < 0.5:
                        short_line_map[int(ci)] = (float(spread_mid) + 22.0, float(xb1), nw)
                    else:
                        short_line_map[int(ci)] = (float(xb0), float(spread_mid) - 22.0, nw)
                else:
                    short_line_map[int(ci)] = (float(xb0), float(xb1), nw)

    raw_font_lines: list[dict] = []
    raw_htr_lines: list[dict] = []

    if htr_spec is not None:
        from document_synth.htr_lines import default_glyph_donors, htr_font_with_fallback

        donors = htr_spec["glyph_donors"] if "glyph_donors" in htr_spec else default_glyph_donors()
        font = htr_font_with_fallback(font, htr_spec["font_archive_path"], donors)
        if htr_spec.get("disfluency_rate"):
            from document_synth.disfluencies import DEFAULT_OVERWRITE_FACE_RATE, OVERWRITE_MODES

            alternate_path = htr_spec.get("disfluency_font_path")
            rate = float(htr_spec.get("overwrite_face_rate", DEFAULT_OVERWRITE_FACE_RATE))
            if not 0.0 <= rate <= 1.0:
                raise ValueError("overwrite_face_rate must be between 0 and 1")
            if rate and htr_spec.get("disfluency_mode", "mixed") in ("mixed", *OVERWRITE_MODES):
                if not alternate_path:
                    from document_synth.htr_lines import eligible_hebrew_fonts

                    writer = Path(htr_spec["font_archive_path"]).parent
                    alternatives = [f["path"] for f in eligible_hebrew_fonts() if Path(f["path"]).parent != writer]
                    if alternatives:
                        face_rng = np.random.default_rng([htr_spec["disfluency_seed"], 0xFACE])
                        alternate_path = str(face_rng.choice(alternatives))
                if alternate_path:
                    htr_spec = {
                        **htr_spec, "overwrite_face_rate": rate,
                        "overwrite_face_rng": np.random.default_rng([htr_spec["disfluency_seed"], 0xFACE02]),
                        "disfluency_font": _load_pil_font(
                            _hebrew_font_bytes(alternate_path), font.size, layout_engine=layout_engine,
                        ),
                    }
        raw_htr_lines = _render_htr_lines_onto_canvas(
            rng=rng,
            canvas=canvas,
            H=H,
            W=W,
            ss=ss,
            line_ys=line_ys,
            line_spacing=line_spacing,
            font=font,
            base_font_px=base_font_px,
            stroke_scale=stroke_scale,
            hang_mode=hang_mode,
            hang_top=hang_top,
            keep_crisp=keep_crisp,
            baseline_y_rel=baseline_y_rel,
            htr_spec=htr_spec,
            word_boxes=word_boxes,
            raw_font_lines=raw_font_lines,
            baselines_out=baselines_out,
        )

    for line_i, base_y in ([] if htr_spec is not None else enumerate(line_ys)):
        if line_i in skip_line_indices:
            continue
        if body_rows is not None:
            if line_i not in body_rows:
                continue
        elif rng.random() < (0.03 if stroke_scale == "micro" else 0.06):
            continue  # occasional blank paragraph break
        line_word_anchors: list[tuple[float, float]] = []
        if exotic_entry is not None:
            wide = exotic_entry["script"] in ("cuneiform", "egyptian_hieroglyphs", "linear_b")
            est_w = max(8.0, base_font_px * (0.95 if wide else 0.52))
            text = _sample_exotic_line(
                rng,
                exotic_entry["charset"],
                exotic_entry["script"],
                target_chars=max(12, int(W / est_w)),
            )
        elif lang == "hebrew":
            text = _sample_hebrew_line(
                rng,
                target_chars=max(24, int(W / max(3.6, base_font_px * 0.38))),
                blacklist=char_blacklist,
            )
        elif lang == "latin":
            text = _sample_latin_line(rng, LATIN_WORDS, target_chars=max(24, int(W / max(4.0, base_font_px * 0.42))))
        elif lang == "cyrillic":
            text = _sample_latin_line(rng, CYRILLIC_WORDS, target_chars=max(22, int(W / max(8.0, base_font_px * 0.46))))
        elif lang == "greek":
            text = _sample_latin_line(rng, GREEK_WORDS, target_chars=max(22, int(W / max(8.0, base_font_px * 0.46))))
        elif lang == "georgian":
            text = _sample_latin_line(rng, GEORGIAN_WORDS, target_chars=max(22, int(W / max(8.0, base_font_px * 0.46))))
        else:
            text = _sample_cjk_line(rng, target_chars=max(14, int(W / max(12.0, base_font_px * 0.95))))
        if char_blacklist:
            text = _filter_blacklisted_chars(text, char_blacklist)

        words = text.split(" ") if " " in text else [text[i : i + 4] for i in range(0, len(text), 4)]
        cursor_x = float(rng.uniform(6, 20) if stroke_scale == "micro" else rng.uniform(10, 32)) * ss
        space_mult = rng.uniform(0.22, 0.42) if stroke_scale == "micro" else rng.uniform(0.32, 0.56)
        space_px = base_font_px * ss * float(space_mult)
        line_drift = 0.0 if (is_printed_font and keep_crisp) else float(rng.uniform(-2.0, 2.0)) * ss
        if hang_mode:
            # Anchor letters right onto the ruled line (top hanging bar or bottom baseline!)
            y_anchor = base_y * ss + (0.0 if hang_top else -base_font_px * ss * 0.78)
        else:
            y_anchor = (base_y - base_font_px * float(rng.uniform(0.72, 0.92))) * ss

        max_cursor_x = float(W * ss - 12 * ss)
        is_short_line = line_i in short_line_map
        marker = markers.get(line_i) if markers else None
        if body_rows is not None:
            # Fit whole words before drawing. Keep a common leading edge for
            # continuation lines; never clip ink to create an artificial tail.
            left, right, fill = body_rows[line_i]
            if marker:
                # Reserve the same leading column for every item, independently
                # of the marker's glyph width. Exotic fonts may lack digits.
                marker_edge = right if rtl else left
                indent = min(0.34 * (right - left), line_spacing * 1.85)
                if rtl:
                    right -= indent
                else:
                    left += indent
            budget = (right - left) * ss * fill
            fitted = []
            width = 0
            for word in words:
                if not word:
                    continue
                box = font.getbbox(word)
                advance = box[2] - box[0]
                if advance <= 0 or box[3] <= box[1]:
                    continue
                new_width = width + advance + (space_px if fitted else 0)
                if new_width > budget:
                    if fitted:
                        break
                    continue
                fitted.append(word)
                width = new_width
            if not fitted:
                # Very narrow notes or unbroken scripts may not fit one word.
                for word in words:
                    if not word:
                        continue
                    while len(word) > 1 and font.getlength(word) > budget:
                        word = word[:-1]
                    fitted = [word]
                    width = font.getlength(word)
                    break
            words = fitted
            cursor_x = right * ss - width if rtl else left * ss
        elif is_short_line:
            sx0, sx1, n_short_w = short_line_map[line_i]
            srng = short_line_cfg["rng"]  # type: ignore[index]
            valid_w: list[tuple[str, int]] = []
            for w_cand in words:
                if not w_cand or w_cand in ("-", "--", "–", ".", ",", ":", ";", "!", "?"):
                    continue
                try:
                    bb_c = font.getbbox(w_cand)
                except Exception:
                    continue
                if bb_c is not None and bb_c[2] > bb_c[0] and bb_c[3] > bb_c[1]:
                    valid_w.append((w_cand, bb_c[2] - bb_c[0]))
                if len(valid_w) >= n_short_w:
                    break
            if valid_w and (sx1 - sx0) > 60.0:
                pref = short_line_prefixes.get(line_i, "")
                if pref:
                    try:
                        bb_p = font.getbbox(pref)
                    except Exception:
                        bb_p = None
                    if bb_p is not None and bb_p[2] > bb_p[0] and bb_p[3] > bb_p[1]:
                        if rtl:
                            valid_w.append((pref, bb_p[2] - bb_p[0]))
                        else:
                            valid_w.insert(0, (pref, bb_p[2] - bb_p[0]))
                words = [vw[0] for vw in valid_w]
                tot_w = float(sum(vw[1] for vw in valid_w)) + space_px * max(0, len(valid_w) - 1)
                span_ss = (sx1 - sx0) * ss
                if tot_w < span_ss - 12.0 * ss:
                    align_p = 0.90 if short_line_cfg.get("list_mode") else 0.74  # type: ignore[union-attr]
                    if srng.random() < align_p:
                        if rtl:
                            cursor_x = sx1 * ss - tot_w - float(srng.uniform(2.0, 14.0)) * ss
                        else:
                            cursor_x = sx0 * ss + float(srng.uniform(2.0, 14.0)) * ss
                    else:
                        cursor_x = float(srng.uniform(sx0 * ss + 8.0 * ss, max(sx0 * ss + 8.0 * ss, sx1 * ss - tot_w - 8.0 * ss)))
                    cursor_x = float(np.clip(cursor_x, sx0 * ss + 4.0 * ss, max(sx0 * ss + 4.0 * ss, sx1 * ss - tot_w - 4.0 * ss)))
                    max_cursor_x = float(sx1 * ss - 2.0 * ss)

        for w_str in words:
            if not w_str:
                continue
            try:
                bbox = font.getbbox(w_str)
            except Exception:
                continue
            if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            if cursor_x > max_cursor_x:
                break
            wy = y_anchor + line_drift + float(rng.uniform(-1.8, 1.8)) * ss
            if hang_mode and hang_top:
                # Top of bbox touches base_y closely (±1.5px)
                wy = base_y * ss - bbox[1] + float(rng.uniform(-1.5, 1.5)) * ss
            elif hang_mode and not hang_top:
                wy = base_y * ss - bbox[3] + float(rng.uniform(-1.5, 1.5)) * ss

            # Render individual word slightly tilted for genuine handwritten feel (keep crisp printed text un-blurred)
            w_pad = 12 * ss
            w_img = Image.new("L", (bw + w_pad * 2, bh + w_pad * 2), 0)
            # For thick marker/gel/bold handwriting (matching wild_18/wild_27/wild_31), occasionally embolden strokes
            sw_font = 1 if (stroke_scale == "thick" and not is_printed_font and rng.random() < 0.35) else 0
            try:
                ImageDraw.Draw(w_img).text(
                    (w_pad - bbox[0], w_pad - bbox[1]),
                    w_str,
                    font=font,
                    fill=255,
                    stroke_width=sw_font,
                )
            except OSError:
                if sw_font > 0:
                    try:
                        ImageDraw.Draw(w_img).text((w_pad - bbox[0], w_pad - bbox[1]), w_str, font=font, fill=255)
                    except OSError:
                        continue
                else:
                    continue
            ang = 0.0 if (is_printed_font and keep_crisp) else float(rng.uniform(-3.8, 3.8))
            if abs(ang) > 0.4:
                w_img = w_img.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False)
            px0 = int(round(cursor_x - w_pad))
            py0 = int(round(wy + bbox[1] - w_pad))
            # Composite max into canvas so overlapping ascenders/descenders merge cleanly
            x1_c = max(0, px0)
            y1_c = max(0, py0)
            x2_c = min(W * ss, px0 + w_img.width)
            y2_c = min(H * ss, py0 + w_img.height)
            if x2_c > x1_c and y2_c > y1_c:
                sub = w_img.crop((x1_c - px0, y1_c - py0, x2_c - px0, y2_c - py0))
                dst = canvas.crop((x1_c, y1_c, x2_c, y2_c))
                merged = Image.fromarray(np.maximum(np.asarray(dst), np.asarray(sub)), mode="L")
                canvas.paste(merged, (x1_c, y1_c))
                bx0 = max(0, int(cursor_x / ss))
                by0 = max(0, int((wy + bbox[1]) / ss))
                bx1 = min(W - 1, int((cursor_x + bw) / ss))
                by1 = min(H - 1, int((wy + bbox[3]) / ss))
                if bx1 > bx0 + 2 and by1 > by0 + 2:
                    word_boxes.append((bx0, by0, bx1, by1))
                    if char_pts_out is not None and w_str:
                        n_ch = len(w_str)
                        w_span = max(1.0, float(bx1 - bx0))
                        cy_w = 0.5 * float(by0 + by1)
                        for ci, ch in enumerate(w_str):
                            cid = _SYNTH_CHAR_TO_ID.get(ch)
                            if cid is not None:
                                cx_c = float(bx0) + ((ci + 0.5) / float(n_ch)) * w_span
                                char_pts_out.append((cx_c, cy_w, cid))
                if (baselines_out is not None or marker) and bw > 2:
                    wx0 = float(cursor_x) / ss
                    wx1 = float(cursor_x + bw) / ss
                    wy_top = float(wy + bbox[1]) / ss
                    wy_bot = float(wy + bbox[3]) / ss
                    if baseline_y_rel is not None:
                        wy_base = float(np.clip((wy + baseline_y_rel) / ss, wy_top + 0.35 * (wy_bot - wy_top), wy_bot))
                    else:
                        wy_base = wy_top + 0.86 * (wy_bot - wy_top)
                    # Slight word tilt shifts baseline ends by tan(ang)
                    if abs(ang) > 0.4:
                        dy_tilt = -math.tan(math.radians(ang)) * 0.5 * (wx1 - wx0)
                    else:
                        dy_tilt = 0.0
                    line_word_anchors.append((wx0, wy_base - dy_tilt))
                    line_word_anchors.append((wx1, wy_base + dy_tilt))
                # Handwritten niqqud vowel dots & dashes under/above Hebrew words (Upgrade 7)
                if lang == "hebrew" and add_niqqud and len(w_str) >= 2:
                    n_marks = max(1, min(len(w_str), int(rng.integers(2, max(3, len(w_str) + 1)))))
                    step_x = bw / max(1, n_marks)
                    dot_r = max(1.3, base_font_px * 0.065) * ss
                    for mi in range(n_marks):
                        if rng.random() < 0.25:
                            continue
                        mx = cursor_x + (mi + 0.5) * step_x + float(rng.uniform(-2.0, 2.0)) * ss
                        my_bot = wy + bbox[3] + float(rng.uniform(2.0, 4.8)) * ss
                        kind = int(rng.integers(0, 5))
                        if kind == 0:  # chirik (single dot)
                            draw.ellipse((mx - dot_r, my_bot - dot_r, mx + dot_r, my_bot + dot_r), fill=245)
                        elif kind == 1:  # patach / kamatz (short dash)
                            dl = dot_r * 2.4
                            draw.line(((mx - dl, my_bot), (mx + dl, my_bot)), fill=245, width=max(2, int(round(dot_r * 1.1))))
                            if rng.random() < 0.45:
                                draw.line(((mx, my_bot), (mx, my_bot + dot_r * 2.0)), fill=240, width=max(2, int(round(dot_r * 1.0))))
                        elif kind == 2:  # tzere (two horizontal dots)
                            for dx_n in (-dot_r * 1.5, dot_r * 1.5):
                                draw.ellipse((mx + dx_n - dot_r, my_bot - dot_r, mx + dx_n + dot_r, my_bot + dot_r), fill=245)
                        elif kind == 3:  # shva (two vertical dots)
                            for dy_n in (0.0, dot_r * 2.6):
                                draw.ellipse((mx - dot_r, my_bot + dy_n - dot_r, mx + dot_r, my_bot + dy_n + dot_r), fill=245)
                        else:  # cholam (dot above)
                            my_top = wy + bbox[1] - float(rng.uniform(1.8, 4.0)) * ss
                            draw.ellipse((mx - dot_r, my_top - dot_r, mx + dot_r, my_top + dot_r), fill=245)

            cursor_x += bw + space_px * (1.0 if body_rows is not None else float(rng.uniform(0.75, 1.35)))
            line_drift += float(rng.uniform(-1.1, 1.1)) * ss

        if marker and line_word_anchors:
            # Draw before elastic/page warps, so marker ink and the single
            # baseline spanning marker + text undergo the same transformation.
            ref_y = line_word_anchors[-1 if rtl else 0][1]
            height = max(5, round(line_spacing * ss * (0.22 if marker in "-•" else 0.47)))
            width = min(round(indent * ss * 0.62), round(line_spacing * ss * (0.34 * len(marker) + 0.10)))
            patch = Image.new("L", (width, height))
            pen = ImageDraw.Draw(patch)
            if marker == "•":
                radius = height // 2
                pen.ellipse((width // 2 - radius, 0, width // 2 + radius, height - 1), fill=255)
            elif marker == "-":
                pen.line((0, height // 2, width - 1, height // 2), fill=255, width=max(1, height // 4))
            else:
                face = ImageFont.load_default(size=height * 2)
                text = marker[::-1].translate(str.maketrans("()", ")(")) if rtl else marker
                box = face.getbbox(text)
                glyph = Image.new("L", (box[2] - box[0], box[3] - box[1]))
                ImageDraw.Draw(glyph).text((-box[0], -box[1]), text, font=face, fill=255)
                patch = glyph.resize((width, height), Image.Resampling.LANCZOS)
            x = round(marker_edge * ss) - (width if rtl else 0)
            y = round((ref_y - line_spacing * 0.25) * ss - height / 2)
            canvas.paste(255, (x, y), patch)
            if char_pts_out is not None and marker:
                mx0 = float(x) / float(ss)
                my0 = float(y) / float(ss)
                mw = max(1.0, float(width) / float(ss))
                mh = max(1.0, float(height) / float(ss))
                m_vis = marker[::-1] if rtl else marker
                for ci, ch in enumerate(m_vis):
                    cid = _SYNTH_CHAR_TO_ID.get(ch)
                    if cid is not None:
                        char_pts_out.append((mx0 + ((ci + 0.5) / max(1, len(m_vis))) * mw, my0 + 0.5 * mh, cid))
            line_word_anchors.insert(len(line_word_anchors) if rtl else 0, (marker_edge, ref_y))

        if baselines_out is not None and len(line_word_anchors) >= 2:
            arr_pts = np.asarray(line_word_anchors, dtype=np.float32)
            raw_font_lines.append({"pts": arr_pts, "flat_y": float(np.median(arr_pts[:, 1])), "rtl": bool(rtl)})

    arr = np.asarray(canvas.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    # Gentle low-frequency elastic warp so straight printed baselines bow naturally like handwriting;
    # skip on crisp scans / printed text so razor-sharp 1px edges are preserved (fixes wild_04/09/18/23!)
    if not keep_crisp:
        warp_amp = (0.5, 1.3) if stroke_scale == "micro" else (1.0, 2.4)
        dx = _smooth_noise(rng, H, W, scale=42.0) * float(rng.uniform(*warp_amp))
        dy = _smooth_noise(rng, H, W, scale=36.0) * float(rng.uniform(*warp_amp))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        arr = map_coordinates(arr, [yy + dy, xx + dx], order=1, mode="constant", cval=0.0)
        arr = np.clip(arr, 0.0, 1.0)
        if baselines_out is not None and raw_font_lines:
            # Invert arr_out[y, x] = arr_in[y + dy(y, x), x + dx(y, x)] on each densely resampled baseline
            for entry in raw_font_lines:
                pts = _resample_polyline_np(entry["pts"], n_points=24)
                xo = pts[:, 0].copy()
                yo = pts[:, 1].copy()
                for _ in range(4):
                    ddx = map_coordinates(dx, [np.clip(yo, 0, H - 1), np.clip(xo, 0, W - 1)], order=1, mode="nearest")
                    ddy = map_coordinates(dy, [np.clip(yo, 0, H - 1), np.clip(xo, 0, W - 1)], order=1, mode="nearest")
                    xo = pts[:, 0] - ddx
                    yo = pts[:, 1] - ddy
                entry["pts"] = np.stack([xo, yo], axis=-1).astype(np.float32)
        if char_pts_out is not None and char_pts_out:
            c_arr = np.asarray([(p[0], p[1]) for p in char_pts_out], dtype=np.float32)
            xo = c_arr[:, 0].copy()
            yo = c_arr[:, 1].copy()
            for _ in range(3):
                ddx = map_coordinates(dx, [np.clip(yo, 0, H - 1), np.clip(xo, 0, W - 1)], order=1, mode="nearest")
                ddy = map_coordinates(dy, [np.clip(yo, 0, H - 1), np.clip(xo, 0, W - 1)], order=1, mode="nearest")
                xo = c_arr[:, 0] - ddx
                yo = c_arr[:, 1] - ddy
            for idx_c in range(len(char_pts_out)):
                char_pts_out[idx_c] = (float(xo[idx_c]), float(yo[idx_c]), char_pts_out[idx_c][2])
        if htr_lines_out is not None and raw_htr_lines:
            for entry in raw_htr_lines:
                entry["top_pts"] = _invert_elastic_points(entry["top_pts"], dx, dy, H, W, n_iter=4)
                entry["base_pts"] = _invert_elastic_points(entry["base_pts"], dx, dy, H, W, n_iter=4)
                entry["bot_pts"] = _invert_elastic_points(entry["bot_pts"], dx, dy, H, W, n_iter=4)
                entry["end_pts"] = _invert_elastic_points(entry["end_pts"], dx, dy, H, W, n_iter=4)
                if "glyph_points" in entry:
                    glyphs = entry["glyph_points"]
                    entry["glyph_points"] = _invert_elastic_points(
                        glyphs.reshape(-1, 2), dx, dy, H, W, n_iter=4,
                    ).reshape(glyphs.shape)

    if baselines_out is not None:
        baselines_out.extend(raw_font_lines)
    if htr_lines_out is not None:
        htr_lines_out.extend(raw_htr_lines)

    # Restore solid stroke cores for ultra-hairline handwriting fonts that lose peak opacity during 2x->1x + warp
    pos = arr[arr > 0.12]
    if pos.size > 0:
        p92 = float(np.percentile(pos, 92))
        if p92 < 0.88:
            arr = np.clip((arr / max(p92, 0.35)) ** 0.85, 0.0, 1.0)
        pos2 = arr[arr > 0.12]
        if stroke_scale != "micro" and pos2.size > 0 and float(np.median(pos2)) < 0.52:
            arr = np.clip(np.maximum(arr, gaussian_filter(arr, sigma=0.45) * 1.35), 0.0, 1.0)

    return arr, f"{lang}:{font_label}", word_boxes


def _pick_marginalia_phrase(
    marg_rng: np.random.Generator,
    kind: str,
    lang: str,
    char_blacklist: frozenset[str],
    exotic_entry: dict[str, str] | None,
) -> str:
    """Sample an authentic short phrase (1-3 words or folio) in the page's script."""
    def _clean(s: str) -> str:
        return _filter_blacklisted_chars(s, char_blacklist).strip() if char_blacklist else s.strip()

    if exotic_entry is not None:
        cs = exotic_entry["charset"]
        n_ch = int(marg_rng.integers(2, 6)) if kind in ("folio", "catchword", "interlinear") else int(marg_rng.integers(3, 8))
        return "".join(cs[int(marg_rng.integers(0, len(cs)))] for _ in range(n_ch))

    if lang == "hebrew":
        if kind == "top_header":
            pool = HEBREW_MARGINALIA_HEADERS + PRINTED_HEBREW_HEADERS[:8]
            for _ in range(6):
                cand = _clean(str(pool[int(marg_rng.integers(0, len(pool)))]))
                if len(cand) >= 2:
                    return cand
        elif kind == "folio":
            for _ in range(8):
                cand = _clean(str(HEBREW_FOLIOS[int(marg_rng.integers(0, len(HEBREW_FOLIOS)))]))
                if len(cand) >= 2:
                    return cand
        elif kind == "interlinear":
            for _ in range(8):
                cand = _clean(str(HEBREW_INTERLINEAR[int(marg_rng.integers(0, len(HEBREW_INTERLINEAR)))]))
                if len(cand) >= 2:
                    return cand
        elif kind == "side_margin":
            if marg_rng.random() < 0.55:
                cand = _clean(str(HEBREW_MARGIN_NOTES[int(marg_rng.integers(0, len(HEBREW_MARGIN_NOTES)))]))
                if len(cand) >= 2:
                    return cand
        # Fallback / catchword / general short 1-2 Hebrew words
        short_w = [w for w in HEBREW_WORDS if 2 <= len(w) <= 6 and (not char_blacklist or not any(c in char_blacklist for c in w))]
        if not short_w:
            short_w = [w for w in HEBREW_WORDS if not char_blacklist or not any(c in char_blacklist for c in w)] or HEBREW_WORDS
        n_w = 1 if kind in ("catchword", "folio") or marg_rng.random() < 0.55 else 2
        return " ".join(str(short_w[int(marg_rng.integers(0, len(short_w)))]) for _ in range(n_w))

    if lang == "cjk":
        n_ch = int(marg_rng.integers(2, 4)) if kind in ("folio", "catchword", "interlinear") else int(marg_rng.integers(2, 6))
        return "".join(CJK_CHARS[int(marg_rng.integers(0, len(CJK_CHARS)))] for _ in range(n_ch))

    word_map = {
        "latin": LATIN_WORDS,
        "cyrillic": CYRILLIC_WORDS,
        "greek": GREEK_WORDS,
        "georgian": GEORGIAN_WORDS,
    }
    pool_w = word_map.get(lang, LATIN_WORDS)
    if kind == "folio":
        return str(LATIN_FOLIOS[int(marg_rng.integers(0, len(LATIN_FOLIOS)))])
    if kind == "interlinear" and lang == "latin":
        return str(LATIN_INTERLINEAR[int(marg_rng.integers(0, len(LATIN_INTERLINEAR)))])
    if kind == "top_header" and lang == "latin" and marg_rng.random() < 0.45:
        return str(PRINTED_LATIN_HEADERS[int(marg_rng.integers(0, len(PRINTED_LATIN_HEADERS)))])
    n_w = 1 if kind in ("catchword", "folio") or marg_rng.random() < 0.50 else 2
    return " ".join(str(pool_w[int(marg_rng.integers(0, len(pool_w)))]) for _ in range(n_w))


def _render_aux_phrase_patch(
    marg_rng: np.random.Generator,
    text: str,
    font_source: str | bytes,
    target_font_px: int,
    *,
    lang: str,
    char_blacklist: frozenset[str],
    exotic_entry: dict[str, str] | None,
    is_printed: bool,
    stroke_scale: str,
) -> tuple[np.ndarray, float, float, float, float] | None:
    """Render a short 1-3 word marginalia phrase onto a tight 1x float32 patch with exact baseline."""
    if not text.strip():
        return None
    if lang == "hebrew":
        text = _hebrew_visual_text(text)
    ss = 2
    font_px = max(13, int(target_font_px))
    try:
        font = _load_pil_font(font_source, font_px * ss)
        if exotic_entry is not None:
            probe_w = exotic_entry["charset"][:4]
        elif lang == "hebrew":
            probe_w = _filter_blacklisted_chars("שלום", char_blacklist) or "א"
        else:
            probe_w = {"latin": "Hamb", "cyrillic": "Прив", "greek": "Καλη", "georgian": "გამა", "cjk": "漢字"}.get(lang, "Hamb")
        pbb = font.getbbox(probe_w)
        if pbb is not None and pbb[3] > pbb[1]:
            actual_h = (pbb[3] - pbb[1]) / float(ss)
            target_h = max(11.0, float(font_px) * 0.74)
            if actual_h < target_h * 0.78 or actual_h > target_h * 1.40:
                fix = float(np.clip(target_h / max(actual_h, 2.0), 0.55, 2.8))
                font_px = max(13, int(round(font_px * fix)))
                font = _load_pil_font(font_source, font_px * ss)
    except Exception:
        return None

    # Measure exact non-descender baseline y_rel in ss coordinates
    baseline_y_rel: float | None = None
    ref_str = (
        (_filter_blacklisted_chars("בדהוחטיכלמנסעפצרת", char_blacklist)[:6] or "מ")
        if lang == "hebrew"
        else (exotic_entry["charset"][:4] if exotic_entry is not None else "Hambx")
    )
    try:
        rbb = font.getbbox(ref_str)
        if rbb is not None and rbb[3] > rbb[1]:
            baseline_y_rel = float(rbb[3])
    except Exception:
        baseline_y_rel = None

    words = [w for w in text.split(" ") if w]
    if not words:
        return None

    word_items: list[tuple[str, tuple[int, int, int, int]]] = []
    for w in words:
        try:
            bb = font.getbbox(w)
        except Exception:
            continue
        if bb is not None and bb[2] > bb[0] and bb[3] > bb[1]:
            word_items.append((w, bb))
    if not word_items:
        return None

    space_ss = max(4.0, font_px * ss * float(marg_rng.uniform(0.30, 0.50)))
    pad_ss = 8 * ss
    max_bh = max(bb[3] - bb[1] for _, bb in word_items)
    tot_bw = int(round(sum(bb[2] - bb[0] for _, bb in word_items) + space_ss * max(0, len(word_items) - 1)))
    cw = tot_bw + pad_ss * 2
    ch = max_bh + pad_ss * 2
    if cw < 16 * ss or ch < 8 * ss:
        return None

    patch_ss = Image.new("L", (cw, ch), 0)
    cx = float(pad_ss)
    y_origin = float(pad_ss) - float(min(bb[1] for _, bb in word_items))
    base_ys_1x: list[float] = []
    for w, bb in word_items:
        bw = bb[2] - bb[0]
        bh = bb[3] - bb[1]
        wp = 6 * ss
        w_im = Image.new("L", (bw + wp * 2, bh + wp * 2), 0)
        try:
            ImageDraw.Draw(w_im).text((wp - bb[0], wp - bb[1]), w, font=font, fill=255)
        except OSError:
            continue
        ang = 0.0 if is_printed else float(marg_rng.uniform(-2.6, 2.6))
        if abs(ang) > 0.4:
            w_im = w_im.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False)
        wy = y_origin + (0.0 if is_printed else float(marg_rng.uniform(-1.0, 1.0)) * ss)
        px0 = int(round(cx - wp))
        py0 = int(round(wy + bb[1] - wp))
        x1_c = max(0, px0)
        y1_c = max(0, py0)
        x2_c = min(cw, px0 + w_im.width)
        y2_c = min(ch, py0 + w_im.height)
        if x2_c > x1_c and y2_c > y1_c:
            sub = w_im.crop((x1_c - px0, y1_c - py0, x2_c - px0, y2_c - py0))
            dst = patch_ss.crop((x1_c, y1_c, x2_c, y2_c))
            patch_ss.paste(Image.fromarray(np.maximum(np.asarray(dst), np.asarray(sub)), mode="L"), (x1_c, y1_c))
            wy_top = (wy + bb[1]) / float(ss)
            wy_bot = (wy + bb[3]) / float(ss)
            if baseline_y_rel is not None:
                wy_base = float(np.clip((wy + baseline_y_rel) / float(ss), wy_top + 0.35 * (wy_bot - wy_top), wy_bot))
            else:
                wy_base = wy_top + 0.86 * (wy_bot - wy_top)
            base_ys_1x.append(wy_base)
        cx += bw + space_ss

    if not base_ys_1x:
        return None

    pw = max(8, int(round(cw / float(ss))))
    ph = max(6, int(round(ch / float(ss))))
    arr = np.asarray(patch_ss.resize((pw, ph), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    pos = arr[arr > 0.12]
    if pos.size < 6:
        return None
    p92 = float(np.percentile(pos, 92))
    if p92 < 0.88:
        arr = np.clip((arr / max(p92, 0.35)) ** 0.85, 0.0, 1.0)
    if stroke_scale != "micro" and float(np.median(arr[arr > 0.12])) < 0.52:
        arr = np.clip(np.maximum(arr, gaussian_filter(arr, sigma=0.4) * 1.3), 0.0, 1.0)

    # Tighten vertically and measure exact horizontal ink extent
    col_mask = (arr > 0.14).any(axis=0)
    row_mask = (arr > 0.14).any(axis=1)
    if not np.any(col_mask) or not np.any(row_mask):
        return None
    c_idx = np.nonzero(col_mask)[0]
    r_idx = np.nonzero(row_mask)[0]
    x_ink_start = float(c_idx[0])
    x_ink_end = float(c_idx[-1])
    actual_glyph_h = float(r_idx[-1] - r_idx[0] + 1)
    # Require clear, legible marginalia (no blurry 1-glyph/dot specks)
    if (x_ink_end - x_ink_start) < 22.0 or actual_glyph_h < 8.5 or int((arr > 0.25).sum()) < 36:
        return None
    y_base = float(np.clip(float(np.median(base_ys_1x)), float(r_idx[0]) + 0.35 * actual_glyph_h, float(r_idx[-1]) + 0.5))
    return arr, y_base, x_ink_start, x_ink_end, actual_glyph_h


def _draw_marginalia_and_aux_lines(
    marg_rng: np.random.Generator,
    alpha_ink: np.ndarray,
    alpha_ink2: np.ndarray,
    active_line_ys: list[float],
    line_spacing: float,
    *,
    vis_h: int,
    vis_w: int,
    pad: int,
    page_box: tuple[float, float, float, float] | None,
    composition: str,
    domain_resolved: str,
    font_meta: dict | None,
    want_flags: dict[str, bool],
    side_margin_rect: tuple[float, float, float, float] | None,
    pen_resolved: str,
    stroke_scale: str,
    curl_resolved: str = "off",
    baselines_out: list[dict] | None,
) -> int:
    """Draw authentic marginalia, short headings, folios, catchwords, and interlinear insertions.

    Every element is checked for zero ink collision against ``alpha_ink``/``alpha_ink2`` and placed
    inside safe paper bounds, emitting exact ground-truth baselines with reading-order metadata.
    Returns the number of marginalia/auxiliary lines placed.
    """
    H, W = alpha_ink.shape
    hand_heb, other_heb = _hebrew_font_catalog()
    printed_heb = _printed_hebrew_fonts()
    sys_fonts = _system_font_catalog()

    # Resolve font/language metadata (reuse page's own hand when available)
    if font_meta and font_meta.get("font_source") is not None:
        font_source = font_meta["font_source"]
        lang = str(font_meta["lang"])
        rtl = bool(font_meta["rtl"])
        char_blacklist = font_meta.get("char_blacklist", frozenset())
        base_font_px = int(font_meta.get("base_font_px", max(14, int(round(line_spacing * 0.72)))))
        is_printed_font = bool(font_meta.get("is_printed_font", False))
        exotic_entry = font_meta.get("exotic_entry")
    else:
        # Non-font domains (casia_online, math_notes, asemic): pick matching script/Latin hand
        if domain_resolved == "casia_online" and sys_fonts["cjk"]:
            font_source = sys_fonts["cjk"][int(marg_rng.integers(0, len(sys_fonts["cjk"])))]
            lang, rtl = "cjk", False
        elif domain_resolved in ("hebrew_hand", "hebrew_all") and (hand_heb or other_heb):
            pool = hand_heb or other_heb
            font_source = _hebrew_font_bytes(pool[int(marg_rng.integers(0, len(pool)))])
            lang, rtl = "hebrew", True
        elif sys_fonts["latin_hand"]:
            font_source = sys_fonts["latin_hand"][int(marg_rng.integers(0, len(sys_fonts["latin_hand"])))]
            lang, rtl = "latin", False
        else:
            return 0
        char_blacklist = frozenset()
        base_font_px = max(14, int(round(line_spacing * 0.72)))
        is_printed_font = False
        exotic_entry = None

    top_m, bot_m, left_m, right_m = page_box if page_box is not None else (0.04, 0.04, 0.04, 0.04)
    curl_pad_y = (0.048 * vis_w) if curl_resolved != "off" else 0.0
    curl_pad_x = (0.042 * vis_h) if curl_resolved != "off" else 0.0
    tilt_top = max(curl_pad_y, 0.026 * vis_w if top_m > 1e-4 else 0.0)
    tilt_bot = max(curl_pad_y, 0.026 * vis_w if bot_m > 1e-4 else 0.0)
    safe_x0 = float(pad) + vis_w * (left_m + 0.028) + curl_pad_x
    safe_x1 = float(pad) + vis_w * (1.0 - right_m - 0.028) - curl_pad_x
    safe_y0 = float(pad) + vis_h * (top_m + 0.022) + tilt_top
    safe_y1 = float(pad) + vis_h * (1.0 - bot_m - 0.022) - tilt_bot
    if safe_x1 - safe_x0 < 100.0 or safe_y1 - safe_y0 < 100.0:
        return 0

    is_spread = composition == "two_page_spread"
    mid_x = float(W) * 0.5
    if is_spread:
        page_rects = [
            ("right", (mid_x + 20.0, safe_y0, safe_x1, safe_y1)),
            ("left", (safe_x0, safe_y0, mid_x - 20.0, safe_y1)),
        ]
    else:
        page_rects = [("single", (safe_x0, safe_y0, safe_x1, safe_y1))]

    # Occupied ink mask (updated live so no two marginalia ever overlap body ink or each other)
    alpha_busy = np.maximum(alpha_ink, alpha_ink2).copy()
    placed_count = 0

    def _try_place(
        patch: np.ndarray,
        y_base_rel: float,
        x_ink_start: float,
        x_ink_end: float,
        actual_h: float,
        x0: float,
        y0: float,
        rect: tuple[float, float, float, float],
        *,
        kind: str,
        block_rank: int = 0,
        use_sec_ink: bool = False,
        underline: bool = False,
    ) -> bool:
        nonlocal placed_count
        ph, pw = patch.shape
        rx0, ry0, rx1, ry1 = rect
        ix0 = int(round(x0))
        iy0 = int(round(y0))
        if ix0 < int(math.ceil(rx0)) or iy0 < int(math.ceil(ry0)):
            return False
        if ix0 + pw > int(math.floor(rx1)) or iy0 + ph > int(math.floor(ry1)):
            return False
        if ix0 < 2 or iy0 < 2 or ix0 + pw >= W - 2 or iy0 + ph >= H - 2:
            return False
        # Require clean blank paper under the patch (+4px clearance halo so ascenders/descenders never collide)
        pad_c = 4
        roi = alpha_busy[max(0, iy0 - pad_c) : min(H, iy0 + ph + pad_c), max(0, ix0 - pad_c) : min(W, ix0 + pw + pad_c)]
        if float((roi > 0.08).mean()) > 0.004:
            return False

        target = alpha_ink2 if use_sec_ink else alpha_ink
        target[iy0 : iy0 + ph, ix0 : ix0 + pw] = np.maximum(target[iy0 : iy0 + ph, ix0 : ix0 + pw], patch)
        alpha_busy[iy0 : iy0 + ph, ix0 : ix0 + pw] = np.maximum(alpha_busy[iy0 : iy0 + ph, ix0 : ix0 + pw], patch)

        y_base = float(iy0) + y_base_rel
        xb0 = float(ix0) + x_ink_start
        xb1 = float(ix0) + x_ink_end

        if underline and (iy0 + ph + 5) < int(math.floor(ry1)):
            ul_y = int(round(y_base + float(marg_rng.uniform(2.0, 4.0))))
            ux0 = max(2, int(round(xb0 - 2.0)))
            ux1 = min(W - 3, int(round(xb1 + 2.0)))
            if ux1 > ux0 + 6 and 2 <= ul_y < H - 3:
                xs_u = np.arange(ux0, ux1 + 1, dtype=np.float32)
                wob = np.sin(np.linspace(0.0, float(marg_rng.uniform(1.5, 4.0)), xs_u.size)) * float(marg_rng.uniform(0.4, 1.1))
                for xu, du in zip(xs_u, wob):
                    yu = int(round(ul_y + du))
                    if 1 <= yu < H - 1:
                        target[yu : yu + 2, int(xu)] = np.maximum(target[yu : yu + 2, int(xu)], 0.85)
                        alpha_busy[yu : yu + 2, int(xu)] = np.maximum(alpha_busy[yu : yu + 2, int(xu)], 0.85)

        if baselines_out is not None:
            xs = np.linspace(xb0, xb1, 16, dtype=np.float32)
            ys = np.full(16, y_base, dtype=np.float32)
            pts = np.stack([xs, ys], axis=-1)
            eff_ls = max(12.0, min(line_spacing, actual_h / 0.62))
            baselines_out.append(
                {
                    "pts": pts,
                    "flat_y": float(y_base),
                    "flat_x": float(0.5 * (xb0 + xb1)),
                    "rtl": bool(rtl),
                    "is_marginalia": True,
                    "marginalia_kind": kind,
                    "local_line_spacing": float(eff_ls),
                    "block_rank": int(block_rank),
                }
            )
        placed_count += 1
        return True

    def _body_y_extent(rect: tuple[float, float, float, float]) -> tuple[float, float]:
        rx0, ry0, rx1, ry1 = rect
        sub = alpha_ink[int(ry0) : int(ry1), int(rx0) : int(rx1)]
        rows = np.nonzero((sub > 0.15).any(axis=1))[0]
        if rows.size > 0:
            return float(int(ry0) + int(rows[0])), float(int(ry0) + int(rows[-1]))
        if active_line_ys:
            return float(min(active_line_ys) - 0.8 * line_spacing), float(max(active_line_ys) + 0.25 * line_spacing)
        return ry0 + 0.15 * (ry1 - ry0), ry1 - 0.15 * (ry1 - ry0)

    # 1. Top Heading / Running Header (1-3 words, right/center/left aligned, 35% underlined)
    if want_flags.get("top_header"):
        for _, rect in page_rects:
            if is_spread and marg_rng.random() < 0.35:
                continue
            body_top, _ = _body_y_extent(rect)
            avail_h = body_top - rect[1]
            if avail_h < 18.0:
                continue
            hdr_font_src = font_source
            hdr_printed = is_printed_font
            hdr_bl = char_blacklist
            if lang == "hebrew" and printed_heb and marg_rng.random() < 0.25:
                ch_p = printed_heb[int(marg_rng.integers(0, len(printed_heb)))]
                hdr_font_src = _hebrew_font_bytes(ch_p)
                hdr_printed = True
                hdr_bl = _font_char_blacklist(Path(ch_p).name)
            hdr_px = max(12, min(int(round(avail_h * 0.72)), int(round(base_font_px * float(marg_rng.uniform(0.78, 1.04))))))
            phrase = _pick_marginalia_phrase(marg_rng, "top_header", lang, hdr_bl, exotic_entry)
            rendered = _render_aux_phrase_patch(
                marg_rng, phrase, hdr_font_src, hdr_px,
                lang=lang, char_blacklist=hdr_bl, exotic_entry=exotic_entry,
                is_printed=hdr_printed, stroke_scale=stroke_scale,
            )
            if rendered is None:
                continue
            patch, y_b, xs_i, xe_i, ah = rendered
            ph, pw = patch.shape
            if ph + 4 > avail_h:
                continue
            y0 = float(marg_rng.uniform(rect[1] + 2.0, max(rect[1] + 2.0, body_top - ph - 4.0)))
            u_align = float(marg_rng.random())
            if rtl:
                if u_align < 0.55:
                    x0 = rect[2] - pw - float(marg_rng.uniform(6.0, 26.0))
                elif u_align < 0.88:
                    x0 = 0.5 * (rect[0] + rect[2] - pw) + float(marg_rng.uniform(-14.0, 14.0))
                else:
                    x0 = rect[0] + float(marg_rng.uniform(6.0, 26.0))
            else:
                if u_align < 0.55:
                    x0 = rect[0] + float(marg_rng.uniform(6.0, 26.0))
                elif u_align < 0.88:
                    x0 = 0.5 * (rect[0] + rect[2] - pw) + float(marg_rng.uniform(-14.0, 14.0))
                else:
                    x0 = rect[2] - pw - float(marg_rng.uniform(6.0, 26.0))
            x0 = float(np.clip(x0, rect[0] + 2.0, max(rect[0] + 2.0, rect[2] - pw - 2.0)))
            _try_place(
                patch, y_b, xs_i, xe_i, ah, x0, y0, rect,
                kind="top_header", block_rank=0, underline=bool(marg_rng.random() < 0.35),
            )

    # 2. Corner Folio / Page Number (top or bottom outer corner)
    if want_flags.get("folio"):
        for side_name, rect in page_rects:
            if is_spread and marg_rng.random() < 0.30:
                continue
            body_top, body_bot = _body_y_extent(rect)
            fol_px = max(11, int(round(base_font_px * float(marg_rng.uniform(0.60, 0.82)))))
            phrase = _pick_marginalia_phrase(marg_rng, "folio", lang, char_blacklist, exotic_entry)
            rendered = _render_aux_phrase_patch(
                marg_rng, phrase, font_source, fol_px,
                lang=lang, char_blacklist=char_blacklist, exotic_entry=exotic_entry,
                is_printed=is_printed_font, stroke_scale=stroke_scale,
            )
            if rendered is None:
                continue
            patch, y_b, xs_i, xe_i, ah = rendered
            ph, pw = patch.shape
            place_top = (body_top - rect[1] >= ph + 4) and (marg_rng.random() < 0.68 or (rect[3] - body_bot < ph + 4))
            if place_top and (body_top - rect[1] >= ph + 4):
                y0 = float(marg_rng.uniform(rect[1] + 2.0, max(rect[1] + 2.0, body_top - ph - 3.0)))
            elif (rect[3] - body_bot >= ph + 4):
                y0 = float(marg_rng.uniform(body_bot + 3.0, max(body_bot + 3.0, rect[3] - ph - 2.0)))
            else:
                continue
            # Prefer right corner for RTL or outer corner on spreads
            if side_name == "right" or (rtl and marg_rng.random() < 0.72):
                x_cands = [rect[2] - pw - float(marg_rng.uniform(4.0, 20.0)), rect[0] + float(marg_rng.uniform(4.0, 20.0))]
            else:
                x_cands = [rect[0] + float(marg_rng.uniform(4.0, 20.0)), rect[2] - pw - float(marg_rng.uniform(4.0, 20.0))]
            for xc in x_cands:
                xc = float(np.clip(xc, rect[0] + 2.0, max(rect[0] + 2.0, rect[2] - pw - 2.0)))
                if _try_place(patch, y_b, xs_i, xe_i, ah, xc, y0, rect, kind="folio_num", block_rank=0):
                    break

    # 3. Bottom Catchword / Short Footer (1-2 words below last body line)
    if want_flags.get("catchword"):
        for _, rect in page_rects:
            if is_spread and marg_rng.random() < 0.40:
                continue
            _, body_bot = _body_y_extent(rect)
            avail_bot = rect[3] - body_bot
            if avail_bot < 18.0:
                continue
            cw_px = max(11, min(int(round(avail_bot * 0.72)), int(round(base_font_px * float(marg_rng.uniform(0.66, 0.88))))))
            phrase = _pick_marginalia_phrase(marg_rng, "catchword", lang, char_blacklist, exotic_entry)
            rendered = _render_aux_phrase_patch(
                marg_rng, phrase, font_source, cw_px,
                lang=lang, char_blacklist=char_blacklist, exotic_entry=exotic_entry,
                is_printed=is_printed_font, stroke_scale=stroke_scale,
            )
            if rendered is None:
                continue
            patch, y_b, xs_i, xe_i, ah = rendered
            ph, pw = patch.shape
            if ph + 4 > avail_bot:
                continue
            y0 = float(marg_rng.uniform(body_bot + 3.0, max(body_bot + 3.0, rect[3] - ph - 3.0)))
            # Traditional Hebrew catchword sits bottom-left; LTR sits bottom-right
            u_a = float(marg_rng.random())
            if rtl:
                x0 = (rect[0] + float(marg_rng.uniform(8.0, 32.0))) if u_a < 0.65 else (
                    0.5 * (rect[0] + rect[2] - pw) if u_a < 0.85 else rect[2] - pw - float(marg_rng.uniform(8.0, 32.0))
                )
            else:
                x0 = (rect[2] - pw - float(marg_rng.uniform(8.0, 32.0))) if u_a < 0.65 else (
                    0.5 * (rect[0] + rect[2] - pw) if u_a < 0.85 else rect[0] + float(marg_rng.uniform(8.0, 32.0))
                )
            x0 = float(np.clip(x0, rect[0] + 2.0, max(rect[0] + 2.0, rect[2] - pw - 2.0)))
            _try_place(patch, y_b, xs_i, xe_i, ah, x0, y0, rect, kind="catchword", block_rank=0)

    # 4. Interlinear Insertions / Corrections (1-3 tiny words squeezed into clear inter-line gaps)
    if want_flags.get("interlinear") and len(active_line_ys) >= 3 and line_spacing >= 22.0:
        n_inter = int(marg_rng.choice([1, 2, 3], p=[0.42, 0.38, 0.20]))
        # Build candidate vertical gap centers: prioritize wider paragraph breaks, then midpoints between consecutive lines
        gap_cands: list[tuple[float, float]] = []
        sorted_ys = sorted(active_line_ys)
        for i in range(len(sorted_ys) - 1):
            dy = sorted_ys[i + 1] - sorted_ys[i]
            if dy >= 1.55 * line_spacing:
                # Wide paragraph-break gap: center cleanly between lines
                gap_cands.append((sorted_ys[i] + 0.55 * dy, dy))
            elif dy >= 24.0:
                # Standard inter-line gap: midpoint above lower line's ascenders
                gap_cands.append((sorted_ys[i] + 0.36 * dy, dy))
        if gap_cands:
            marg_rng.shuffle(gap_cands)
            inter_placed = 0
            for gy_center, dy_gap in gap_cands:
                if inter_placed >= n_inter:
                    break
                scale_cap = 0.66 if dy_gap >= 1.55 * line_spacing else 0.48
                inter_px = max(13, min(int(round(dy_gap * scale_cap)), int(round(base_font_px * float(marg_rng.uniform(0.58, 0.76))))))
                phrase = _pick_marginalia_phrase(marg_rng, "interlinear", lang, char_blacklist, exotic_entry)
                rendered = _render_aux_phrase_patch(
                    marg_rng, phrase, font_source, inter_px,
                    lang=lang, char_blacklist=char_blacklist, exotic_entry=exotic_entry,
                    is_printed=False, stroke_scale=stroke_scale,
                )
                if rendered is None:
                    continue
                patch, y_b, xs_i, xe_i, ah = rendered
                ph, pw = patch.shape
                # Pick a page rect (trimmed to exclude any reserved side margin so interlinear stays over body text)
                _, rect = page_rects[int(marg_rng.integers(0, len(page_rects)))]
                ix_lo, ix_hi = rect[0] + 8.0, rect[2] - pw - 8.0
                if side_margin_rect is not None:
                    sm_x0, _, sm_x1, _ = side_margin_rect
                    if sm_x0 < 0.5 * (rect[0] + rect[2]):
                        ix_lo = max(ix_lo, sm_x1 + 8.0)
                    else:
                        ix_hi = min(ix_hi, sm_x0 - pw - 8.0)
                if ix_hi <= ix_lo + 8.0:
                    continue
                use_sec = bool(pen_resolved != "faint_pencil" and marg_rng.random() < 0.20)
                y0_base = gy_center - 0.55 * ph
                placed_here = False
                for _ in range(10):
                    xc = float(marg_rng.uniform(ix_lo, ix_hi))
                    yc = y0_base + float(marg_rng.uniform(-3.0, 3.0))
                    if _try_place(patch, y_b, xs_i, xe_i, ah, xc, yc, rect, kind="interlinear", block_rank=0, use_sec_ink=use_sec):
                        inter_placed += 1
                        placed_here = True
                        break
                if placed_here:
                    continue

    # 5. Side Marginalia Block (1-3 stacked short lines in reserved outer margin column)
    if want_flags.get("side_margin") and side_margin_rect is not None:
        mx0, my0, mx1, my1 = side_margin_rect
        mx0 = max(mx0, safe_x0)
        mx1 = min(mx1, safe_x1)
        my0 = max(my0, safe_y0)
        my1 = min(my1, safe_y1)
        m_w = mx1 - mx0
        if m_w >= 68.0 and (my1 - my0) >= 80.0:
            n_mlines = int(marg_rng.choice([1, 2, 3], p=[0.35, 0.40, 0.25]))
            m_px = max(14, int(round(base_font_px * float(marg_rng.uniform(0.68, 0.86)))))
            m_step = max(15.0, min(line_spacing * 0.85, m_px * 1.38))
            use_sec = bool(pen_resolved != "faint_pencil" and marg_rng.random() < 0.25)
            block_h = n_mlines * m_step
            y_start_m = float(marg_rng.uniform(my0 + 0.12 * (my1 - my0), max(my0 + 0.12 * (my1 - my0), my1 - block_h - 12.0)))
            # Keep inside the owning half-page rect if spread
            m_rect = (mx0, my0, mx1, my1)
            for li in range(n_mlines):
                for _ in range(4):
                    phrase = _pick_marginalia_phrase(marg_rng, "side_margin", lang, char_blacklist, exotic_entry)
                    rendered = _render_aux_phrase_patch(
                        marg_rng, phrase, font_source, m_px,
                        lang=lang, char_blacklist=char_blacklist, exotic_entry=exotic_entry,
                        is_printed=False, stroke_scale=stroke_scale,
                    )
                    if rendered is None:
                        continue
                    patch, y_b, xs_i, xe_i, ah = rendered
                    ph, pw = patch.shape
                    if pw > m_w - 8.0:
                        continue
                    y_cur = y_start_m + li * m_step
                    if rtl:
                        x_cur = mx1 - pw - float(marg_rng.uniform(3.0, 10.0))
                    else:
                        x_cur = mx0 + float(marg_rng.uniform(3.0, 10.0))
                    x_cur = float(np.clip(x_cur, mx0 + 2.0, max(mx0 + 2.0, mx1 - pw - 2.0)))
                    if _try_place(patch, y_b, xs_i, xe_i, ah, x_cur, y_cur, m_rect, kind="side_margin", block_rank=1, use_sec_ink=use_sec):
                        break

    return placed_count


def _add_messy_annotations(
    rng: np.random.Generator,
    alpha: np.ndarray,
    word_boxes: list[tuple[int, int, int, int]],
    line_ys: list[float],
    stroke_px: float,
    allow_diagrams: bool = True,
    allow_text_markers: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Add authentic human notebook edits, thin hand-drawn diagrams/axes, brackets & optional 2nd-color ink."""
    H, W = alpha.shape
    ss = 2
    layer = Image.new("L", (W * ss, H * ss), 0)
    layer2 = Image.new("L", (W * ss, H * ss), 0)
    draw = ImageDraw.Draw(layer)
    draw2 = ImageDraw.Draw(layer2)
    w_draw = max(2, int(round(stroke_px * ss * float(rng.uniform(0.85, 1.2)))))
    w_thin = max(2, int(round(max(1.1, stroke_px * 0.72) * ss)))
    use_second_color = bool(rng.random() < 0.42)

    # 1. Crossed-out words (dense overlapping loop/zigzag scribbles over 1-2 words)
    if word_boxes and rng.random() < 0.65:
        n_cross = int(rng.integers(1, min(3, len(word_boxes)) + 1))
        chosen = rng.choice(len(word_boxes), size=n_cross, replace=False)
        for idx in chosen:
            x0, y0, x1, y1 = word_boxes[int(idx)]
            if x1 - x0 < 12 or y1 - y0 < 6:
                continue
            pts = []
            steps = int(rng.integers(12, 24))
            for k in range(steps):
                t = k / max(1, steps - 1)
                px = x0 + (x1 - x0) * t + float(rng.uniform(-3, 3))
                py = (y0 + y1) * 0.5 + (y1 - y0) * 0.45 * math.sin(t * math.pi * float(rng.uniform(4.5, 8.5))) + float(rng.uniform(-2, 2))
                pts.append((px * ss, py * ss))
            draw.line(pts, fill=245, width=w_draw, joint="curve")

    # 2. Hand-drawn underlines or circled words/dates (like wild_01, wild_02, wild_03)
    if word_boxes and rng.random() < 0.60:
        x0, y0, x1, y1 = word_boxes[int(rng.integers(0, len(word_boxes)))]
        target_d = draw2 if (use_second_color and rng.random() < 0.45) else draw
        if x1 - x0 >= 14:
            if rng.random() < 0.45:
                # Hand-drawn oval circle around word/number
                cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                rx, ry = (x1 - x0) * 0.58 + 4.0, (y1 - y0) * 0.68 + 3.0
                cpts = []
                for k in range(28):
                    th = (k / 26.0) * 2.0 * math.pi + float(rng.uniform(-0.08, 0.08))
                    px = cx + rx * math.cos(th) + float(rng.uniform(-1.0, 1.0))
                    py = cy + ry * math.sin(th) + float(rng.uniform(-1.0, 1.0))
                    cpts.append((px * ss, py * ss))
                target_d.line(cpts, fill=240, width=w_thin, joint="curve")
            else:
                pts = []
                for k in range(8):
                    t = k / 7.0
                    px = x0 + (x1 - x0) * t
                    py = y1 + float(rng.uniform(1.5, 3.5)) + math.sin(t * math.pi) * float(rng.uniform(-1.5, 1.5))
                    pts.append((px * ss, py * ss))
                target_d.line(pts, fill=235, width=w_draw)

    # 3. Interlinear insertion like (???) or small circled/numbered annotation
    if allow_text_markers and line_ys and rng.random() < 0.45:
        ly = line_ys[int(rng.integers(0, len(line_ys)))]
        ix = float(rng.uniform(W * 0.2, W * 0.75))
        iy = ly - float(rng.uniform(8, 16))
        marker = str(rng.choice(["(???)", "(?)", "17", "1951", "*"]))
        sys_fonts = _system_font_catalog()
        pool = sys_fonts["latin_hand"]
        if pool:
            try:
                f = _load_pil_font(pool[int(rng.integers(0, len(pool)))], int(14 * ss))
                draw.text((ix * ss, iy * ss), marker, font=f, fill=230)
            except Exception:
                pass

    # 4. Short dashes, checkmarks (V) & hand-drawn arrows (like wild_05, wild_08, wild_20)
    if line_ys and rng.random() < 0.55:
        target_d = draw2 if (use_second_color and rng.random() < 0.45) else draw
        for _ in range(int(rng.integers(1, 4))):
            ly = line_ys[int(rng.integers(0, len(line_ys)))]
            dx0 = float(rng.uniform(W * 0.14, W * 0.80))
            dy0 = ly - float(rng.uniform(4, 12))
            kind = int(rng.integers(0, 3))
            if kind == 0:  # checkmark V
                target_d.line(
                    [((dx0 - 4) * ss, (dy0 - 3) * ss), (dx0 * ss, (dy0 + 4) * ss), ((dx0 + 8) * ss, (dy0 - 8) * ss)],
                    fill=240,
                    width=w_thin,
                )
            elif kind == 1:  # small arrow ->
                alen = float(rng.uniform(14, 34))
                target_d.line(((dx0 * ss, dy0 * ss), ((dx0 + alen) * ss, dy0 * ss)), fill=240, width=w_thin)
                target_d.line(
                    [(((dx0 + alen - 5) * ss), (dy0 - 4) * ss), ((dx0 + alen) * ss, dy0 * ss), (((dx0 + alen - 5) * ss), (dy0 + 4) * ss)],
                    fill=240,
                    width=w_thin,
                )
            else:  # dash
                dlen = float(rng.uniform(8, 22))
                target_d.line(((dx0 * ss, dy0 * ss), ((dx0 + dlen) * ss, (dy0 + float(rng.uniform(-2, 2))) * ss)), fill=235, width=w_draw)

    # 5. Thin hand-drawn math diagram: coordinate axes + sketched parabola/curve + margin curly bracket (Upgrade 7)
    if allow_diagrams and rng.random() < 0.38:
        ax_d = draw
        curve_d = draw2 if use_second_color else draw
        ox = float(rng.uniform(W * 0.22, W * 0.62))
        oy = float(rng.uniform(H * 0.35, H * 0.78))
        ax_w = float(rng.uniform(62, 118))
        ax_h = float(rng.uniform(48, 92))
        # X & Y axes with slight human hand wobble + arrowheads
        x_pts = [((ox - 10 + (ax_w + 10) * t) * ss, (oy + float(rng.uniform(-1.0, 1.0))) * ss) for t in np.linspace(0, 1, 7)]
        y_pts = [((ox + float(rng.uniform(-1.0, 1.0))) * ss, (oy + 10 - (ax_h + 10) * t) * ss) for t in np.linspace(0, 1, 7)]
        ax_d.line(x_pts, fill=240, width=w_thin)
        ax_d.line(y_pts, fill=240, width=w_thin)
        # Arrowheads
        ax_d.line([((ox + ax_w - 5) * ss, (oy - 4) * ss), ((ox + ax_w) * ss, oy * ss), ((ox + ax_w - 5) * ss, (oy + 4) * ss)], fill=240, width=w_thin)
        ax_d.line([((ox - 4) * ss, (oy - ax_h + 5) * ss), (ox * ss, (oy - ax_h) * ss), ((ox + 4) * ss, (oy - ax_h + 5) * ss)], fill=240, width=w_thin)
        # Sketched parabola / bell curve / tangent line (in secondary color like wild_08 & wild_27!)
        c_pts = []
        mode = int(rng.integers(0, 3))
        for k in range(28):
            t = k / 27.0
            px = ox + 6.0 + t * (ax_w - 14.0)
            if mode == 0:  # downward parabola (wild_27)
                py = oy - ax_h * 0.82 * (1.0 - (2.0 * t - 1.0) ** 2)
            elif mode == 1:  # damped wave / cubic (wild_08)
                py = oy - ax_h * (0.48 + 0.34 * math.sin(t * 1.9 * math.pi))
            else:  # sloped tangent line
                py = oy - ax_h * (0.15 + 0.72 * t)
            c_pts.append((px * ss, (py + float(rng.uniform(-0.8, 0.8))) * ss))
        curve_d.line(c_pts, fill=245, width=max(w_thin, w_draw), joint="curve")

    ann1 = np.asarray(layer.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ann2 = np.asarray(layer2.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return np.maximum(alpha, ann1), ann2


def _apply_pen_physics(
    rng: np.random.Generator,
    alpha: np.ndarray,
    pen: str,
    stroke_scale: str,
    allow_dilate: bool = True,
    preserve_gaps: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha_gt, ink_vis): continuous clean GT mask + textured visual ink absorption.

    Separating visual pen texture (ballpoint pressure/skips, graphite tooth) from the semantic
    alpha_gt mask prevents artificial holes and broken centerlines in ground truth.
    """
    if not np.any(alpha > 0.05):
        z = alpha.astype(np.float32)
        return z, z
    H, W = alpha.shape
    mask = alpha > 0.35
    if mask.any():
        r_med = float(np.median(distance_transform_edt(mask)[mask]))
    else:
        r_med = 1.0
    target_r = {"micro": 0.85, "fine": 1.10, "medium": 1.65, "thick": 3.2}[stroke_scale]
    # Only thin genuinely overly bold strokes; never erode micro/hairline or thick marker strokes into fragments
    if stroke_scale not in ("micro", "thick") and r_med > max(1.65, target_r * 1.50):
        alpha = np.minimum(alpha, gaussian_filter(binary_erosion(alpha > 0.35, iterations=1).astype(np.float32), sigma=0.65) * 1.15)
    elif allow_dilate and stroke_scale == "thick" and r_med < target_r * 0.85:
        n_dil = int(rng.choice([1, 1, 2])) if r_med < 1.8 else 1
        if preserve_gaps:
            # Hard dilation can seal counters in small Hebrew handwriting.
            # Keep the original stroke core and allow only a soft ink fringe.
            fringe = gaussian_filter(mask.astype(np.float32), sigma=0.85) * 0.52
            alpha = np.maximum(alpha, fringe)
        else:
            alpha = np.maximum(alpha, gaussian_filter(binary_dilation(mask, iterations=n_dil).astype(np.float32), sigma=0.65))

    alpha_gt = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    ink_vis = alpha_gt.copy()

    if pen == "ballpoint":
        mod = 0.86 + 0.16 * _smooth_noise(rng, H, W, scale=14.0)
        skips = 0.92 + 0.12 * _smooth_noise(rng, H, W, scale=5.0)
        ink_vis = alpha_gt * np.clip(mod, 0.68, 1.12) * np.clip(skips, 0.72, 1.06)
    elif pen == "gel":
        local_density = gaussian_filter(alpha_gt, sigma=1.4)
        pooling = np.clip((local_density - 0.35) * 0.45, 0.0, 0.22)
        alpha_gt = np.clip(alpha_gt * 1.08 + pooling * (alpha_gt > 0.15), 0.0, 1.0)
        ink_vis = alpha_gt.copy()
    elif pen == "fountain":
        theta = float(rng.uniform(0, math.pi))
        gy, gx = np.gradient(alpha_gt)
        grad_mag = np.hypot(gx, gy) + 1e-5
        cos_align = np.abs((-gy * math.cos(theta) + gx * math.sin(theta)) / grad_mag)
        nib_mod = 0.80 + 0.34 * cos_align
        alpha_gt = np.clip(alpha_gt * nib_mod, 0.0, 1.0)
        ink_vis = alpha_gt.copy()
    elif pen == "graphite":
        grain = _smooth_noise(rng, H, W, scale=2.2)
        pressure = _smooth_noise(rng, H, W, scale=18.0)
        if preserve_gaps:
            # On line crops, strong short-scale tooth mottles every stroke
            # and can drown out differences from an actual second pen pass.
            tooth = np.clip(0.80 + 0.049 * grain + 0.035 * pressure, 0.68, 0.94)
        else:
            tooth = np.clip(0.80 + 0.18 * grain + 0.08 * pressure, 0.56, 1.02)
        ink_vis = alpha_gt * tooth
    elif pen == "faint_pencil":
        # Keep alpha_gt crisp & continuous; visual tooth + calibrated ink_density create realistic faint graphite
        tooth = 0.82 + 0.16 * _smooth_noise(rng, H, W, scale=2.2) + 0.07 * _smooth_noise(rng, H, W, scale=16.0)
        ink_vis = alpha_gt * np.clip(tooth, 0.60, 1.02)
    elif pen == "stylus":
        # Crisp digital tablet stylus: smooth uniform opacity with clean edges
        alpha_gt = np.clip(alpha_gt * 1.08, 0.0, 1.0)
        ink_vis = alpha_gt.copy()

    return np.clip(alpha_gt, 0.0, 1.0).astype(np.float32), np.clip(ink_vis, 0.0, 1.15).astype(np.float32)


def _load_printed_font(rng: np.random.Generator, px_size: int, lang: str = "hebrew") -> ImageFont.FreeTypeFont | None:
    """Load a crisp mechanical printed sans/serif font (strictly for non-handwriting distractors)."""
    px_size = max(10, int(round(px_size)))
    if lang == "hebrew":
        pool = _printed_hebrew_fonts()
        if pool:
            try:
                return _load_pil_font(_hebrew_font_bytes(pool[int(rng.integers(0, len(pool)))]), px_size)
            except Exception:
                pass
    sys_fonts = _system_font_catalog()
    pool = sys_fonts["latin_serif"] + sys_fonts.get("latin_sans", []) + [p for p in sys_fonts["cyrillic"] if "helvetica" in Path(p).name.lower()]
    if pool:
        try:
            return _load_pil_font(pool[int(rng.integers(0, len(pool)))], px_size)
        except Exception:
            pass
    return None


def _render_rulings(
    rng: np.random.Generator,
    H: int,
    W: int,
    ruling: str,
    line_ys: list[float],
    line_spacing: float,
    ink_k: np.ndarray,
    pad: int = 0,
    include_printed_text: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return (absorb_rule [H,W,3], rule_dist_mask [H,W], printed_txt_alpha, printed_txt_absorb).

    Option A: geometric paper media (rulings, grids, table grid lines, shaded bands, index-card lines)
    go into absorb_rule + rule_dist_mask (alpha_gt = 0, distractor = 1), whereas printed table titles
    and column heading glyphs are returned separately as foreground textual ink (alpha_gt = 1).
    """
    absorb = np.zeros((H, W, 3), dtype=np.float32)
    dist_mask = np.zeros((H, W), dtype=np.float32)
    if ruling == "blank":
        return absorb, dist_mask, None, None

    ss = 2
    img = Image.new("L", (W * ss, H * ss), 0)
    draw = ImageDraw.Draw(img)

    # Shaded alternating bands ("מחברת חכמה", like wild_10)
    if ruling == "shaded_bands":
        band_h = max(12.0, line_spacing * float(rng.uniform(0.46, 0.58)))
        for k, y in enumerate(line_ys):
            if k % 2 == 0:
                y0 = max(0, int(round((y - band_h) * ss)))
                y1 = min(H * ss, int(round(y * ss)))
                if y1 > y0:
                    draw.rectangle((0, y0, W * ss, y1), fill=220)
        band_a = np.asarray(img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        band_pal = [
            np.array([0.22, 0.14, 0.06], dtype=np.float32),  # pale blue-gray band (wild_10)
            np.array([0.15, 0.15, 0.14], dtype=np.float32),  # soft gray band
            np.array([0.16, 0.08, 0.16], dtype=np.float32),  # mint tint band
        ]
        k_band = band_pal[int(rng.integers(0, len(band_pal)))] * float(rng.uniform(0.7, 1.4))
        absorb += band_a[:, :, None] * k_band[None, None, :]
        dist_mask = np.maximum(dist_mask, (band_a > 0.15).astype(np.float32))
        return absorb, dist_mask, None, None

    # Index / recipe card: bold red top header rule + blue ruled lines below (like wild_03)
    if ruling == "index_card":
        lw = max(1, int(round(float(rng.uniform(1.0, 1.7)) * ss)))
        header_idx = min(len(line_ys) - 1, max(1, int(rng.integers(1, 4))))
        header_y = line_ys[header_idx]
        for y in line_ys:
            if y > header_y + 2.0:
                draw.line(((0, y * ss), (W * ss, y * ss)), fill=240, width=lw)
        blue_a = np.asarray(img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        k_blue = np.array([0.38, 0.24, 0.10], dtype=np.float32) * float(rng.uniform(0.8, 1.4))
        absorb += blue_a[:, :, None] * k_blue[None, None, :]
        dist_mask = np.maximum(dist_mask, (blue_a > 0.12).astype(np.float32))

        red_img = Image.new("L", (W * ss, H * ss), 0)
        red_lw = max(2, int(round(float(rng.uniform(1.8, 3.0)) * ss)))
        ImageDraw.Draw(red_img).line(((0, header_y * ss), (W * ss, header_y * ss)), fill=255, width=red_lw)
        red_a = np.asarray(red_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        k_red = np.array([0.14, 1.15, 1.25], dtype=np.float32) * float(rng.uniform(0.85, 1.35))
        absorb += red_a[:, :, None] * k_red[None, None, :]
        dist_mask = np.maximum(dist_mask, (red_a > 0.12).astype(np.float32))
        return absorb, dist_mask, None, None

    # Dense fine graph grid on yellow legal pad / 5mm notebook (Upgrade 3: directly fixes wild_05!)
    if ruling == "dense_grid":
        step = float(rng.uniform(10.0, 18.5))
        lw_h = max(1, int(round(float(rng.uniform(0.85, 1.55)) * ss)))
        lw_v = max(1, int(round(float(rng.uniform(0.95, 1.75)) * ss)))
        # Asymmetric horizontal vs vertical strength (wild_05 vertical lines were slightly stronger)
        h_val = int(rng.integers(155, 245))
        v_val = int(rng.integers(175, 255))
        major_every = int(rng.choice([0, 5, 5, 10]))
        y = float(rng.uniform(0, step))
        idx = 0
        while y < H:
            is_maj = major_every > 0 and (idx % major_every == 0)
            draw.line(((0, y * ss), (W * ss, y * ss)), fill=255 if is_maj else h_val, width=lw_h + (1 if is_maj else 0))
            y += step
            idx += 1
        x = float(rng.uniform(0, step))
        idx = 0
        while x < W:
            is_maj = major_every > 0 and (idx % major_every == 0)
            draw.line(((x * ss, 0), (x * ss, H * ss)), fill=255 if is_maj else v_val, width=lw_v + (1 if is_maj else 0))
            x += step
            idx += 1
        grid_a = np.asarray(img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        grid_a *= np.clip(0.92 + 0.12 * _smooth_noise(rng, H, W, scale=70.0), 0.72, 1.08)
        dense_pal = [
            np.array([0.48, 0.34, 0.56], dtype=np.float32),  # dark green-teal grid (wild_05 yellow pad!)
            np.array([0.52, 0.50, 0.48], dtype=np.float32),  # dark gray 5mm grid (wild_25)
            np.array([0.56, 0.32, 0.16], dtype=np.float32),  # crisp engineering blue grid (wild_08)
            np.array([0.38, 0.48, 0.56], dtype=np.float32),  # vintage brown/amber graph grid (wild_02)
        ]
        k_grid = dense_pal[int(rng.integers(0, len(dense_pal)))] * float(rng.uniform(0.75, 1.55))
        absorb += grid_a[:, :, None] * k_grid[None, None, :]
        dist_mask = np.maximum(dist_mask, (grid_a > 0.10).astype(np.float32))
        return absorb, dist_mask, None, None

    # Printed clinical / archival ledger table (wild_23, wild_26):
    # Option A: table grid lines -> distractor media (alpha_gt=0); printed title & column headings -> foreground text (alpha_gt=1)
    if ruling == "printed_table":
        vis_x0 = pad + int(rng.uniform(10, 28))
        vis_x1 = W - pad - int(rng.uniform(10, 28))
        title_px = float(rng.uniform(15.0, 30.0))
        vis_y0 = pad + int(rng.uniform(max(18.0, title_px + 4.0), max(38.0, title_px + 18.0)))
        vis_y1 = H - pad - int(rng.uniform(10, 24))
        lw_outer = max(2, int(round(float(rng.uniform(1.6, 2.5)) * ss)))
        lw_inner = max(1, int(round(float(rng.uniform(0.9, 1.6)) * ss)))
        header_h = float(rng.uniform(20, 34))

        txt_img = Image.new("L", (W * ss, H * ss), 0)
        txt_draw = ImageDraw.Draw(txt_img)

        # Outer frame + header row separator (media grid lines ONLY)
        draw.rectangle((vis_x0 * ss, vis_y0 * ss, vis_x1 * ss, vis_y1 * ss), outline=255, width=lw_outer)
        hy = vis_y0 + header_h
        draw.line(((vis_x0 * ss, hy * ss), (vis_x1 * ss, hy * ss)), fill=255, width=lw_outer)
        # Horizontal cell rules aligned with writing lines (supports micro dense ledgers like wild_23!)
        row_step = max(12.0, line_spacing * float(rng.uniform(0.75, 1.05)))
        ry = hy + row_step
        while ry < vis_y1 - 4:
            draw.line(((vis_x0 * ss, ry * ss), (vis_x1 * ss, ry * ss)), fill=235, width=lw_inner)
            ry += row_step
        # Vertical column dividers
        n_cols = int(rng.integers(3, 6))
        col_xs = np.linspace(vis_x0, vis_x1, n_cols + 1)
        for ci in range(1, n_cols):
            cx = float(col_xs[ci])
            draw.line(((cx * ss, vis_y0 * ss), (cx * ss, vis_y1 * ss)), fill=245, width=lw_inner)

        # Printed table title & column headings -> textual signal (skipped on pure_negative)
        if include_printed_text:
            f_title = _load_printed_font(rng, int(round(title_px * ss)), lang="hebrew" if rng.random() < 0.78 else "latin")
            if f_title is not None:
                title_txt = _hebrew_visual_text(PRINTED_HEBREW_HEADERS[int(rng.integers(0, len(PRINTED_HEBREW_HEADERS)))]) if rng.random() < 0.80 else PRINTED_LATIN_HEADERS[int(rng.integers(0, len(PRINTED_LATIN_HEADERS)))]
                tx = vis_x0 + (vis_x1 - vis_x0) * float(rng.uniform(0.14, 0.34))
                ty = max(4.0, vis_y0 - title_px - 4.0)
                txt_draw.text((tx * ss, ty * ss), title_txt, font=f_title, fill=255, stroke_width=int(rng.choice([0, 1, 1])))
            f_col = _load_printed_font(rng, int(round(float(rng.uniform(11, 18)) * ss)), lang="hebrew" if rng.random() < 0.78 else "latin")
            if f_col is not None:
                col_words = ["תאריך", "הערות", "פירוט", "מס׳", "חתימה", "הענף", "שם"]
                for ci in range(n_cols):
                    lbl = _hebrew_visual_text(col_words[int(rng.integers(0, len(col_words)))])
                    txt_draw.text(((float(col_xs[ci]) + 6) * ss, (vis_y0 + 5) * ss), lbl, font=f_col, fill=245)

        grid_a = np.asarray(img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        strength = float(np.exp(rng.uniform(np.log(0.95), np.log(4.80))))  # crisp gray-to-black table print
        k_tbl = np.array([1.0, 1.0, 1.0], dtype=np.float32) * strength
        absorb += grid_a[:, :, None] * k_tbl[None, None, :]
        dist_mask = np.maximum(dist_mask, (grid_a > 0.12).astype(np.float32))
        if include_printed_text:
            tbl_txt_a = np.asarray(txt_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            tbl_txt_absorb = tbl_txt_a[:, :, None] * k_tbl[None, None, :]
            return absorb, dist_mask, tbl_txt_a, tbl_txt_absorb
        return absorb, dist_mask, None, None

    if ruling in ("ruled", "ruled_hard", "ruled_hanging"):
        lw = int(round(float(rng.uniform(1.0, 1.9 if ruling != "ruled_hard" else 2.4)) * ss))
        for y in line_ys:
            draw.line(((0, y * ss), (W * ss, y * ss)), fill=255, width=max(1, lw))
        # Optional vertical margin or center column divider (wild_09, wild_18, wild_21)
        if rng.random() < 0.42:
            mx = float(rng.choice([rng.uniform(W * 0.10, W * 0.22), rng.uniform(W * 0.46, W * 0.54), rng.uniform(W * 0.78, W * 0.90)]))
            draw.line(((mx * ss, 0), (mx * ss, H * ss)), fill=225, width=max(1, lw))
    elif ruling == "grid":
        lw = max(1, int(round(float(rng.uniform(0.9, 1.7)) * ss)))
        step = max(18.0, line_spacing * float(rng.uniform(0.6, 0.95)))
        y = float(rng.uniform(0, step))
        while y < H:
            draw.line(((0, y * ss), (W * ss, y * ss)), fill=235, width=lw)
            y += step
        x = float(rng.uniform(0, step))
        while x < W:
            draw.line(((x * ss, 0), (x * ss, H * ss)), fill=235, width=lw)
            x += step
    elif ruling == "dots":
        step = max(18.0, line_spacing * float(rng.uniform(0.65, 1.0)))
        r = float(rng.uniform(1.1, 2.0)) * ss
        y = float(rng.uniform(4, step))
        while y < H:
            x = float(rng.uniform(4, step))
            while x < W:
                draw.ellipse((x * ss - r, y * ss - r, x * ss + r, y * ss + r), fill=240)
                x += step
            y += step

    alpha_rule = np.asarray(img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    alpha_rule *= np.clip(0.92 + 0.12 * _smooth_noise(rng, H, W, scale=80.0), 0.72, 1.08)

    if ruling == "ruled_hard":
        if rng.random() < 0.52:
            # Pitch-black solid ruled lines matching black pen darkness (wild_09, wild_30!)
            strength = float(rng.uniform(1.25, 2.50))
            k_rule = np.array([1.0, 1.0, 1.0], dtype=np.float32) * strength
        else:
            strength = float(rng.uniform(0.38, 0.85))
            k_rule = (ink_k / max(float(ink_k.max()), 1e-4)) * strength
    elif ruling == "ruled_hanging" and rng.random() < 0.5:
        strength = float(rng.uniform(0.32, 0.68))
        k_rule = (ink_k / max(float(ink_k.max()), 1e-4)) * strength
    else:
        palette = [
            np.array([0.28, 0.27, 0.25], dtype=np.float32),  # neutral gray (0_p1.jpg)
            np.array([0.34, 0.24, 0.14], dtype=np.float32),  # pale blue-cyan notebook rule
            np.array([0.22, 0.26, 0.22], dtype=np.float32),  # muted green graph rule
            np.array([0.16, 0.30, 0.28], dtype=np.float32),  # faint pink-red rule
        ]
        k_rule = palette[int(rng.integers(0, len(palette)))] * float(rng.uniform(0.65, 1.40))

    alpha_rule = np.clip(alpha_rule, 0.0, 1.0)
    absorb = alpha_rule[:, :, None] * k_rule[None, None, :]
    return absorb, (alpha_rule > 0.12).astype(np.float32), None, None


def _render_paper_base(
    rng: np.random.Generator,
    H: int,
    W: int,
    paper_hint: str = "auto",
) -> np.ndarray:
    """Linear-space paper reflectance covering bright scans, yellow pads, aged tan parchment, dim gray & digital white."""
    if paper_hint == "digital":
        col = np.array([0.985, 0.985, 0.988], dtype=np.float32)
        return np.broadcast_to(np.power(col, 2.2)[None, None, :], (H, W, 3)).copy()

    palettes = {
        "warm": np.array([0.84, 0.81, 0.76], dtype=np.float32),        # warm notebook paper (0_p1.jpg)
        "white": np.array([0.92, 0.91, 0.90], dtype=np.float32),       # bright white copy paper
        "high_key": np.array([0.97, 0.97, 0.96], dtype=np.float32),    # bright overexposed white scan (wild_07, wild_21, wild_24)
        "cream": np.array([0.87, 0.82, 0.71], dtype=np.float32),       # cream / Moleskine
        "yellow_pad": np.array([0.88, 0.84, 0.56], dtype=np.float32),  # yellow legal/graph pad (wild_05, wild_19)
        "aged_tan": np.array([0.74, 0.65, 0.49], dtype=np.float32),    # aged warm tan/sepia parchment (wild_02, wild_13, wild_20)
        "cool_gray": np.array([0.78, 0.78, 0.79], dtype=np.float32),   # cool gray recycled (wild_22)
        "dim_gray": np.array([0.58, 0.59, 0.58], dtype=np.float32),    # underexposed dim binder page (wild_29)
    }
    if paper_hint in palettes:
        base = palettes[paper_hint].copy()
    else:
        keys = ["warm", "white", "high_key", "cream", "yellow_pad", "aged_tan", "cool_gray", "dim_gray"]
        probs = [0.22, 0.18, 0.14, 0.12, 0.10, 0.10, 0.08, 0.06]
        base = palettes[str(rng.choice(keys, p=probs))].copy()

    base = base + rng.uniform(-0.035, 0.035, size=3).astype(np.float32)
    low = _smooth_noise(rng, H, W, scale=64.0) * 0.014
    mid = _smooth_noise(rng, H, W, scale=14.0) * 0.007
    tooth = _smooth_noise(rng, H, W, scale=2.5) * 0.008
    paper_srgb = np.clip(base[None, None, :] + (low + mid + tooth)[:, :, None], 0.38, 0.995)
    return np.power(paper_srgb, 2.2).astype(np.float32)


def _texture_paths(split: str) -> list[Path]:
    """Resolve only manifest-listed files in the requested source-image split."""
    manifest = TEXTURE_DIR / "manifest.json"
    if split == "off" or not manifest.is_file():
        return []
    records = json.loads(manifest.read_text(encoding="utf-8"))
    paths = []
    for record in records:
        path = (TEXTURE_DIR / record["file"]).resolve()
        if record.get("split") == split and path.is_relative_to(TEXTURE_DIR.resolve()) and path.is_file():
            paths.append(path)
    return paths


@lru_cache(maxsize=24)
def _load_texture(path: str) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        return image


def _photo_surround(rng: np.random.Generator, H: int, W: int, split: str) -> np.ndarray | None:
    paths = _texture_paths(split)
    if not paths:
        return None
    image = _load_texture(str(paths[int(rng.integers(len(paths)))]))
    image = image.rotate(90 * int(rng.integers(4)), expand=True)
    # Crop rather than repeat: avoid seams and vary the apparent surface scale.
    fraction = float(rng.uniform(0.35, 1.0))
    scale = min(image.width / W, image.height / H) * fraction
    crop_w = max(1, min(image.width, int(W * scale)))
    crop_h = max(1, min(image.height, int(H * scale)))
    x = int(rng.integers(0, image.width - crop_w + 1))
    y = int(rng.integers(0, image.height - crop_h + 1))
    crop = image.crop((x, y, x + crop_w, y + crop_h))
    if rng.random() < 0.5:
        crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    crop = crop.resize((W, H), Image.Resampling.LANCZOS)
    srgb = np.asarray(crop, dtype=np.float32) / 255.0
    # Vary brightness, contrast, and occasional monochrome tone so high-contrast stripes/weaves generalize
    gain = float(rng.uniform(0.80, 1.15))
    contrast = float(rng.uniform(0.85, 1.25))
    mean_v = float(srgb.mean())
    srgb = np.clip((srgb - mean_v) * contrast + mean_v * gain, 0.0, 1.0)
    if rng.random() < 0.15:
        lum = (0.299 * srgb[:, :, 0] + 0.587 * srgb[:, :, 1] + 0.114 * srgb[:, :, 2])[:, :, None]
        srgb = np.repeat(lum, 3, axis=2)
    return np.power(srgb, 2.2).astype(np.float32)


def _render_stationery_cover(rng: np.random.Generator, H: int, W: int) -> np.ndarray:
    """Render a crisp, high-frequency printed stationery notebook cover in linear RGB [0, 1].

    Targets the physical failure mode where fine 1–2 px dark printed motifs (striped petals,
    botanical line-art, scallops, filigree, hearts/stars, composition marble) sit on a colorful
    decorative cover peeking out beside the white paper edge drop shadow.
    """
    bg_pal = [
        (236, 198, 214),  # dusty rose pink
        (238, 226, 232),  # soft blush cream
        (206, 228, 224),  # pastel mint/seafoam
        (220, 212, 236),  # pale lavender
        (242, 232, 210),  # warm cream stationery
        (208, 224, 240),  # pale sky blue
        (242, 214, 198),  # soft peach
        (52, 42, 68),     # deep plum cover
    ]
    dark_line_pal = [
        (24, 78, 86),     # dark teal (classic stationery print accent)
        (28, 44, 82),     # deep navy
        (82, 28, 56),     # burgundy / plum
        (30, 68, 48),     # forest emerald
        (42, 38, 46),     # charcoal graphic ink
        (68, 42, 92),     # dark violet
    ]
    pastel_accent_pal = [
        (224, 126, 166),
        (178, 128, 196),
        (114, 182, 178),
        (234, 176, 126),
        (134, 174, 216),
        (216, 146, 168),
        (154, 196, 152),
    ]

    bg_col = bg_pal[int(rng.integers(0, len(bg_pal)))]
    is_dark_bg = (bg_col[0] + bg_col[1] + bg_col[2]) < 240
    img = Image.new("RGB", (W, H), bg_col)
    draw = ImageDraw.Draw(img, "RGBA")
    area_scale = max(0.8, (W * H) / (384.0 * 384.0))

    cover_kind = str(
        rng.choice(
            ["striped_botanical", "filigree_scallop", "motif_doodle", "composition_marble"],
            p=[0.42, 0.26, 0.20, 0.12],
        )
    )

    if cover_kind == "striped_botanical":
        # Soft pastel blossoms / watercolor shapes underneath
        n_blobs = int(round(float(rng.integers(24, 52)) * min(3.5, area_scale)))
        for _ in range(n_blobs):
            cx, cy = float(rng.uniform(-10, W + 10)), float(rng.uniform(-10, H + 10))
            rad = float(rng.uniform(9, 26))
            col = pastel_accent_pal[int(rng.integers(0, len(pastel_accent_pal)))]
            alpha = int(rng.integers(110, 210))
            n_pet = int(rng.integers(4, 7))
            rot0 = float(rng.uniform(0, math.pi))
            for p in range(n_pet):
                a = rot0 + (2.0 * math.pi * p) / n_pet
                px = cx + math.cos(a) * rad * 0.48
                py = cy + math.sin(a) * rad * 0.48
                pr = rad * 0.46
                draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(*col, alpha))

        # Crisp 1–2 px high-contrast curved parallel stripe clusters, hatched petals & shells
        n_motifs = int(round(float(rng.integers(32, 72)) * min(3.5, area_scale)))
        for _ in range(n_motifs):
            cx, cy = float(rng.uniform(-6, W + 6)), float(rng.uniform(-6, H + 6))
            lcol = (232, 224, 236) if is_dark_bg else dark_line_pal[int(rng.integers(0, len(dark_line_pal)))]
            stroke_w = int(rng.choice([1, 1, 2]))
            mtype = int(rng.integers(0, 3))
            ang0 = float(rng.uniform(0, 2.0 * math.pi))
            if mtype == 0:
                # Curved parallel hatching stripes inside a fan/petal (exact geometric family of 0_p1 cover FP)
                n_ribs = int(rng.integers(4, 9))
                span = float(rng.uniform(10.0, 24.0))
                spacing = float(rng.uniform(2.6, 4.4))
                curv = float(rng.uniform(-0.35, 0.35))
                ca, sa = math.cos(ang0), math.sin(ang0)
                for k in range(n_ribs):
                    off = (k - (n_ribs - 1) * 0.5) * spacing
                    # Taper outer ribs so the cluster forms a leaf/petal silhouette
                    frac = 1.0 - 0.55 * (abs(k - (n_ribs - 1) * 0.5) / max(1.0, n_ribs * 0.5)) ** 2
                    half_len = span * 0.5 * frac
                    pts = []
                    for t in (-1.0, -0.5, 0.0, 0.5, 1.0):
                        u = t * half_len
                        v = off + curv * (u * u) / max(6.0, half_len)
                        pts.append((cx + u * ca - v * sa, cy + u * sa + v * ca))
                    draw.line(pts, fill=(*lcol, 235), width=stroke_w)
            elif mtype == 1:
                # Outlined botanical leaf with central vein + slanted side ribs
                length = float(rng.uniform(12.0, 26.0))
                width_l = length * float(rng.uniform(0.32, 0.52))
                ca, sa = math.cos(ang0), math.sin(ang0)
                top_pts, bot_pts = [], []
                for t in np.linspace(-1.0, 1.0, 7):
                    u = float(t) * length * 0.5
                    bulge = width_l * math.sqrt(max(0.0, 1.0 - float(t) * float(t)))
                    top_pts.append((cx + u * ca - bulge * sa, cy + u * sa + bulge * ca))
                    bot_pts.append((cx + u * ca + bulge * sa, cy + u * sa - bulge * ca))
                draw.line(top_pts, fill=(*lcol, 235), width=stroke_w)
                draw.line(bot_pts, fill=(*lcol, 235), width=stroke_w)
                draw.line(
                    [(cx - length * 0.5 * ca, cy - length * 0.5 * sa), (cx + length * 0.5 * ca, cy + length * 0.5 * sa)],
                    fill=(*lcol, 225),
                    width=1,
                )
            else:
                # Concentric scalloped shell / rosette arcs
                r_max = float(rng.uniform(7.0, 16.0))
                n_rings = int(rng.integers(2, 5))
                a_deg = float(rng.uniform(0, 360))
                sweep = float(rng.uniform(120, 250))
                for k in range(n_rings):
                    rk = r_max * (k + 1) / n_rings
                    draw.arc((cx - rk, cy - rk, cx + rk, cy + rk), start=a_deg, end=a_deg + sweep, fill=(*lcol, 235), width=stroke_w)

    elif cover_kind == "filigree_scallop":
        # Crisp repeating geometric / ornate stationery tile print (scallops, chevron, diamond lattice)
        lcol = (232, 226, 238) if is_dark_bg else dark_line_pal[int(rng.integers(0, len(dark_line_pal)))]
        acol = pastel_accent_pal[int(rng.integers(0, len(pastel_accent_pal)))]
        period = float(rng.uniform(14.0, 28.0))
        sub = int(rng.integers(0, 3))
        sw = int(rng.choice([1, 1, 2]))
        if sub == 0:  # Fish-scale concentric scallop arcs
            row_h = period * 0.55
            for r_idx, y0 in enumerate(np.arange(-period, H + period, row_h)):
                x_shift = (period * 0.5) if (r_idx % 2 == 1) else 0.0
                for x0 in np.arange(-period, W + period, period):
                    cx, cy = float(x0 + x_shift), float(y0)
                    rad = period * 0.52
                    draw.pieslice((cx - rad, cy - rad, cx + rad, cy + rad), 180, 360, fill=(*acol, 95))
                    for f in (1.0, 0.72, 0.44):
                        rk = rad * f
                        draw.arc((cx - rk, cy - rk, cx + rk, cy + rk), 180, 360, fill=(*lcol, 235), width=sw)
        elif sub == 1:  # Zig-zag / herringbone stripes
            amp = period * float(rng.uniform(0.28, 0.48))
            step_x = period * 0.55
            for y0 in np.arange(-period, H + period, period * 0.65):
                pts = []
                for k, x0 in enumerate(np.arange(-step_x, W + step_x * 2, step_x)):
                    pts.append((float(x0), float(y0 + (amp if k % 2 == 0 else -amp))))
                draw.line(pts, fill=(*lcol, 230), width=sw)
                pts2 = [(px, py + 3.0) for px, py in pts]
                draw.line(pts2, fill=(*acol, 185), width=1)
        else:  # Diamond lattice with tiny center rosettes/dots
            for y0 in np.arange(-period, H + period, period):
                for x0 in np.arange(-period, W + period, period):
                    cx, cy = float(x0), float(y0)
                    hw, hh = period * 0.5, period * 0.5
                    poly = [(cx, cy - hh), (cx + hw, cy), (cx, cy + hh), (cx - hw, cy), (cx, cy - hh)]
                    draw.line(poly, fill=(*lcol, 220), width=sw)
                    r0 = period * 0.14
                    draw.ellipse((cx - r0, cy - r0, cx + r0, cy + r0), fill=(*acol, 160), outline=(*lcol, 230), width=1)

    elif cover_kind == "motif_doodle":
        # Dense repeating tiny outlined stationery icons (hearts, stars, spirals, dots, small blossoms)
        lcol = (232, 224, 236) if is_dark_bg else dark_line_pal[int(rng.integers(0, len(dark_line_pal)))]
        acol = pastel_accent_pal[int(rng.integers(0, len(pastel_accent_pal)))]
        acol2 = pastel_accent_pal[int(rng.integers(0, len(pastel_accent_pal)))]
        pitch = float(rng.uniform(18.0, 32.0))
        sw = int(rng.choice([1, 1, 2]))
        for r_idx, y0 in enumerate(np.arange(0, H + pitch, pitch)):
            x_off = (pitch * 0.5) if (r_idx % 2 == 1) else 0.0
            for x0 in np.arange(0, W + pitch, pitch):
                cx = float(x0 + x_off + rng.uniform(-3.0, 3.0))
                cy = float(y0 + rng.uniform(-3.0, 3.0))
                sz = pitch * float(rng.uniform(0.22, 0.34))
                kind = int(rng.integers(0, 4))
                fill_c = acol if (rng.random() < 0.5) else acol2
                if kind == 0:  # Outlined heart
                    pts = []
                    for t in np.linspace(0, 2 * math.pi, 17):
                        hx = 16.0 * (math.sin(t) ** 3)
                        hy = -(13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t))
                        pts.append((cx + hx * sz / 16.0, cy + hy * sz / 16.0))
                    draw.polygon(pts, fill=(*fill_c, 165), outline=(*lcol, 235))
                elif kind == 1:  # 5-point outlined star
                    pts = []
                    rot = float(rng.uniform(0, math.pi))
                    for k in range(10):
                        r = sz if k % 2 == 0 else sz * 0.44
                        a = rot + k * math.pi / 5.0
                        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
                    draw.polygon(pts, fill=(*fill_c, 155), outline=(*lcol, 235))
                elif kind == 2:  # Small spiral / swirl
                    pts = []
                    rot = float(rng.uniform(0, 2 * math.pi))
                    for k in range(14):
                        frac = k / 13.0
                        r = sz * frac
                        a = rot + frac * 3.8 * math.pi
                        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
                    draw.line(pts, fill=(*lcol, 235), width=sw)
                else:  # Stippled dotted ring + center dot
                    draw.ellipse((cx - sz, cy - sz, cx + sz, cy + sz), fill=(*fill_c, 120), outline=(*lcol, 230), width=sw)
                    draw.ellipse((cx - 1.5, cy - 1.5, cx + 1.5, cy + 1.5), fill=(*lcol, 240))

    else:
        # Classic speckled marble composition-book cover (crisp high-contrast black/white/colored speckles)
        n1 = _smooth_noise(rng, H, W, scale=5.5)
        n2 = _smooth_noise(rng, H, W, scale=14.0)
        n3 = _smooth_noise(rng, H, W, scale=2.2)
        marble = 0.55 * n1 + 0.30 * n2 + 0.15 * n3
        thresh = float(rng.uniform(0.05, 0.30))
        speck = (marble > thresh).astype(np.float32)
        speck = np.clip(gaussian_filter(speck, sigma=0.45), 0.0, 1.0)
        base_c = np.array([0.09, 0.09, 0.10], dtype=np.float32) if rng.random() < 0.65 else np.array(dark_line_pal[int(rng.integers(0, len(dark_line_pal)))], dtype=np.float32) / 255.0
        light_c = np.array([0.92, 0.91, 0.89], dtype=np.float32)
        srgb_m = np.clip(base_c[None, None, :] * (1.0 - speck[:, :, None]) + light_c[None, None, :] * speck[:, :, None], 0.04, 0.96)
        return np.power(srgb_m, 2.2).astype(np.float32)

    # Subtle printed cardstock micro-grain & lamination sheen
    srgb = np.asarray(img, dtype=np.float32) / 255.0
    grain = _smooth_noise(rng, H, W, scale=2.8) * float(rng.uniform(0.012, 0.028))
    srgb = np.clip(srgb + grain[:, :, None], 0.03, 0.97)
    return np.power(srgb, 2.2).astype(np.float32)


def _sample_bg_plane_texture(
    rng: np.random.Generator,
    H: int,
    W: int,
    style: str = "photo",
    texture_split: str = "train",
) -> np.ndarray:
    """Sample a flat linear-RGB surface texture (real photo, stationery cover, or procedural wood/fabric)
    for 3D table and far-floor planes."""
    if style == "stationery_cover":
        return _render_stationery_cover(rng, H, W)
    if texture_split != "off" and rng.random() < 0.84:
        photo = _photo_surround(rng, H, W, texture_split)
        if photo is not None:
            return photo
    # Procedural fallback: warm wood desk / neutral fabric / dark slate floor
    kind = str(rng.choice(["wood", "fabric", "slate"], p=[0.45, 0.35, 0.20]))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "wood":
        base = np.array(
            [rng.uniform(0.42, 0.66), rng.uniform(0.28, 0.48), rng.uniform(0.16, 0.30)],
            dtype=np.float32,
        )
        grain = np.sin(yy * float(rng.uniform(0.06, 0.14)) + _smooth_noise(rng, H, W, scale=28.0) * 5.0) * 0.05
        fine = _smooth_noise(rng, H, W, scale=4.0) * 0.025
        srgb = np.clip(base[None, None, :] + (grain + fine)[:, :, None], 0.06, 0.92)
    elif kind == "fabric":
        base = np.array(
            [rng.uniform(0.24, 0.58), rng.uniform(0.24, 0.56), rng.uniform(0.26, 0.58)],
            dtype=np.float32,
        )
        weave = (np.sin(xx * 0.9) * 0.5 + np.sin(yy * 0.9) * 0.5) * 0.035 + _smooth_noise(rng, H, W, scale=3.5) * 0.03
        srgb = np.clip(base[None, None, :] + weave[:, :, None], 0.06, 0.92)
    else:
        v = float(rng.uniform(0.14, 0.36))
        base = np.array([v, v * rng.uniform(0.96, 1.03), v * rng.uniform(0.95, 1.05)], dtype=np.float32)
        srgb = np.clip(base[None, None, :] + _smooth_noise(rng, H, W, scale=14.0)[:, :, None] * 0.05, 0.04, 0.85)
    return np.power(srgb, 2.2).astype(np.float32)


def _render_surround_overlay(
    rng: np.random.Generator,
    H: int,
    W: int,
    pad: int = 0,
    style: str = "floral_desk",
    page_box: tuple[float, float, float, float] | None = None,
    texture_split: str = "off",
    allow_narrow_edge: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build non-page surround clutter: tufted carpet/upholstery, coarse woven fabric/denim (wild_19, wild_05),
    patterned tablecloth (wild_12), floral cover (0_p1), or dark scanner border (wild_04, wild_06).

    If ``page_box=(top_m, bottom_m, left_m, right_m)`` is provided (fractions of visible H/W), the paper sits
    inside that inset box with surround covering all non-zero borders — enabling large 25-40% carpet/desk
    surrounds on full-page scenes.
    """
    vis_w = max(64, W - 2 * pad)
    vis_h = max(64, H - 2 * pad)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    tilt = float(rng.uniform(-0.04, 0.04)) if page_box is not None else float(rng.uniform(-0.08, 0.08))
    if page_box is not None:
        top_m, bot_m, left_m, right_m = page_box
        dists = []
        if top_m > 1e-4:
            dists.append(((pad + vis_h * top_m) + tilt * (xx - W * 0.5)) - yy)
        if bot_m > 1e-4:
            dists.append(yy - ((pad + vis_h * (1.0 - bot_m)) + tilt * (xx - W * 0.5)))
        if left_m > 1e-4:
            dists.append(((pad + vis_w * left_m) - tilt * (yy - H * 0.5)) - xx)
        if right_m > 1e-4:
            dists.append(xx - ((pad + vis_w * (1.0 - right_m)) - tilt * (yy - H * 0.5)))
        if dists:
            dist_outside = dists[0]
            for d_extra in dists[1:]:
                dist_outside = np.maximum(dist_outside, d_extra)
        else:
            dist_outside = np.full((H, W), -100.0, dtype=np.float32)
    else:
        if style == "woven_fabric":
            side_mode = str(rng.choice(["top", "bottom", "left", "right", "top_bottom"], p=[0.28, 0.22, 0.18, 0.16, 0.16]))
        else:
            side_mode = str(rng.choice(["right", "left", "bottom", "top", "left_right"], p=[0.36, 0.22, 0.18, 0.12, 0.12]))

        margin = float(rng.uniform(0.06, 0.14)) if (allow_narrow_edge and rng.random() < 0.32) else float(rng.uniform(0.14, 0.34))
        if side_mode == "right":
            dist_outside = xx - ((pad + vis_w * (1.0 - margin)) + tilt * (yy - H * 0.5))
        elif side_mode == "left":
            dist_outside = ((pad + vis_w * margin) + tilt * (yy - H * 0.5)) - xx
        elif side_mode == "bottom":
            dist_outside = yy - ((pad + vis_h * (1.0 - margin)) + tilt * (xx - W * 0.5))
        elif side_mode == "top":
            dist_outside = ((pad + vis_h * margin) + tilt * (xx - W * 0.5)) - yy
        elif side_mode == "top_bottom":
            m2 = float(rng.uniform(0.11, 0.22))
            d_top = ((pad + vis_h * m2) + tilt * (xx - W * 0.5)) - yy
            d_bot = yy - ((pad + vis_h * (1.0 - m2)) + tilt * (xx - W * 0.5))
            dist_outside = np.maximum(d_top, d_bot)
        else:  # left_right
            m2 = float(rng.uniform(0.10, 0.20))
            d_l = ((pad + vis_w * m2) + tilt * (yy - H * 0.5)) - xx
            d_r = xx - ((pad + vis_w * (1.0 - m2)) + tilt * (yy - H * 0.5))
            dist_outside = np.maximum(d_l, d_r)

    # Save straight outer distance before applying gentle paper tear (so plastic folders underneath stay straight!)
    dist_straight = dist_outside.copy()
    if style == "woven_fabric" and rng.random() < 0.45:
        tear = _smooth_noise(rng, H, W, scale=18.0) * float(rng.uniform(1.6, 4.2)) + _smooth_noise(rng, H, W, scale=5.5) * 0.85
        dist_outside = dist_outside + tear

    page_mask = (dist_outside < 0.0).astype(np.float32)
    cover_strip_keep: np.ndarray | None = None

    if style == "woven_fabric":
        fab_kind = str(rng.choice(["tufted_carpet", "basket_weave", "patterned_cloth"], p=[0.48, 0.34, 0.18]))
        if fab_kind == "tufted_carpet":
            # Irregular high-frequency tufted carpet / coarse upholstery with dark 1-3px fiber crevices (wild_19!)
            carpet_pal = [
                np.array([0.58, 0.51, 0.43], dtype=np.float32),  # warm taupe/beige carpet (exact wild_19 tone)
                np.array([0.66, 0.60, 0.52], dtype=np.float32),  # oatmeal woven upholstery
                np.array([0.62, 0.55, 0.46], dtype=np.float32),  # sandy beige tufted rug
                np.array([0.48, 0.44, 0.39], dtype=np.float32),  # brownish-grey coarse fabric
                np.array([0.52, 0.43, 0.34], dtype=np.float32),  # tan sisal / rough linen
                np.array([0.36, 0.38, 0.41], dtype=np.float32),  # dark slate textured couch/jeans
            ]
            fcol = carpet_pal[int(rng.integers(0, len(carpet_pal)))]
            # Anisotropic stretched fiber strands (random orientation)
            raw_hi = rng.standard_normal((H, W)).astype(np.float32)
            raw_mid = rng.standard_normal((H, W)).astype(np.float32)
            if rng.random() < 0.5:
                s_y, s_x = float(rng.uniform(0.55, 1.0)), float(rng.uniform(2.4, 5.5))
            else:
                s_y, s_x = float(rng.uniform(2.4, 5.5)), float(rng.uniform(0.55, 1.0))
            fibers = gaussian_filter(raw_hi, sigma=(s_y, s_x))
            fibers = fibers / (float(np.std(fibers)) + 1e-6)
            # Short sharp dark tuft crevices (mimics the 1-2px shadow cracks between woven yarns that fooled v3!)
            crev_base = gaussian_filter(raw_mid, sigma=(float(rng.uniform(0.7, 1.3)), float(rng.uniform(1.2, 2.6))))
            crev_base = crev_base / (float(np.std(crev_base)) + 1e-6)
            thresh = float(rng.uniform(0.55, 1.05))
            crevices = np.power(np.maximum(0.0, crev_base - thresh), 1.45)
            # Subtle woven rib modulation + coarse lighting mottle
            rib_ang = float(rng.uniform(-0.45, 0.45))
            xr = xx * math.cos(rib_ang) + yy * math.sin(rib_ang)
            yr = -xx * math.sin(rib_ang) + yy * math.cos(rib_ang)
            rib = 0.025 * np.sin(yr * float(rng.uniform(0.35, 0.85)) + 0.8 * _smooth_noise(rng, H, W, scale=22.0))
            rib += 0.018 * np.sin(xr * float(rng.uniform(0.45, 1.10)))
            mottle = _smooth_noise(rng, H, W, scale=28.0) * float(rng.uniform(0.03, 0.065))
            tex = (
                fibers * float(rng.uniform(0.030, 0.055))
                - crevices * float(rng.uniform(0.055, 0.115))
                + rib
                + mottle
            )
            ch_tint = rng.uniform(-0.012, 0.012, size=3).astype(np.float32)
            outside_srgb = np.clip(fcol[None, None, :] + tex[:, :, None] + ch_tint[None, None, :] * fibers[:, :, None], 0.04, 0.94)
        elif fab_kind == "patterned_cloth":
            # Patterned tablecloth / striped/dotted surface peeking behind pages (wild_12 top-left!)
            base_cols = [
                np.array([0.82, 0.78, 0.72], dtype=np.float32),
                np.array([0.74, 0.72, 0.68], dtype=np.float32),
                np.array([0.66, 0.62, 0.56], dtype=np.float32),
            ]
            ink_cols = [
                np.array([0.22, 0.25, 0.34], dtype=np.float32),
                np.array([0.36, 0.20, 0.22], dtype=np.float32),
                np.array([0.24, 0.24, 0.24], dtype=np.float32),
            ]
            bcol = base_cols[int(rng.integers(0, len(base_cols)))]
            pcol = ink_cols[int(rng.integers(0, len(ink_cols)))]
            ang = float(rng.uniform(-0.85, 0.85))
            xr = xx * math.cos(ang) + yy * math.sin(ang)
            yr = -xx * math.sin(ang) + yy * math.cos(ang)
            period = float(rng.uniform(10.0, 24.0))
            pat_type = int(rng.integers(0, 3))
            if pat_type == 0:  # crisp stripes
                mask_p = (np.sin(xr * (2.0 * math.pi / period)) > float(rng.uniform(0.35, 0.72))).astype(np.float32)
            elif pat_type == 1:  # gingham / plaid cross-stripes
                m1 = (np.sin(xr * (2.0 * math.pi / period)) > 0.55).astype(np.float32)
                m2 = (np.sin(yr * (2.0 * math.pi / period)) > 0.55).astype(np.float32)
                mask_p = np.clip(0.55 * m1 + 0.55 * m2, 0.0, 1.0)
            else:  # micro-polka / woven speckles
                d1 = np.abs(((xr % period) - period * 0.5))
                d2 = np.abs(((yr % period) - period * 0.5))
                mask_p = ((d1 * d1 + d2 * d2) < (period * float(rng.uniform(0.14, 0.24))) ** 2).astype(np.float32)
            mask_p = gaussian_filter(mask_p, sigma=0.7) * float(rng.uniform(0.45, 0.85))
            slub = _smooth_noise(rng, H, W, scale=4.0) * 0.035
            outside_srgb = np.clip(
                bcol[None, None, :] * (1.0 - mask_p[:, :, None]) + pcol[None, None, :] * mask_p[:, :, None] + slub[:, :, None],
                0.05,
                0.95,
            )
        else:
            # High-frequency isotropic & orthogonal coarse textile/tablecloth/denim/burlap (wild_05!)
            fabric_pal = [
                np.array([0.74, 0.70, 0.64], dtype=np.float32),  # coarse beige woven tablecloth
                np.array([0.33, 0.36, 0.40], dtype=np.float32),  # dark denim / jeans lap (wild_05!)
                np.array([0.56, 0.52, 0.46], dtype=np.float32),  # linen / burlap weave
                np.array([0.24, 0.23, 0.22], dtype=np.float32),  # charcoal cloth desk mat
                np.array([0.52, 0.41, 0.31], dtype=np.float32),  # coarse wood grain desk
            ]
            fcol = fabric_pal[int(rng.integers(0, len(fabric_pal)))]
            ang = float(rng.uniform(-0.35, 0.35))
            xr = xx * math.cos(ang) + yy * math.sin(ang)
            yr = -xx * math.sin(ang) + yy * math.cos(ang)
            f1 = float(rng.uniform(0.65, 1.55))
            f2 = float(rng.uniform(0.65, 1.55))
            warp = np.sin(xr * f1 + 0.6 * _smooth_noise(rng, H, W, scale=18.0))
            weft = np.sin(yr * f2 + 0.6 * _smooth_noise(rng, H, W, scale=18.0))
            slub = _smooth_noise(rng, H, W, scale=2.2) * float(rng.uniform(0.06, 0.13))
            coarse = _smooth_noise(rng, H, W, scale=7.5) * float(rng.uniform(0.04, 0.09))
            amp = float(rng.uniform(0.07, 0.15))
            tex = amp * (0.55 * warp * weft + 0.25 * warp + 0.25 * weft) + slub + coarse
            outside_srgb = np.clip(fcol[None, None, :] + tex[:, :, None], 0.04, 0.96)
        # Optional colored plastic folder strip tucked between torn paper & carpet/tablecloth (like wild_19!)
        if rng.random() < 0.38:
            folder_w = float(rng.uniform(16, 42))
            in_folder = (dist_outside >= 0.0) & (dist_straight < folder_w)
            folder_pal = [
                np.array([0.24, 0.44, 0.68], dtype=np.float32),  # bright blue plastic binder (wild_19!)
                np.array([0.16, 0.30, 0.56], dtype=np.float32),  # navy plastic folder
                np.array([0.58, 0.20, 0.22], dtype=np.float32),  # burgundy folder
                np.array([0.24, 0.42, 0.30], dtype=np.float32),  # green folder
            ]
            folder_col = folder_pal[int(rng.integers(0, len(folder_pal)))]
            ridge = 0.08 * np.exp(-((dist_straight - folder_w * 0.78) ** 2) / 14.0)
            outside_srgb = np.where(
                in_folder[:, :, None],
                np.clip(folder_col[None, None, :] + ridge[:, :, None], 0.05, 0.96),
                outside_srgb,
            )
        outside_lin = np.power(outside_srgb, 2.2)
    elif style == "stationery_cover":
        # 3-layer physical stack: ruled white page -> peeking patterned stationery cover strip -> desk/photo mat
        # (Also allow full-cover surround 25% of the time so tiles without an outer desk edge still reject it.)
        full_cover = bool(rng.random() < 0.25)
        strip_w = float(max(H, W)) if full_cover else float(rng.uniform(18.0, 68.0))
        cover_strip = (dist_outside >= 0.0) & (dist_outside < strip_w)
        cover_lin = _render_stationery_cover(rng, H, W)
        # Subtle pale cardstock bevel at the cover's outer rim
        if not full_cover:
            bevel = np.exp(-((dist_outside - (strip_w - 1.5)) ** 2) / 2.2) * float(rng.uniform(0.04, 0.10))
            cover_lin = np.clip(cover_lin + bevel[:, :, None], 0.01, 0.98)

        # Outer desk surface behind the cover strip (prefer real photo texture when enabled!)
        desk_lin = None
        if texture_split != "off" and rng.random() < 0.72:
            desk_lin = _photo_surround(rng, H, W, texture_split)
        if desk_lin is None:
            desk_pal = [
                np.array([0.52, 0.45, 0.36], dtype=np.float32),
                np.array([0.42, 0.30, 0.21], dtype=np.float32),
                np.array([0.34, 0.36, 0.39], dtype=np.float32),
                np.array([0.58, 0.51, 0.43], dtype=np.float32),
            ]
            dcol = desk_pal[int(rng.integers(0, len(desk_pal)))]
            weave = 0.07 * np.sin(xx * float(rng.uniform(0.75, 1.35))) * np.sin(yy * float(rng.uniform(0.75, 1.35)))
            weave += 0.05 * _smooth_noise(rng, H, W, scale=3.5)
            desk_lin = np.power(np.clip(dcol[None, None, :] + weave[:, :, None], 0.06, 0.92), 2.2)

        # Second physical drop shadow cast by the cardboard cover onto the outer desk/mat
        if not full_cover:
            d_past_cover = np.maximum(dist_outside - strip_w, 0.0)
            cover_edge_shadow = 1.0 - float(rng.uniform(0.28, 0.52)) * np.exp(-d_past_cover / float(rng.uniform(5.0, 11.0))) * (dist_outside >= strip_w)
            desk_lin = desk_lin * cover_edge_shadow[:, :, None]

        outside_lin = np.where(cover_strip[:, :, None], cover_lin, desk_lin)
        cover_strip_keep = cover_strip
    else:
        sub_style = str(rng.choice(["floral_desk", "scanner_black", "desk_keyboard"], p=[0.62, 0.24, 0.14]))
        if sub_style == "scanner_black":
            # Pitch-black / dark speckled flatbed scanner surround (wild_04, wild_06, wild_13, wild_14)
            base_dark = float(rng.uniform(0.04, 0.16))
            speck = np.abs(_smooth_noise(rng, H, W, scale=3.0)) * float(rng.uniform(0.02, 0.06))
            outside_srgb = np.clip(base_dark + speck[:, :, None], 0.01, 0.35) * np.ones((1, 1, 3), dtype=np.float32)
            outside_lin = np.power(outside_srgb, 2.2)
        elif sub_style == "desk_keyboard":
            # Warm desk with a rounded black keyboard/device corner peeking in (wild_01, wild_10)
            desk_srgb = np.clip(
                np.array([0.48, 0.44, 0.36], dtype=np.float32)[None, None, :]
                + 0.03 * _smooth_noise(rng, H, W, scale=9.0)[:, :, None],
                0.08,
                0.90,
            )
            kb_img = Image.fromarray((desk_srgb * 255).astype(np.uint8), mode="RGB")
            kd = ImageDraw.Draw(kb_img)
            kx0, ky0 = int(rng.uniform(0, W * 0.25)), int(rng.uniform(0, H * 0.25))
            kd.rounded_rectangle((kx0 - 40, ky0 - 40, kx0 + 130, ky0 + 85), radius=18, fill=(28, 30, 34), outline=(56, 58, 62), width=3)
            for r in range(3):
                for c in range(4):
                    rx = kx0 + c * 28
                    ry = ky0 + r * 22
                    kd.rounded_rectangle((rx, ry, rx + 22, ry + 16), radius=4, fill=(44, 46, 50), outline=(18, 19, 22), width=2)
            outside_lin = np.power(np.asarray(kb_img, dtype=np.float32) / 255.0, 2.2)
        else:
            strip_w = float(rng.uniform(28, 72))
            cover_strip = (dist_outside >= 0.0) & (dist_outside < strip_w)
            cover_img = Image.new("RGB", (W, H), (225, 218, 222))
            cdraw = ImageDraw.Draw(cover_img)
            bg_cols = [(232, 224, 228), (218, 228, 222), (48, 36, 62), (226, 212, 198), (236, 188, 212)]
            cdraw.rectangle((0, 0, W, H), fill=bg_cols[int(rng.integers(0, len(bg_cols)))])
            floral_pal = [
                (98, 42, 118), (186, 78, 128), (212, 64, 146), (146, 56, 152),
                (64, 118, 92), (146, 56, 86), (216, 152, 178), (52, 68, 112),
            ]
            area_scale = max(1.0, (W * H) / (512.0 * 512.0))
            n_flowers = int(round(float(rng.integers(45, 95)) * min(3.2, area_scale)))
            for _ in range(n_flowers):
                cx, cy = float(rng.uniform(0, W)), float(rng.uniform(0, H))
                rad = float(rng.uniform(7, 22))
                col = floral_pal[int(rng.integers(0, len(floral_pal)))]
                outline_col = floral_pal[int(rng.integers(0, len(floral_pal)))] if rng.random() < 0.45 else None
                n_petals = int(rng.integers(4, 7))
                rot0 = float(rng.uniform(0, math.pi))
                for p in range(n_petals):
                    a = rot0 + (2 * math.pi * p) / n_petals
                    px, py, pr = cx + math.cos(a) * rad * 0.55, cy + math.sin(a) * rad * 0.55, rad * 0.45
                    cdraw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=col, outline=outline_col, width=1)
                cdraw.ellipse((cx - rad * 0.25, cy - rad * 0.25, cx + rad * 0.25, cy + rad * 0.25), fill=(242, 226, 188))
            n_vines = int(round(float(rng.integers(12, 26)) * min(3.0, area_scale)))
            for _ in range(n_vines):
                vx, vy = float(rng.uniform(0, W)), float(rng.uniform(0, H))
                pts = [(vx, vy)]
                ang = float(rng.uniform(0, 2 * math.pi))
                for _ in range(8):
                    ang += float(rng.uniform(-0.6, 0.6))
                    vx += math.cos(ang) * 14.0
                    vy += math.sin(ang) * 14.0
                    pts.append((vx, vy))
                cdraw.line(pts, fill=(45, 58, 48), width=int(rng.integers(1, 3)))
            cover_lin = np.power(np.asarray(cover_img, dtype=np.float32) / 255.0, 2.2)

            desk_pal = [
                np.array([0.52, 0.45, 0.36], dtype=np.float32),
                np.array([0.42, 0.30, 0.21], dtype=np.float32),
                np.array([0.34, 0.36, 0.39], dtype=np.float32),
            ]
            dcol = desk_pal[int(rng.integers(0, len(desk_pal)))]
            weave = 0.06 * np.sin(xx * 0.9) * np.sin(yy * 0.9) + 0.05 * _smooth_noise(rng, H, W, scale=3.5)
            desk_lin = np.power(np.clip(dcol[None, None, :] + weave[:, :, None], 0.08, 0.92), 2.2)
            outside_lin = np.where(cover_strip[:, :, None], cover_lin, desk_lin)

    # Keep procedural surrounds in the mix; photos replace only the non-page surface
    # (never overwrite an explicit stationery_cover strip — its outer desk already samples photos!).
    if texture_split != "off" and cover_strip_keep is None and rng.random() < 0.55:
        photo = _photo_surround(rng, H, W, texture_split)
        if photo is not None:
            outside_lin = photo

    # Dark stacked-page drop shadow near edge
    shadow = 1.0 - 0.55 * np.exp(-np.maximum(dist_outside, 0.0) / 7.0) * (dist_outside >= 0.0)
    outside_lin *= shadow[:, :, None]

    distractor = (dist_outside >= -2.5).astype(np.float32)
    return page_mask, outside_lin.astype(np.float32), distractor


def _apply_binder_and_stacked_edges(
    rng: np.random.Generator,
    R_page: np.ndarray,
    alpha_ink: np.ndarray,
    distractor: np.ndarray,
    pad: int = 0,
    return_mask: bool = False,
) -> tuple:
    """Add punched/torn binder holes (wild_21), stacked ruled sheet edges (wild_03), or spiral coils (wild_24, wild_30, wild_31).

    When ``return_mask=True``, also returns ``edge_exclude_mask`` covering off-page edge spiral wire strips
    (left/right/top), punched binder holes, and stacked under-sheet strips so Stage 1 carves them out of ``page_mask``.
    """
    H, W, _ = R_page.shape
    vis_w = max(64, W - 2 * pad)
    vis_h = max(64, H - 2 * pad)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    edge_exclude = np.zeros((H, W), dtype=np.float32)

    # 1. Punched / torn loose-leaf binder holes along left or right edge (wild_21, wild_02, wild_08)
    if rng.random() < 0.72:
        side_left = bool(rng.random() < 0.5)
        hx = pad + (float(rng.uniform(12, 34)) if side_left else vis_w - float(rng.uniform(12, 34)))
        n_holes = int(rng.integers(2, 5))
        ys = np.linspace(pad + vis_h * 0.14, pad + vis_h * 0.86, n_holes)
        rad = float(rng.uniform(6.5, 11.5))
        hole_bg = np.power(np.array([float(rng.uniform(0.10, 0.32))] * 3, dtype=np.float32), 2.2)
        if rng.random() < 0.35:  # bright white desk behind hole (like wild_02!)
            hole_bg = np.power(np.array([0.92, 0.92, 0.93], dtype=np.float32), 2.2)
        for hy in ys:
            hy_j = float(hy + rng.uniform(-6.0, 6.0))
            dist = np.hypot(xx - hx, yy - hy_j) + 1.4 * _smooth_noise(rng, H, W, scale=4.0)
            inside = np.clip((rad - dist) * 1.6, 0.0, 1.0)
            rim_shadow = np.exp(-0.5 * ((dist - rad) / 1.8) ** 2) * float(rng.uniform(0.35, 0.65))
            # Optional tear slot to edge (wild_21)
            if rng.random() < 0.45:
                in_slot = (np.abs(yy - hy_j) < rad * 0.55) & ((xx < hx) if side_left else (xx > hx))
                inside = np.maximum(inside, in_slot.astype(np.float32) * 0.95)
            R_page = R_page * (1.0 - rim_shadow[:, :, None])
            R_page = R_page * (1.0 - inside[:, :, None]) + hole_bg[None, None, :] * inside[:, :, None]
            alpha_ink = alpha_ink * (1.0 - (inside > 0.25).astype(np.float32))
            distractor = np.maximum(distractor, ((inside > 0.10) | (rim_shadow > 0.12)).astype(np.float32))
            edge_exclude = np.maximum(edge_exclude, (inside > 0.25).astype(np.float32))

    # 2. Stacked ruled cards / notebook sheets peeking along left, right, or bottom edge (wild_03, wild_01, wild_12)
    if rng.random() < 0.62:
        side = str(rng.choice(["left", "right", "bottom"]))
        n_sheets = int(rng.integers(2, 5))
        strip_step = float(rng.uniform(7.0, 14.0))
        total_w = n_sheets * strip_step
        tilt = float(rng.uniform(-0.04, 0.04))
        for si in range(n_sheets):
            d0 = si * strip_step
            d1 = (si + 1) * strip_step
            if side == "left":
                pos = pad + total_w - xx + tilt * (yy - H * 0.5)
            elif side == "right":
                pos = xx - (W - pad - total_w) + tilt * (yy - H * 0.5)
            else:
                pos = yy - (H - pad - total_w) + tilt * (xx - W * 0.5)
            in_strip = (pos >= d0) & (pos < d1)
            if not np.any(in_strip):
                continue
            tone = float(rng.uniform(0.55, 0.88))
            col = np.array([tone, tone * float(rng.uniform(0.92, 1.0)), tone * float(rng.uniform(0.80, 0.98))], dtype=np.float32)
            sheet_lin = np.power(np.clip(col, 0.2, 0.95), 2.2)
            # Crisp dark edge line between stacked sheets
            edge_dark = np.exp(-np.abs(pos - d0) / 1.3) * 0.65
            R_page = np.where(in_strip[:, :, None], sheet_lin[None, None, :] * (1.0 - edge_dark[:, :, None]), R_page)
            # Short horizontal ruled-line ticks peeking out on stacked cards (wild_03!)
            if side in ("left", "right") and rng.random() < 0.70:
                tick_sp = float(rng.uniform(18.0, 28.0))
                ticks = ((yy % tick_sp) < 1.6) & in_strip
                R_page = np.where(ticks[:, :, None], R_page * 0.45, R_page)
            alpha_ink = np.where(in_strip, 0.0, alpha_ink)
            distractor = np.maximum(distractor, in_strip.astype(np.float32))
            edge_exclude = np.maximum(edge_exclude, in_strip.astype(np.float32))

    # Center bindings belong exclusively to _apply_center_spread_spine, which
    # reserves a gutter in the raster, ink target and baseline geometry.
    if rng.random() < 0.65:
        coil_pos = str(rng.choice(["left", "right", "top"], p=[0.37, 0.39, 0.24]))
        ss_c = 2
        coil_img = Image.new("L", (W * ss_c, H * ss_c), 0)
        hl_img = Image.new("L", (W * ss_c, H * ss_c), 0)
        cd = ImageDraw.Draw(coil_img)
        hd_c = ImageDraw.Draw(hl_img)
        double_wire = bool(rng.random() < 0.65)
        step_c = float(rng.uniform(11.0, 20.0))
        half_w = float(rng.uniform(8.5, 16.5))

        if coil_pos == "top":
            # Horizontal top-edge notepad spiral binding (wild_31!)
            coil_y = pad + float(rng.uniform(vis_h * 0.025, vis_h * 0.055))
            # Dark strip above top wire binding where notepad cover / desk peeks through
            top_strip = yy < (coil_y + half_w * 0.65)
            cover_tone = float(rng.uniform(0.18, 0.42))
            cover_lin = np.power(np.array([cover_tone, cover_tone * 0.96, cover_tone * 0.85], dtype=np.float32), 2.2)
            above_wire = yy < coil_y
            R_page = np.where(above_wire[:, :, None], cover_lin[None, None, :], R_page)
            cx = float(pad)
            while cx < W - pad:
                hr = float(rng.uniform(2.6, 4.2))
                hy = coil_y + half_w + 1.5
                cd.rounded_rectangle(
                    ((cx - hr * 0.9) * ss_c, (hy - hr) * ss_c, (cx + hr * 0.9) * ss_c, (hy + hr) * ss_c),
                    radius=max(1, int(hr * 0.6)),
                    fill=225,
                )
                if double_wire:
                    for dx_w in (-2.4, 2.4):
                        x_w = cx + dx_w
                        cd.line(
                            ((x_w * ss_c, max(0.0, (coil_y - half_w) * ss_c)), ((x_w - 0.8) * ss_c, (coil_y + half_w) * ss_c)),
                            fill=255,
                            width=max(3, int(2.2 * ss_c)),
                        )
                        hd_c.line(
                            (((x_w - 0.6) * ss_c, max(0.0, (coil_y - half_w * 0.7) * ss_c)), ((x_w - 1.1) * ss_c, (coil_y + half_w * 0.7) * ss_c)),
                            fill=180,
                            width=max(1, ss_c),
                        )
                else:
                    cd.ellipse(
                        ((cx - 3.6) * ss_c, (coil_y - half_w) * ss_c, (cx + 3.6) * ss_c, (coil_y + half_w) * ss_c),
                        outline=250,
                        width=max(3, int(2.0 * ss_c)),
                    )
                cx += step_c
            edge_exclude = np.maximum(edge_exclude, top_strip.astype(np.float32))
            alpha_ink = np.where(top_strip, 0.0, alpha_ink)
            distractor = np.maximum(distractor, top_strip.astype(np.float32))
        else:
            if coil_pos == "left":
                coil_x = pad + float(rng.uniform(vis_w * 0.025, vis_w * 0.055))
            else:
                coil_x = pad + vis_w - float(rng.uniform(vis_w * 0.025, vis_w * 0.055))
            cy = float(pad)
            while cy < H - pad:
                hr = float(rng.uniform(2.6, 4.2))
                for hx in (coil_x - half_w - 1.5, coil_x + half_w + 1.5):
                    cd.rounded_rectangle(
                        ((hx - hr) * ss_c, (cy - hr * 0.9) * ss_c, (hx + hr) * ss_c, (cy + hr * 0.9) * ss_c),
                        radius=max(1, int(hr * 0.6)),
                        fill=225,
                    )
                if double_wire:
                    for dy_w in (-2.4, 2.4):
                        y_w = cy + dy_w
                        cd.line(
                            (((coil_x - half_w) * ss_c, y_w * ss_c), ((coil_x + half_w) * ss_c, (y_w - 0.8) * ss_c)),
                            fill=255,
                            width=max(3, int(2.2 * ss_c)),
                        )
                        hd_c.line(
                            (((coil_x - half_w * 0.7) * ss_c, (y_w - 0.6) * ss_c), ((coil_x + half_w * 0.7) * ss_c, (y_w - 1.1) * ss_c)),
                            fill=180,
                            width=max(1, ss_c),
                        )
                else:
                    cd.ellipse(
                        ((coil_x - half_w) * ss_c, (cy - 3.6) * ss_c, (coil_x + half_w) * ss_c, (cy + 3.6) * ss_c),
                        outline=250,
                        width=max(3, int(2.0 * ss_c)),
                    )
                cy += step_c
            if coil_pos == "left":
                strip_m = xx <= (coil_x + half_w + 5.0)
                edge_exclude = np.maximum(edge_exclude, strip_m.astype(np.float32))
                alpha_ink = np.where(strip_m, 0.0, alpha_ink)
                distractor = np.maximum(distractor, strip_m.astype(np.float32))
            elif coil_pos == "right":
                strip_m = xx >= (coil_x - half_w - 5.0)
                edge_exclude = np.maximum(edge_exclude, strip_m.astype(np.float32))
                alpha_ink = np.where(strip_m, 0.0, alpha_ink)
                distractor = np.maximum(distractor, strip_m.astype(np.float32))

        coil_a = np.asarray(coil_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        coil_hl = np.asarray(hl_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        coil_a = gaussian_filter(coil_a, sigma=0.4)
        coil_lin = np.power(np.array([0.05, 0.06, 0.07], dtype=np.float32), 2.2)
        glint_lin = np.power(np.array([0.42, 0.44, 0.48], dtype=np.float32), 2.2)
        R_page = R_page * (1.0 - coil_a[:, :, None]) + coil_lin[None, None, :] * coil_a[:, :, None]
        R_page = R_page * (1.0 - 0.35 * coil_hl[:, :, None]) + glint_lin[None, None, :] * (0.35 * coil_hl[:, :, None])
        alpha_ink = alpha_ink * (1.0 - (coil_a > 0.22).astype(np.float32))
        distractor = np.maximum(distractor, (coil_a > 0.08).astype(np.float32))

    if return_mask:
        return R_page, alpha_ink, distractor, edge_exclude
    return R_page, alpha_ink, distractor


def _apply_printed_furniture(
    rng: np.random.Generator,
    R_page: np.ndarray,
    alpha_ink: np.ndarray,
    distractor: np.ndarray,
    word_boxes: list[tuple[int, int, int, int]],
    pad: int = 0,
    strong_mode: bool = False,
    allow_text: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add page furniture under Option A (Purely Visual Textual Signal vs. Coincidental Media):
    - Foreground textual ink (alpha_ink = 1 when allow_text=True): printed headers/subheaders,
      rubber-stamp words, and visible text on an adjacent sheet.
    - Coincidental media (alpha_ink = 0, distractor = 1): translucent highlighter washes, decorative
      double header rules, rubber-stamp box borders & dotted fill-in lines, QR codes, 1D barcodes,
      corner emblems, colored margin pill badges, and adjacent-page seam shadows.
    """
    H, W, _ = R_page.shape
    vis_w = max(64, W - 2 * pad)
    vis_h = max(64, H - 2 * pad)
    ss = 2

    # 1. Translucent highlighter band over existing ink (wild_08, wild_27) — PRESERVES alpha_ink underneath!
    if word_boxes and rng.random() < (0.65 if strong_mode else 0.32):
        hl_mask = np.zeros((H, W), dtype=np.float32)
        hl_img = Image.new("L", (W, H), 0)
        hd = ImageDraw.Draw(hl_img)
        n_hl = int(rng.integers(1, min(4, len(word_boxes)) + 1))
        chosen = rng.choice(len(word_boxes), size=n_hl, replace=False)
        for idx in chosen:
            x0, y0, x1, y1 = word_boxes[int(idx)]
            if x1 - x0 < 12 or y1 <= y0:
                continue
            ext = int(rng.integers(6, 26))
            rx0 = max(0, x0 - 4)
            ry0 = max(0, y0 - 2)
            rx1 = min(W - 1, x1 + ext)
            ry1 = min(H - 1, y1 + 3)
            if rx1 <= rx0 + 2 or ry1 <= ry0 + 2:
                continue
            rad = min(4, (rx1 - rx0) // 2, (ry1 - ry0) // 2)
            hd.rounded_rectangle((rx0, ry0, rx1, ry1), radius=rad, fill=230)
        hl_mask = gaussian_filter(np.asarray(hl_img, dtype=np.float32) / 255.0, sigma=0.8)
        hl_pal = [
            np.array([0.04, 0.06, 0.62], dtype=np.float32),  # neon yellow highlighter (wild_27)
            np.array([0.48, 0.06, 0.14], dtype=np.float32),  # cyan-mint highlighter (wild_08)
            np.array([0.05, 0.36, 0.16], dtype=np.float32),  # pastel pink box/highlighter (wild_27)
            np.array([0.42, 0.04, 0.44], dtype=np.float32),  # neon green highlighter
        ]
        k_hl = hl_pal[int(rng.integers(0, len(hl_pal)))] * float(rng.uniform(0.75, 1.30))
        R_page = R_page * np.exp(-hl_mask[:, :, None] * k_hl[None, None, :])
        # Mark highlighter pixels as distractors (overlapping alpha_ink stays positive via final mask!)
        distractor = np.maximum(distractor, (hl_mask > 0.15).astype(np.float32))

    # 2. Printed header / bold title / diary date + optional double decorative rule
    # Option A: printed header glyphs -> alpha_ink=1 (if allow_text); decorative rules -> distractor=1
    if rng.random() < (0.78 if strong_mode else 0.42):
        p_txt_img = Image.new("L", (W * ss, H * ss), 0)
        p_rule_img = Image.new("L", (W * ss, H * ss), 0)
        pd_txt = ImageDraw.Draw(p_txt_img)
        pd_rule = ImageDraw.Draw(p_rule_img)
        hdr_px = float(rng.uniform(13.0, 34.0))
        hy = pad + int(rng.uniform(6, max(12, min(48, vis_h * 0.22))))
        use_heb = bool(rng.random() < 0.68)
        if allow_text:
            f_hdr = _load_printed_font(rng, int(round(hdr_px * ss)), lang="hebrew" if use_heb else "latin")
            if f_hdr is not None:
                txt = (
                    _hebrew_visual_text(PRINTED_HEBREW_HEADERS[int(rng.integers(0, len(PRINTED_HEBREW_HEADERS)))])
                    if use_heb
                    else PRINTED_LATIN_HEADERS[int(rng.integers(0, len(PRINTED_LATIN_HEADERS)))]
                )
                hx = pad + int(rng.uniform(12, max(18, vis_w * 0.36)))
                sw_bold = int(rng.choice([0, 0, 1]))
                pd_txt.text((hx * ss, hy * ss), txt, font=f_hdr, fill=255, stroke_width=sw_bold)
                # Optional second printed subheader line (clinical forms / archival headers like wild_23, wild_26)
                if rng.random() < 0.40 and hy + hdr_px * 2.3 < H - pad:
                    f_sub = _load_printed_font(rng, int(round(max(11.0, hdr_px * 0.68) * ss)), lang="hebrew" if use_heb else "latin")
                    if f_sub is not None:
                        sub_txt = (
                            _hebrew_visual_text(PRINTED_HEBREW_HEADERS[int(rng.integers(0, len(PRINTED_HEBREW_HEADERS)))])
                            if use_heb
                            else PRINTED_LATIN_HEADERS[int(rng.integers(0, len(PRINTED_LATIN_HEADERS)))]
                        )
                        pd_txt.text((hx * ss, (hy + hdr_px * 1.25) * ss), sub_txt, font=f_sub, fill=245)
        if rng.random() < 0.55 or not allow_text:
            rule_y = hy + hdr_px + 5.0
            pd_rule.line(((pad * ss, rule_y * ss), ((W - pad) * ss, rule_y * ss)), fill=235, width=2)
            pd_rule.line(((pad * ss, (rule_y + 3.0) * ss), ((W - pad) * ss, (rule_y + 3.0) * ss)), fill=235, width=2)

        p_k = np.array([1.0, 1.0, 1.0], dtype=np.float32) * float(np.exp(rng.uniform(np.log(1.15), np.log(4.80))))
        if allow_text:
            p_txt_a = np.asarray(p_txt_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            R_page = R_page * np.exp(-p_txt_a[:, :, None] * p_k[None, None, :])
            alpha_ink = np.maximum(alpha_ink, p_txt_a)
        p_rule_a = np.asarray(p_rule_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        R_page = R_page * np.exp(-p_rule_a[:, :, None] * p_k[None, None, :])
        distractor = np.maximum(distractor, (p_rule_a > 0.12).astype(np.float32))

    # 3. Purple/blue/red rubber ink stamp (wild_07):
    # Option A: outer stamp box & dotted fill-in leader lines -> distractor=1; stamped words -> alpha_ink=1 (if allow_text)
    if rng.random() < (0.55 if strong_mode else 0.18):
        st_frame_img = Image.new("L", (W * ss, H * ss), 0)
        st_txt_img = Image.new("L", (W * ss, H * ss), 0)
        sd_frame = ImageDraw.Draw(st_frame_img)
        sd_txt = ImageDraw.Draw(st_txt_img)
        sw_hi = max(48.0, min(195.0, vis_w * 0.55))
        sw_lo = min(115.0, sw_hi * 0.72)
        sh_hi = max(36.0, min(115.0, vis_h * 0.36))
        sh_lo = min(68.0, sh_hi * 0.72)
        sw = int(rng.uniform(sw_lo, sw_hi))
        sh = int(rng.uniform(sh_lo, sh_hi))
        sx0 = pad + int(rng.uniform(8, max(12, vis_w - sw - 8)))
        sy0 = pad + int(rng.uniform(8, max(12, vis_h - sh - 8)))
        sd_frame.rectangle((sx0 * ss, sy0 * ss, (sx0 + sw) * ss, (sy0 + sh) * ss), outline=245, width=3)
        # Dotted fill-in leader lines inside stamp box (form media -> distractor)
        for ri in range(3):
            ry = sy0 + 34 + ri * 18
            if ry + 4 < sy0 + sh:
                for dx_dot in range(sx0 + 10, sx0 + sw - (48 if allow_text else 10), 6):
                    sd_frame.ellipse(((dx_dot - 1) * ss, (ry - 1) * ss, (dx_dot + 1) * ss, (ry + 1) * ss), fill=225)
        if allow_text:
            f_st = _load_printed_font(rng, int(13 * ss), lang="hebrew")
            if f_st is not None:
                sd_txt.text(((sx0 + 8) * ss, (sy0 + 6) * ss), _hebrew_visual_text("מצלומי משק משואות"), font=f_st, fill=245)
                f_sm = _load_printed_font(rng, int(10 * ss), lang="hebrew")
                if f_sm is not None:
                    for ri, lbl in enumerate(["תאריך:", "תמונה מס׳:", "הנושא:"]):
                        ry = sy0 + 26 + ri * 18
                        if ry + 12 < sy0 + sh:
                            sd_txt.text(((sx0 + sw - 46) * ss, ry * ss), _hebrew_visual_text(lbl), font=f_sm, fill=235)
        grain = np.clip(0.78 + 0.32 * _smooth_noise(rng, H, W, scale=3.0), 0.38, 1.05).astype(np.float32)
        st_frame_a = np.asarray(st_frame_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        st_txt_a = np.asarray(st_txt_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        stamp_pal = [
            np.array([0.85, 1.55, 0.35], dtype=np.float32),  # purple/violet rubber stamp (wild_07!)
            np.array([1.45, 0.95, 0.25], dtype=np.float32),  # blue office stamp
            np.array([0.25, 1.45, 1.45], dtype=np.float32),  # red archival stamp
        ]
        k_st = stamp_pal[int(rng.integers(0, len(stamp_pal)))] * float(rng.uniform(0.95, 1.55))
        st_vis = np.maximum(st_frame_a, st_txt_a) * grain
        R_page = R_page * np.exp(-st_vis[:, :, None] * k_st[None, None, :])
        if allow_text:
            alpha_ink = np.maximum(alpha_ink, st_txt_a)
        distractor = np.maximum(distractor, ((st_frame_a * grain) > 0.12).astype(np.float32))

    # 4. QR code / 1D barcode / corner recycling icon / colored side pill badge (wild_10, wild_12, wild_30)
    if rng.random() < (0.65 if strong_mode else 0.22):
        g_img = Image.new("L", (W * ss, H * ss), 0)
        gd = ImageDraw.Draw(g_img)
        gkind = str(rng.choice(["qr", "barcode", "corner_icon", "side_badge"]))
        if gkind == "qr":
            qsize = int(rng.integers(32, 54))
            qx0 = pad + int(rng.choice([rng.uniform(8, 28), max(12, vis_w - qsize - 24)]))
            qy0 = pad + int(rng.uniform(12, max(16, vis_h - qsize - 16)))
            n_mod = 15
            cell = max(2, int(round(qsize * ss / n_mod)))
            mat = (rng.random((n_mod, n_mod)) < 0.52).astype(np.uint8)
            for fy, fx in ((0, 0), (0, n_mod - 5), (n_mod - 5, 0)):
                mat[fy : fy + 5, fx : fx + 5] = 1
                mat[fy + 1 : fy + 4, fx + 1 : fx + 4] = 0
                mat[fy + 2, fx + 2] = 1
            for r in range(n_mod):
                for c in range(n_mod):
                    if mat[r, c]:
                        x0 = qx0 * ss + c * cell
                        y0 = qy0 * ss + r * cell
                        gd.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=255)
        elif gkind == "barcode":
            bx0 = pad + int(rng.uniform(8, max(12, vis_w - 75)))
            by0 = pad + int(rng.choice([rng.uniform(8, 28), max(12, vis_h - 46)]))
            bx = bx0 * ss
            for _ in range(22):
                bw = int(rng.integers(2, 6))
                if rng.random() < 0.65:
                    gd.rectangle((bx, by0 * ss, bx + bw, (by0 + 28) * ss), fill=250)
                bx += bw + int(rng.integers(2, 5))
        elif gkind == "corner_icon":
            # Bold triangular/circular printed corner emblem (recycling icon like wild_30!)
            rad = float(rng.uniform(11, 20)) * ss
            cx = (pad + float(rng.choice([24, vis_w - 24]))) * ss
            cy = (pad + float(rng.choice([24, vis_h - 24]))) * ss
            pts = [
                (cx + rad * math.cos(math.radians(-90 + 120 * k)), cy + rad * math.sin(math.radians(-90 + 120 * k)))
                for k in range(3)
            ]
            gd.polygon(pts, outline=255, width=max(3, int(rad * 0.18)))
            gd.ellipse((cx - rad * 0.52, cy - rad * 0.52, cx + rad * 0.52, cy + rad * 0.52), outline=245, width=max(2, int(rad * 0.14)))
        else:
            # Side-margin printed pill badge (like wild_10 blue side strip!)
            bx = pad + (6 if rng.random() < 0.5 else max(10, vis_w - 24))
            by0 = pad + int(vis_h * 0.22)
            by1 = pad + int(vis_h * 0.58)
            gd.rounded_rectangle((bx * ss, by0 * ss, (bx + 16) * ss, by1 * ss), radius=8 * ss, outline=240, fill=140, width=3)

        g_a = np.asarray(g_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        g_k = (
            np.array([1.2, 0.55, 0.15], dtype=np.float32)
            if gkind == "side_badge"
            else np.array([1.0, 1.0, 1.0], dtype=np.float32) * float(np.exp(rng.uniform(np.log(1.40), np.log(5.50))))
        )
        R_page = R_page * np.exp(-g_a[:, :, None] * g_k[None, None, :])
        alpha_ink = alpha_ink * (1.0 - (g_a > 0.25).astype(np.float32))
        distractor = np.maximum(distractor, (g_a > 0.12).astype(np.float32))

    # 5. Peeking adjacent page strip on far left/right (wild_29, wild_12):
    # Option A: physical page-edge seam shadow -> distractor=1; visible text on adjacent sheet -> alpha_ink=1 (if allow_text)
    if rng.random() < (0.40 if strong_mode else 0.12):
        side_l = bool(rng.random() < 0.5)
        strip_w = int(rng.uniform(22, 46))
        sx0 = pad if side_l else W - pad - strip_w
        seam_x = float(pad + strip_w) if side_l else float(W - pad - strip_w)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        in_strip = (xx < seam_x) if side_l else (xx > seam_x)
        # Adjacent sheet replaces main-page pixels inside the strip + casts a physical seam shadow
        adj_tone = np.power(np.clip(np.array([0.92, 0.90, 0.86], dtype=np.float32) + rng.uniform(-0.06, 0.04, 3), 0.72, 0.98), 2.2)
        R_page = np.where(in_strip[:, :, None], adj_tone[None, None, :], R_page)
        alpha_ink = np.where(in_strip, 0.0, alpha_ink)
        seam_dist = np.abs(xx - seam_x)
        seam_a = np.exp(-0.5 * (seam_dist / float(rng.uniform(1.5, 3.2))) ** 2).astype(np.float32)
        R_page = R_page * (1.0 - 0.55 * seam_a[:, :, None])
        distractor = np.maximum(distractor, (seam_a > 0.18).astype(np.float32))
        if allow_text:
            p_img = Image.new("L", (W * ss, H * ss), 0)
            pd = ImageDraw.Draw(p_img)
            f_adj = _load_printed_font(rng, int(11 * ss), lang="hebrew" if rng.random() < 0.7 else "latin")
            if f_adj is not None:
                for ry in range(pad + 18, H - pad - 18, 18):
                    txt = _hebrew_visual_text("הערה מודפסת בעמוד") if rng.random() < 0.7 else "printed adjacent text"
                    pd.text(((sx0 - (24 if side_l else 0)) * ss, ry * ss), txt, font=f_adj, fill=240)
            p_a = np.asarray(p_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            p_a = p_a * in_strip.astype(np.float32)
            R_page = R_page * np.exp(-p_a[:, :, None] * 1.45)
            alpha_ink = np.maximum(alpha_ink, p_a)

    # 6. Small printed decorative stationery floral/botanical header emblem (wild_31 ornament; distractor=1, alpha_ink=0)
    if rng.random() < (0.42 if strong_mode else 0.22):
        rad_e = int(rng.integers(14, 30))
        ex = pad + int(rng.uniform(max(rad_e + 8, vis_w * 0.18), max(rad_e + 12, vis_w * 0.82)))
        ey = pad + int(rng.uniform(rad_e + 6, max(rad_e + 10, min(vis_h * 0.30, 120))))
        if 0 <= ex - rad_e and ex + rad_e < W and 0 <= ey - rad_e and ey + rad_e < H:
            stem_img = Image.new("L", (W * ss, H * ss), 0)
            leaf_img = Image.new("L", (W * ss, H * ss), 0)
            petal_img = Image.new("L", (W * ss, H * ss), 0)
            sd, ld, pd_em = ImageDraw.Draw(stem_img), ImageDraw.Draw(leaf_img), ImageDraw.Draw(petal_img)
            cx_s, cy_s, rs = ex * ss, ey * ss, rad_e * ss
            sd.arc((cx_s - rs, cy_s + rs * 0.15, cx_s + rs, cy_s + rs * 1.15), start=20, end=160, fill=240, width=max(2, ss + 1))
            sd.line(((cx_s, cy_s + int(rs * 0.85)), (cx_s, cy_s - int(rs * 0.65))), fill=235, width=max(2, ss))
            for ang_deg in (-55, -28, 28, 55):
                ang = np.deg2rad(ang_deg)
                bx = int(cx_s + np.sin(ang) * rs * 0.78)
                by = int(cy_s + rs * 0.35 - np.cos(ang) * rs * 0.88)
                sd.line(((cx_s, cy_s + int(rs * 0.45)), (bx, by)), fill=220, width=max(1, ss))
                lx = int((cx_s + bx) * 0.5)
                ly = int((cy_s + rs * 0.45 + by) * 0.5)
                lr = max(3, int(rs * 0.16))
                ld.ellipse((lx - lr, ly - lr // 2, lx + lr, ly + lr // 2), fill=235)
                pr = max(4, int(rs * 0.20))
                for p_ang in np.linspace(0, 2 * np.pi, 5, endpoint=False):
                    px = int(bx + np.cos(p_ang) * pr * 0.55)
                    py = int(by + np.sin(p_ang) * pr * 0.55)
                    pd_em.ellipse((px - pr // 2, py - pr // 2, px + pr // 2, py + pr // 2), fill=240)
            pr0 = max(5, int(rs * 0.24))
            for p_ang in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                px = int(cx_s + np.cos(p_ang) * pr0 * 0.55)
                py = int(cy_s - rs * 0.55 + np.sin(p_ang) * pr0 * 0.55)
                pd_em.ellipse((px - pr0 // 2, py - pr0 // 2, px + pr0 // 2, py + pr0 // 2), fill=245)

            m_stem = np.asarray(stem_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            m_leaf = np.asarray(leaf_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            m_petal = np.asarray(petal_img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            k_stem = np.array([1.75, 1.85, 2.05], dtype=np.float32) * float(rng.uniform(0.75, 1.25))
            k_leaf = np.array([1.45, 0.72, 1.55], dtype=np.float32) * float(rng.uniform(0.75, 1.25))
            petal_pals = [
                np.array([0.35, 1.85, 1.95], dtype=np.float32),
                np.array([0.45, 1.15, 2.10], dtype=np.float32),
                np.array([1.30, 1.65, 0.45], dtype=np.float32),
                np.array([1.60, 1.65, 1.75], dtype=np.float32),
            ]
            k_petal = petal_pals[int(rng.integers(0, len(petal_pals)))] * float(rng.uniform(0.75, 1.25))
            R_page = R_page * np.exp(
                -(m_stem[:, :, None] * k_stem + m_leaf[:, :, None] * k_leaf + m_petal[:, :, None] * k_petal)
            )
            em_union = np.maximum(np.maximum(m_stem, m_leaf), m_petal)
            alpha_ink = np.where(em_union > 0.12, 0.0, alpha_ink)
            distractor = np.maximum(distractor, (em_union > 0.10).astype(np.float32))

    return R_page, alpha_ink, distractor


def _apply_ui_chrome(
    rng: np.random.Generator,
    R_page: np.ndarray,
    alpha_ink: np.ndarray,
    distractor: np.ndarray,
    pad: int = 0,
    return_mask: bool = False,
) -> tuple:
    """Overlay frosted dark OR light-mode floating iOS/tablet screenshot bars & pills (Upgrade 6 + Stage1 v2: wild_27)."""
    H, W, _ = R_page.shape
    vis_h = max(64, H - 2 * pad)
    vis_w = max(64, W - 2 * pad)
    top_h = int(round(vis_h * float(rng.uniform(0.08, 0.13))))
    bot_h = int(round(vis_h * float(rng.uniform(0.07, 0.11))))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    top_mask = yy < (pad + top_h)
    bot_mask = yy > (H - pad - bot_h)
    chrome_mask = (top_mask | bot_mask).astype(np.float32)

    light_mode = bool(rng.random() < 0.55)
    blurred = np.stack([gaussian_filter(R_page[:, :, c], sigma=4.5) for c in range(3)], axis=-1)
    if light_mode:
        # Light-mode frosted iOS screenshot (wild_27): soft gray/white translucent top bar + floating circular buttons & bottom pill
        bar_col = np.power(np.array([0.82, 0.83, 0.85], dtype=np.float32), 2.2)
        bar_alpha = float(rng.uniform(0.55, 0.78))
        icon_lin = np.power(np.array([0.16, 0.18, 0.22], dtype=np.float32), 2.2)
        frosted = blurred * (1.0 - bar_alpha) + bar_col[None, None, :] * bar_alpha
        R_page = np.where((top_mask | bot_mask)[:, :, None], frosted, R_page)

        # Floating translucent circular corner pills extending below top bar (wild_27 '<' and '...' pills!)
        pill_mask_img = Image.new("L", (W, H), 0)
        pm_d = ImageDraw.Draw(pill_mask_img)
        ui_img = Image.new("L", (W, H), 0)
        ud = ImageDraw.Draw(ui_img)

        pr = max(10, int(round(vis_w * float(rng.uniform(0.032, 0.048)))))
        py_f = pad + top_h + int(round(pr * float(rng.uniform(0.25, 0.90))))
        px_l = pad + int(round(vis_w * 0.06)) + pr
        px_r = W - pad - int(round(vis_w * 0.06)) - pr
        for px in (px_l, px_r):
            pm_d.ellipse((px - pr, py_f - pr, px + pr, py_f + pr), fill=255)
        # Draw '<' chevron inside left floating circle and '...' inside right floating circle
        ud.line([(px_l + 3, py_f - 5), (px_l - 3, py_f), (px_l + 3, py_f + 5)], fill=235, width=2)
        for dx_d in (-5, 0, 5):
            ud.ellipse((px_r + dx_d - 1, py_f - 1, px_r + dx_d + 1, py_f + 1), fill=235)

        # Top status bar text (time + battery/signal icons)
        f_ui = _load_printed_font(rng, 11, lang="latin")
        if f_ui is not None:
            ud.text((pad + 18, pad + max(4, top_h // 4)), "22:24", font=f_ui, fill=240)
        ud.rounded_rectangle((W - pad - 34, pad + max(4, top_h // 4), W - pad - 14, pad + max(4, top_h // 4) + 10), radius=2, outline=220, width=1)

        # Bottom floating rounded pill toolbar + dark iOS home indicator
        cy_b = H - pad - int(round(bot_h * 0.56))
        pw_half = int(round(vis_w * float(rng.uniform(0.32, 0.42))))
        ph_half = max(11, int(round(bot_h * 0.28)))
        pm_d.rounded_rectangle((W // 2 - pw_half, cy_b - ph_half, W // 2 + pw_half, cy_b + ph_half), radius=ph_half, fill=255)
        for bx in np.linspace(W // 2 - pw_half + 20, W // 2 + pw_half - 20, 4):
            ud.ellipse((bx - 5, cy_b - 5, bx + 5, cy_b + 5), outline=235, width=2)
        # Home indicator bar
        hy_i = H - pad - max(5, bot_h // 7)
        ud.rounded_rectangle((W // 2 - vis_w // 6, hy_i - 2, W // 2 + vis_w // 6, hy_i + 2), radius=2, fill=245)

        pill_a = np.asarray(pill_mask_img, dtype=np.float32) / 255.0
        pill_col = np.power(np.array([0.88, 0.89, 0.91], dtype=np.float32), 2.2)
        R_page = R_page * (1.0 - 0.72 * pill_a[:, :, None]) + pill_col[None, None, :] * (0.72 * pill_a[:, :, None])
        ui_a = np.asarray(ui_img, dtype=np.float32) / 255.0
        R_page = R_page * (1.0 - ui_a[:, :, None]) + icon_lin[None, None, :] * ui_a[:, :, None]
        chrome_mask = np.maximum(chrome_mask, (pill_a > 0.20).astype(np.float32))
    else:
        # Dark frosted status/toolbars
        bar_col = np.power(np.array([0.11, 0.12, 0.14], dtype=np.float32), 2.2)
        bar_alpha = float(rng.uniform(0.68, 0.88))
        frosted = blurred * (1.0 - bar_alpha) + bar_col[None, None, :] * bar_alpha
        R_page = np.where((top_mask | bot_mask)[:, :, None], frosted, R_page)

        ui_img = Image.new("L", (W, H), 0)
        ud = ImageDraw.Draw(ui_img)
        cy_t = pad + top_h // 2
        ud.ellipse((pad + 14, cy_t - 10, pad + 34, cy_t + 10), outline=220, width=2)
        for bi in range(3):
            bx = W - pad - 24 - bi * 26
            ud.ellipse((bx - 8, cy_t - 8, bx + 8, cy_t + 8), outline=210, width=2)
        f_ui = _load_printed_font(rng, 11, lang="latin")
        if f_ui is not None:
            ud.text((pad + 44, cy_t - 6), "22:24  Notes_11", font=f_ui, fill=235)
        cy_b = H - pad - bot_h // 2
        ud.rounded_rectangle((pad + 26, cy_b - 13, W - pad - 26, cy_b + 13), radius=13, outline=210, width=2)
        for bx in np.linspace(pad + 52, W - pad - 52, 5):
            ud.ellipse((bx - 6, cy_b - 6, bx + 6, cy_b + 6), fill=225)
        ui_a = np.asarray(ui_img, dtype=np.float32) / 255.0
        R_page = R_page * (1.0 - ui_a[:, :, None]) + 0.85 * ui_a[:, :, None]

    alpha_ink = np.where(chrome_mask > 0.5, 0.0, alpha_ink)
    distractor = np.maximum(distractor, chrome_mask)
    if return_mask:
        return R_page, alpha_ink, distractor, chrome_mask
    return R_page, alpha_ink, distractor


def _apply_stains_and_creases(
    rng: np.random.Generator,
    R_paper: np.ndarray,
    distractor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Add translucent coffee/water rings, paper fold crease, and stray fibers."""
    H, W, _ = R_paper.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1. Coffee / water ring stain
    if rng.random() < 0.75:
        cx, cy = float(rng.uniform(W * 0.15, W * 0.85)), float(rng.uniform(H * 0.15, H * 0.85))
        rad = float(rng.uniform(28, 85))
        d = np.hypot(xx - cx, yy - cy) + 4.0 * _smooth_noise(rng, H, W, scale=22.0)
        ring = np.exp(-0.5 * ((d - rad) / float(rng.uniform(2.5, 5.5))) ** 2) * float(rng.uniform(0.18, 0.36))
        fill = (d < rad).astype(np.float32) * float(rng.uniform(0.04, 0.10))
        stain = np.clip(ring + fill, 0.0, 0.45)
        k_stain = np.array([0.28, 0.52, 0.85], dtype=np.float32)
        R_paper = R_paper * np.exp(-stain[:, :, None] * k_stain[None, None, :])
        distractor = np.maximum(distractor, (ring > 0.08).astype(np.float32))

    # 2. Sharp paper fold / crease line
    if rng.random() < 0.75:
        ang = float(rng.uniform(0, math.pi))
        cx, cy = float(rng.uniform(W * 0.25, W * 0.75)), float(rng.uniform(H * 0.25, H * 0.75))
        signed = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        crease = np.exp(-0.5 * (signed / 2.2) ** 2) * float(rng.uniform(0.14, 0.28))
        highlight = np.exp(-0.5 * ((signed - 3.0) / 3.5) ** 2) * 0.08
        R_paper = np.clip(R_paper * (1.0 - crease + highlight)[:, :, None], 0.02, 1.0)
        distractor = np.maximum(distractor, (crease > 0.07).astype(np.float32))

    # 3. Thin printed box/border or stray hair/lint fiber (hard negative thin curve)
    if rng.random() < 0.65:
        fib = Image.new("L", (W, H), 0)
        fdraw = ImageDraw.Draw(fib)
        for _ in range(int(rng.integers(1, 4))):
            fx, fy = float(rng.uniform(20, W - 20)), float(rng.uniform(20, H - 20))
            pts = [(fx, fy)]
            a = float(rng.uniform(0, 2 * math.pi))
            for _ in range(6):
                a += float(rng.uniform(-0.45, 0.45))
                fx += math.cos(a) * float(rng.uniform(5, 11))
                fy += math.sin(a) * float(rng.uniform(5, 11))
                pts.append((fx, fy))
            fdraw.line(pts, fill=200, width=1)
        f_arr = gaussian_filter(np.asarray(fib, dtype=np.float32) / 255.0, sigma=0.5)
        R_paper = R_paper * np.exp(-f_arr[:, :, None] * 0.45)
        distractor = np.maximum(distractor, (f_arr > 0.08).astype(np.float32))

    return R_paper, distractor


def _apply_finger_occluder(
    rng: np.random.Generator,
    R_page: np.ndarray,
    alpha_ink: np.ndarray,
    distractor: np.ndarray,
    pad: int = 0,
    return_mask: bool = False,
) -> tuple:
    """Composite a curved thumb/finger holding a bottom or side page corner."""
    H, W, _ = R_page.shape
    vis_w = max(64, W - 2 * pad)
    vis_h = max(64, H - 2 * pad)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    corner = int(rng.integers(0, 4))
    cx = pad + (float(rng.uniform(vis_w * 0.08, vis_w * 0.35)) if corner in (0, 2) else float(rng.uniform(vis_w * 0.65, vis_w * 0.92)))
    cy = pad + (float(rng.uniform(vis_h * 0.88, vis_h * 1.02)) if corner in (0, 1) else float(rng.uniform(-vis_h * 0.02, vis_h * 0.12)))
    rx, ry = float(rng.uniform(34, 62)), float(rng.uniform(22, 42))
    ang = float(rng.uniform(-0.45, 0.45))
    dx = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
    dy = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
    ell = np.hypot(dx / rx, dy / ry)
    finger_mask = np.clip((1.0 - ell) * 14.0, 0.0, 1.0)
    # Soft contact shadow around the finger
    shadow = 1.0 - 0.42 * np.exp(-np.maximum(ell - 0.95, 0.0) / 0.25) * (ell >= 0.95)
    R_page = R_page * shadow[:, :, None]

    skin_pal = [
        np.array([0.76, 0.61, 0.50], dtype=np.float32),
        np.array([0.62, 0.46, 0.36], dtype=np.float32),
        np.array([0.84, 0.70, 0.60], dtype=np.float32),
    ]
    skin = skin_pal[int(rng.integers(0, len(skin_pal)))]
    shade = np.clip(1.0 - 0.32 * ell**2 + 0.03 * _smooth_noise(rng, H, W, scale=12.0), 0.45, 1.05)
    skin_lin = np.power(np.clip(skin[None, None, :] * shade[:, :, None], 0.05, 0.96), 2.2)

    R_page = R_page * (1.0 - finger_mask[:, :, None]) + skin_lin * finger_mask[:, :, None]
    alpha_ink = alpha_ink * (1.0 - (finger_mask > 0.35).astype(np.float32))
    distractor = np.maximum(distractor, (finger_mask > 0.10).astype(np.float32))
    if return_mask:
        return R_page, alpha_ink, distractor, (finger_mask > 0.35).astype(np.float32)
    return R_page, alpha_ink, distractor


def _resample_polyline_np(pts: np.ndarray, n_points: int = 16) -> np.ndarray:
    """Arc-length-uniform polyline resampling in NumPy -> shape (n_points, 2) float32."""
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if p.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if p.shape[0] == 1:
        return np.repeat(p, n_points, axis=0)
    diffs = p[1:] - p[:-1]
    segs = np.linalg.norm(diffs, axis=-1)
    total = float(segs.sum())
    if total < 1e-6:
        return np.repeat(p[:1], n_points, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    q = np.linspace(0.0, total, int(n_points), dtype=np.float32)
    xs = np.interp(q, cum, p[:, 0])
    ys = np.interp(q, cum, p[:, 1])
    return np.stack([xs, ys], axis=-1).astype(np.float32)


def _eval_2d_warp_inverse(
    x_out: np.ndarray,
    y_out: np.ndarray,
    H: int,
    W: int,
    deg: float,
    curl_amp: float,
    persp_x: float,
    persp_y: float,
    gutter_side: float,
    curl_sign: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact evaluation of the inverse map (x_out, y_out) -> (sx, sy) used by _warp_curl_and_perspective."""
    cy, cx = H * 0.5, W * 0.5
    u = (x_out - cx) / max(W * 0.5, 1.0)
    v = (y_out - cy) / max(H * 0.5, 1.0)
    denom = np.clip(1.0 + persp_x * u + persp_y * v, 0.65, 1.45)
    u_p = u / denom
    v_p = v / denom
    t_gutter = np.clip((gutter_side * u_p + 0.35) / 1.35, 0.0, 1.0)
    curl_profile = t_gutter**2.2
    dy_curl = curl_amp * curl_profile * (v_p * 0.65 + 0.55 * curl_sign)
    dx_curl = -gutter_side * curl_amp * 0.35 * curl_profile
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    sx = cx + (u_p * W * 0.5 + dx_curl) * ca - (v_p * H * 0.5 + dy_curl) * sa
    sy = cy + (u_p * W * 0.5 + dx_curl) * sa + (v_p * H * 0.5 + dy_curl) * ca
    return sx, sy


def _map_baselines_through_2d_warp(
    baselines: list[dict],
    H: int,
    W: int,
    warp_params: dict | None,
) -> list[dict]:
    """Map flat-page baseline points (sx, sy) -> warped output (x_out, y_out) via 2D Newton inversion."""
    if not warp_params or not baselines:
        return baselines
    deg = float(warp_params["deg"])
    curl_amp = float(warp_params["curl_amp"])
    persp_x = float(warp_params["persp_x"])
    persp_y = float(warp_params["persp_y"])
    gutter_side = float(warp_params["gutter_side"])
    curl_sign = float(warp_params["curl_sign"])

    cy, cx = H * 0.5, W * 0.5
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)

    out: list[dict] = []
    eps = 0.5
    for item in baselines:
        pts = _resample_polyline_np(item["pts"], n_points=24)
        sx_t = pts[:, 0]
        sy_t = pts[:, 1]
        # Initial guess: exact inverse rotation around (cx, cy)
        dx0 = sx_t - cx
        dy0 = sy_t - cy
        xo = cx + dx0 * ca + dy0 * sa
        yo = cy - dx0 * sa + dy0 * ca
        # 6 vectorized finite-difference Newton iterations converge to < 1e-3 px
        for _ in range(6):
            fx, fy = _eval_2d_warp_inverse(xo, yo, H, W, deg, curl_amp, persp_x, persp_y, gutter_side, curl_sign)
            rx = fx - sx_t
            ry = fy - sy_t
            if float(np.max(np.abs(rx)) + np.max(np.abs(ry))) < 1e-3:
                break
            fx_dx, fy_dx = _eval_2d_warp_inverse(xo + eps, yo, H, W, deg, curl_amp, persp_x, persp_y, gutter_side, curl_sign)
            fx_dy, fy_dy = _eval_2d_warp_inverse(xo, yo + eps, H, W, deg, curl_amp, persp_x, persp_y, gutter_side, curl_sign)
            j00 = (fx_dx - fx) / eps
            j10 = (fy_dx - fy) / eps
            j01 = (fx_dy - fx) / eps
            j11 = (fy_dy - fy) / eps
            det = j00 * j11 - j01 * j10
            safe_det = np.where(np.abs(det) < 1e-6, 1.0, det)
            step_x = (j11 * rx - j01 * ry) / safe_det
            step_y = (-j10 * rx + j00 * ry) / safe_det
            xo = xo - np.clip(step_x, -40.0, 40.0)
            yo = yo - np.clip(step_y, -40.0, 40.0)
        entry = dict(item)
        entry["pts"] = np.stack([xo, yo], axis=-1).astype(np.float32)
        out.append(entry)
    return out


def _map_points_through_2d_warp(
    pts_xy: np.ndarray,
    H: int,
    W: int,
    warp_params: dict | None,
) -> np.ndarray:
    """Map arbitrary 2D point array (N, 2) through exact 2D curl/perspective warp without resampling."""
    pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 2)
    if not warp_params or pts.shape[0] == 0:
        return pts
    deg = float(warp_params["deg"])
    curl_amp = float(warp_params["curl_amp"])
    persp_x = float(warp_params["persp_x"])
    persp_y = float(warp_params["persp_y"])
    gutter_side = float(warp_params["gutter_side"])
    curl_sign = float(warp_params["curl_sign"])

    cy, cx = H * 0.5, W * 0.5
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    sx_t = pts[:, 0]
    sy_t = pts[:, 1]
    dx0 = sx_t - cx
    dy0 = sy_t - cy
    xo = cx + dx0 * ca + dy0 * sa
    yo = cy - dx0 * sa + dy0 * ca
    eps = 0.5
    for _ in range(6):
        fx, fy = _eval_2d_warp_inverse(xo, yo, H, W, deg, curl_amp, persp_x, persp_y, gutter_side, curl_sign)
        rx = fx - sx_t
        ry = fy - sy_t
        if float(np.max(np.abs(rx)) + np.max(np.abs(ry))) < 1e-3:
            break
        fx_dx, fy_dx = _eval_2d_warp_inverse(xo + eps, yo, H, W, deg, curl_amp, persp_x, persp_y, gutter_side, curl_sign)
        fx_dy, fy_dy = _eval_2d_warp_inverse(xo, yo + eps, H, W, deg, curl_amp, persp_x, persp_y, gutter_side, curl_sign)
        j00 = (fx_dx - fx) / eps
        j10 = (fy_dx - fy) / eps
        j01 = (fx_dy - fx) / eps
        j11 = (fy_dy - fy) / eps
        det = j00 * j11 - j01 * j10
        safe_det = np.where(np.abs(det) < 1e-6, 1.0, det)
        step_x = (j11 * rx - j01 * ry) / safe_det
        step_y = (-j10 * rx + j00 * ry) / safe_det
        xo = xo - np.clip(step_x, -40.0, 40.0)
        yo = yo - np.clip(step_y, -40.0, 40.0)
    return np.stack([xo, yo], axis=-1).astype(np.float32)


def _clip_and_split_baselines_flat(
    baselines: list[dict],
    region_keep_mask: np.ndarray | None,
    alpha_ink: np.ndarray,
    line_spacing: float,
    spine_cx: float | None = None,
    gutter_half: float = 0.0,
    edge_exclude_mask: np.ndarray | None = None,
    alpha_ink_raw: np.ndarray | None = None,
    page_mask_full: np.ndarray | None = None,
    min_visibility: float = 0.80,
) -> list[dict]:
    """Clip baselines to keep_mask, page_mask & ink on flat page, requiring >=80% ink/body visibility."""
    if not baselines:
        return []
    H, W = alpha_ink.shape
    ink_bin = alpha_ink > 0.14
    out: list[dict] = []
    for item in baselines:
        pts = np.asarray(item["pts"], dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] < 2:
            continue
        segs = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
        total_len = float(segs.sum())
        if total_len < 6.0:
            continue
        is_marg = bool(item.get("is_marginalia", False))
        eff_ls = float(item.get("local_line_spacing", line_spacing))
        ink_band_up = max(4, int(round(eff_ls * 0.78)))
        ink_band_dn = max(2, int(round(eff_ls * 0.25)))
        n_samp = max(24, min(96, int(round(total_len / 4.0)) + 1))
        dpts = _resample_polyline_np(pts, n_points=n_samp)
        ix = np.clip(np.round(dpts[:, 0]).astype(np.int32), 0, W - 1)
        iy = np.clip(np.round(dpts[:, 1]).astype(np.int32), 0, H - 1)
        valid = (dpts[:, 0] >= 0) & (dpts[:, 0] < W) & (dpts[:, 1] >= 0) & (dpts[:, 1] < H)

        # Check region_keep_mask over the vertical glyph body sitting above the baseline:
        # require >=80% vertical glyph height inside keep_mask so horizontal cuts never leave tiny stubs.
        # Skip for marginalia/headers/folios/catchwords which intentionally sit in page margins outside keep_mask.
        if region_keep_mask is not None and not is_marg:
            km_ok = np.zeros(n_samp, dtype=bool)
            for m in range(n_samp):
                y0 = max(0, int(iy[m]) - ink_band_up)
                y1 = min(H, int(iy[m]) + 2)
                if y1 > y0 and float(region_keep_mask[y0:y1, int(ix[m])].mean()) >= min_visibility:
                    km_ok[m] = True
            valid &= km_ok

        # Check full 2D page_mask (surround + binder + finger + ui_chrome) across the vertical glyph body
        if page_mask_full is not None:
            pm_ok = np.zeros(n_samp, dtype=bool)
            for m in range(n_samp):
                y0 = max(0, int(iy[m]) - ink_band_up)
                y1 = min(H, int(iy[m]) + 2)
                if y1 > y0 and float((page_mask_full[y0:y1, int(ix[m])] > 0.45).mean()) >= min_visibility:
                    pm_ok[m] = True
            valid &= pm_ok

        # Binder holes / torn stacked edges are strict spatial exclusions
        if edge_exclude_mask is not None:
            valid &= edge_exclude_mask[iy, ix] < 0.5

        # Only split across a two-page center spine if there is an actual ink-free gutter gap there
        if spine_cx is not None and gutter_half > 0.0:
            in_gut = np.abs(dpts[:, 0] - spine_cx) < max(4.0, gutter_half * 0.85)
            if np.any(in_gut):
                gx0 = max(0, int(round(spine_cx - max(4.0, gutter_half * 0.65))))
                gx1 = min(W, int(round(spine_cx + max(4.0, gutter_half * 0.65))) + 1)
                my = int(round(float(np.median(dpts[in_gut, 1]))))
                gy0 = max(0, my - ink_band_up)
                gy1 = min(H, my + ink_band_dn)
                gutter_has_ink = (gx1 > gx0 and gy1 > gy0 and float(ink_bin[gy0:gy1, gx0:gx1].mean()) > 0.015)
                if not gutter_has_ink:
                    valid &= ~in_gut

        # Split into contiguous valid segments
        k = 0
        while k < n_samp:
            if not valid[k]:
                k += 1
                continue
            j = k
            while j < n_samp and valid[j]:
                j += 1
            if j - k >= 2:
                seg_pts = dpts[k:j]
                # Check ink presence and ink visibility retention (>=80% vs pre-mask raw ink)
                has_ink = np.zeros(len(seg_pts), dtype=bool)
                vis_mass = 0.0
                orig_mass = 0.0
                for m, (px, py) in enumerate(seg_pts):
                    x0 = max(0, int(round(px)) - 4)
                    x1 = min(W, int(round(px)) + 5)
                    y0 = max(0, int(round(py)) - ink_band_up)
                    y1 = min(H, int(round(py)) + ink_band_dn)
                    if y1 > y0 and x1 > x0:
                        if np.any(ink_bin[y0:y1, x0:x1]):
                            has_ink[m] = True
                        if alpha_ink_raw is not None:
                            orig_mass += float(alpha_ink_raw[y0:y1, x0:x1].sum())
                            vis_mass += float(alpha_ink[y0:y1, x0:x1].sum())
                ink_idx = np.nonzero(has_ink)[0]
                if ink_idx.size >= 2:
                    i0, i1 = int(ink_idx[0]), int(ink_idx[-1])
                    trimmed = seg_pts[i0 : i1 + 1]
                    seg_len = float(np.linalg.norm(trimmed[1:] - trimmed[:-1], axis=-1).sum())
                    ink_vis_ok = (orig_mass <= 1e-3) or ((vis_mass / orig_mass) >= min_visibility)
                    min_seg_len = max(10.0, 0.36 * eff_ls) if is_marg else max(12.0, 0.45 * line_spacing)
                    if seg_len >= min_seg_len and ink_vis_ok:
                        entry = dict(item)
                        entry["pts"] = trimmed.astype(np.float32)
                        entry["flat_len"] = seg_len
                        entry["flat_y"] = float(np.median(trimmed[:, 1]))
                        entry["flat_x"] = float(np.median(trimmed[:, 0]))
                        if spine_cx is not None and not (float(trimmed[:, 0].min()) < spine_cx - 8.0 and float(trimmed[:, 0].max()) > spine_cx + 8.0):
                            entry["page_side"] = "left" if float(np.median(trimmed[:, 0])) < spine_cx else "right"
                        else:
                            entry["page_side"] = "single"
                        out.append(entry)
            k = j
    return out


def _finalize_baselines(
    baselines: list[dict],
    vis_h: int,
    vis_w: int,
    page_mask_crop: np.ndarray,
    alpha_gt: np.ndarray,
    line_spacing: float,
    is_two_page_spread: bool,
    is_rtl: bool,
    num_points: int = 16,
    min_visibility: float = 0.80,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Trim warped/projected baselines to >=80% visible glyph bodies on page_mask, orient canonically, and sort."""
    if not baselines:
        return [], []
    ink_bin = alpha_gt > 0.12
    min_len = max(16.0, 0.028 * float(min(vis_h, vis_w)))
    kept: list[dict] = []
    # Sample heights along the local upward normal above the baseline (5%..85% of line_spacing)
    h_fracs = np.linspace(0.05, 0.85, 9, dtype=np.float32)

    for item in baselines:
        pts = np.asarray(item["pts"], dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] < 2:
            continue
        is_marg = bool(item.get("is_marginalia", False))
        item_min_len = max(11.0, 0.017 * float(min(vis_h, vis_w))) if is_marg else min_len
        segs = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
        total = float(segs.sum())
        if total < item_min_len:
            continue
        flat_len = float(item.get("flat_len", total))
        proj_scale = float(np.clip(total / max(flat_len, 1.0), 0.35, 1.25))
        eff_ls = float(item.get("local_line_spacing", line_spacing))
        local_ls = max(6.0, eff_ls * proj_scale)
        band_r = max(4, int(round(local_ls * 0.65)))

        n_samp = max(24, min(72, int(round(total / 4.0)) + 1))
        dpts = _resample_polyline_np(pts, n_points=n_samp).copy()

        # Local unit tangent oriented L->R (for horizontal lines) and upward normal pointing above the baseline
        tang = np.zeros_like(dpts)
        tang[1:-1] = dpts[2:] - dpts[:-2]
        tang[0] = dpts[1] - dpts[0]
        tang[-1] = dpts[-1] - dpts[-2]
        tnorm = np.linalg.norm(tang, axis=-1, keepdims=True)
        tang = tang / np.maximum(tnorm, 1e-6)
        dx_tot = float(dpts[-1, 0] - dpts[0, 0])
        dy_tot = float(dpts[-1, 1] - dpts[0, 1])
        if abs(dx_tot) >= abs(dy_tot):
            if dx_tot < 0:
                tang = -tang
            # Upward normal (ny <= 0)
            up_n = np.stack([tang[:, 1], -tang[:, 0]], axis=-1)
            flip_n = up_n[:, 1] > 0.0
            up_n[flip_n] = -up_n[flip_n]
        else:
            up_n = np.tile(np.array([[0.0, -1.0]], dtype=np.float32), (n_samp, 1))

        # Vectorized check: >=80% of the glyph height above each baseline point must be inside frame & page_mask
        offsets = h_fracs[None, :, None] * local_ls * up_n[:, None, :]  # (n_samp, K, 2)
        spts = dpts[:, None, :] + offsets
        sx_f = spts[:, :, 0]
        sy_f = spts[:, :, 1]
        in_f = (sx_f >= 0.0) & (sx_f <= vis_w - 1.0) & (sy_f >= 0.0) & (sy_f <= vis_h - 1.0)
        sx_i = np.clip(np.round(sx_f).astype(np.int32), 0, vis_w - 1)
        sy_i = np.clip(np.round(sy_f).astype(np.int32), 0, vis_h - 1)
        pm_hit = in_f & (page_mask_crop[sy_i, sx_i] > 0.45)
        body_vis_frac = pm_hit.mean(axis=1)

        # Allow baseline to sit cleanly on page or graze up to 0.16*local_ls below a tilted bottom paper edge
        # as long as >=80% of the glyph body above it is visibly on the page
        margin_bot = 0.16 * local_ls
        in_b = (
            (dpts[:, 0] >= 1.0)
            & (dpts[:, 0] <= vis_w - 2.0)
            & (dpts[:, 1] >= 1.0)
            & (dpts[:, 1] <= vis_h - 1.0 + margin_bot)
        )
        vis = in_b & (body_vis_frac >= min_visibility)

        # Gently clamp any baseline point that grazed slightly below a tilted paper edge back onto the paper
        if np.any(vis):
            ix0 = np.clip(np.round(dpts[:, 0]).astype(np.int32), 0, vis_w - 1)
            iy0 = np.clip(np.round(dpts[:, 1]).astype(np.int32), 0, vis_h - 1)
            grazed = vis & ((dpts[:, 1] > vis_h - 2.0) | (page_mask_crop[iy0, ix0] <= 0.45))
            if np.any(grazed):
                for m in np.nonzero(grazed)[0]:
                    for step in (0.04, 0.08, 0.12, 0.16, 0.20):
                        cand = dpts[m] + step * local_ls * up_n[m]
                        cx = int(np.clip(round(float(cand[0])), 0, vis_w - 1))
                        cy = int(np.clip(round(float(cand[1])), 0, vis_h - 1))
                        if 1.0 <= cand[0] <= vis_w - 2.0 and 1.0 <= cand[1] <= vis_h - 2.0 and page_mask_crop[cy, cx] > 0.5:
                            dpts[m] = cand
                            break
                dpts[:, 1] = np.clip(dpts[:, 1], 1.0, float(vis_h - 2))

        # Bridge 1-2 point micro-gaps where neighbors are visibly on the page
        for k in range(1, n_samp - 1):
            if not vis[k] and vis[k - 1] and vis[k + 1] and in_b[k] and body_vis_frac[k] >= 0.65:
                vis[k] = True

        # Extract contiguous visible pieces
        k = 0
        while k < n_samp:
            if not vis[k]:
                k += 1
                continue
            j = k
            while j < n_samp and vis[j]:
                j += 1
            if j - k >= 2:
                seg = dpts[k:j]
                seg_body_vis = float(body_vis_frac[k:j].mean())
                if seg_body_vis < min_visibility:
                    k = j
                    continue
                # Verify real foreground ink along the segment (drops lines covered by fingers/covers!)
                has_ink = np.zeros(len(seg), dtype=bool)
                for m, (px, py) in enumerate(seg):
                    x0 = max(0, int(round(px)) - band_r)
                    x1 = min(vis_w, int(round(px)) + band_r + 1)
                    y0 = max(0, int(round(py)) - band_r)
                    y1 = min(vis_h, int(round(py)) + max(4, band_r // 3) + 1)
                    if y1 > y0 and x1 > x0 and np.any(ink_bin[y0:y1, x0:x1]):
                        has_ink[m] = True
                ink_idx = np.nonzero(has_ink)[0]
                if ink_idx.size >= 2 and float(has_ink.mean()) >= 0.25:
                    trimmed = seg[int(ink_idx[0]) : int(ink_idx[-1]) + 1]
                    arc_len = float(np.linalg.norm(trimmed[1:] - trimmed[:-1], axis=-1).sum())
                    # Drop tiny degenerate slivers (e.g., < 45% of line_spacing)
                    arc_min = max(item_min_len, 0.45 * local_ls) if is_marg else max(min_len, 0.55 * local_ls)
                    if arc_len >= arc_min:
                        # Canonical ORLI intra-line orientation (L->R for horizontal, T->B for vertical)
                        dx_end = float(trimmed[-1, 0] - trimmed[0, 0])
                        dy_end = float(trimmed[-1, 1] - trimmed[0, 1])
                        if abs(dx_end) >= abs(dy_end):
                            if dx_end < 0:
                                trimmed = trimmed[::-1].copy()
                        else:
                            if dy_end < 0:
                                trimmed = trimmed[::-1].copy()
                        resampled = _resample_polyline_np(trimmed, n_points=num_points)
                        entry = dict(item)
                        entry["pts"] = resampled
                        kept.append(entry)
            k = j

    # Sort into true reading order:
    # - Two-page spread RTL (Hebrew): Right page first (top->bottom), then Left page (top->bottom)
    # - Two-page spread LTR: Left page first (top->bottom), then Right page (top->bottom)
    # - Within each page: main flow + headers/interlinear/catchwords (block_rank=0) before side marginalia (block_rank=1)
    has_interlinear = any(e.get("marginalia_kind") == "interlinear" for e in kept)
    y_bucket_step = max(line_spacing * (0.28 if has_interlinear else 0.45), 4.0)

    def _sort_key(e: dict) -> tuple[int, int, float, float]:
        if is_two_page_spread:
            side = e.get("page_side", "single")
            if is_rtl:
                page_rank = 0 if side == "right" else 1
            else:
                page_rank = 0 if side == "left" else 1
        else:
            page_rank = 0
        block_rank = int(e.get("block_rank", 0))
        fy = float(e.get("flat_y", float(np.median(e["pts"][:, 1]))))
        fx = float(e.get("flat_x", float(np.median(e["pts"][:, 0]))))
        return (page_rank, block_rank, round(fy / y_bucket_step), -fx if is_rtl else fx)

    kept.sort(key=_sort_key)

    baselines_px: list[list[list[float]]] = []
    baselines_norm: list[list[list[float]]] = []
    inv_w = 1.0 / float(max(vis_w, 1))
    inv_h = 1.0 / float(max(vis_h, 1))
    for e in kept:
        p = e["pts"]
        px_list = [[round(float(x), 2), round(float(y), 2)] for x, y in p]
        nm_list = [[float(np.clip(x * inv_w, 0.0, 1.0)), float(np.clip(y * inv_h, 0.0, 1.0))] for x, y in p]
        baselines_px.append(px_list)
        baselines_norm.append(nm_list)
    return baselines_px, baselines_norm


def _warp_curl_and_perspective(
    rng: np.random.Generator,
    R_page: np.ndarray,
    alpha_ink: np.ndarray,
    distractor: np.ndarray,
    curl_mode: str,
    page_mask: np.ndarray | None = None,
    return_warp_params: bool = False,
    allow_rot90: bool = True,
) -> tuple:
    """Apply identical 3D cylindrical gutter curl + rotation + tilt to image and targets."""
    H, W = alpha_ink.shape
    if curl_mode == "off":
        if page_mask is not None:
            res = (R_page, alpha_ink, distractor, np.ones((H, W), dtype=np.float32), page_mask)
        else:
            res = (R_page, alpha_ink, distractor, np.ones((H, W), dtype=np.float32))
        return (*res, None) if return_warp_params else res

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cy, cx = H * 0.5, W * 0.5
    u = (xx - cx) / max(W * 0.5, 1.0)
    v = (yy - cy) / max(H * 0.5, 1.0)

    if curl_mode == "mild":
        deg = float(rng.uniform(-7.0, 7.0))
        curl_amp = float(rng.uniform(4.0, 14.0))
        persp_x = float(rng.uniform(-0.04, 0.04))
        persp_y = float(rng.uniform(-0.04, 0.04))
    else:  # strong
        if allow_rot90 and rng.random() < 0.14:
            deg = float(rng.choice([-90.0, 90.0])) + float(rng.uniform(-8.0, 8.0))
        else:
            deg = float(rng.uniform(-20.0, 20.0))
        curl_amp = float(rng.uniform(14.0, 34.0))
        persp_x = float(rng.uniform(-0.10, 0.10))
        persp_y = float(rng.uniform(-0.10, 0.10))

    # 1. Perspective denominator
    denom = np.clip(1.0 + persp_x * u + persp_y * v, 0.65, 1.45)
    u_p = u / denom
    v_p = v / denom

    # 2. Cylindrical spine curl on left or right side (curves horizontal lines upward/downward!)
    gutter_side = -1.0 if rng.random() < 0.55 else 1.0
    # Distance from opposite flat side into the curling spine region
    t_gutter = np.clip((gutter_side * u_p + 0.35) / 1.35, 0.0, 1.0)
    curl_profile = t_gutter**2.2
    curl_sign = float(rng.choice([-1.0, 1.0]))
    dy_curl = curl_amp * curl_profile * (v_p * 0.65 + 0.55 * curl_sign)
    dx_curl = -gutter_side * curl_amp * 0.35 * curl_profile

    # Cylindrical gutter darkening (realistic binding shadow like 0_p1.jpg left edge!)
    gutter_shade = np.clip(1.0 - float(rng.uniform(0.18, 0.48)) * curl_profile, 0.42, 1.0).astype(np.float32)

    # 3. Rotation around center
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    sx = cx + (u_p * W * 0.5 + dx_curl) * ca - (v_p * H * 0.5 + dy_curl) * sa
    sy = cy + (u_p * W * 0.5 + dx_curl) * sa + (v_p * H * 0.5 + dy_curl) * ca

    R_out = np.stack(
        [map_coordinates(R_page[:, :, c], [sy, sx], order=1, mode="nearest") for c in range(3)],
        axis=-1,
    )
    a_out = map_coordinates(alpha_ink, [sy, sx], order=1, mode="constant", cval=0.0)
    d_out = map_coordinates(distractor, [sy, sx], order=1, mode="nearest")
    wparams = {
        "deg": deg,
        "curl_amp": curl_amp,
        "persp_x": persp_x,
        "persp_y": persp_y,
        "gutter_side": gutter_side,
        "curl_sign": curl_sign,
    }
    if page_mask is not None:
        pm_out = map_coordinates(page_mask, [sy, sx], order=1, mode="nearest")
        res = (R_out, np.clip(a_out, 0.0, 1.0), np.clip(d_out, 0.0, 1.0), gutter_shade, np.clip(pm_out, 0.0, 1.0))
    else:
        res = (R_out, np.clip(a_out, 0.0, 1.0), np.clip(d_out, 0.0, 1.0), gutter_shade)
    return (*res, wparams) if return_warp_params else res


def _apply_illumination_and_camera(
    rng: np.random.Generator,
    R_lin: np.ndarray,
    gutter_shade: np.ndarray,
    degrade: str,
    low_contrast: bool = False,
    stroke_scale: str = "fine",
    hard_shadows: bool = False,
) -> Image.Image:
    """Apply lighting gradients, cast shadows, optical blur, sensor noise, and JPEG."""
    H, W, _ = R_lin.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx - W * 0.5) / max(W * 0.5, 1.0)
    v = (yy - H * 0.5) / max(H * 0.5, 1.0)

    if degrade in ("off", "clean_digital"):
        srgb = np.power(np.clip(R_lin * gutter_shade[:, :, None], 0.0, 1.0), 1.0 / 2.2)
        pil_img = Image.fromarray(np.clip(srgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        if degrade == "clean_digital" and rng.random() < 0.65:
            # Subtle high-quality mobile screenshot JPEG/PNG compression
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=int(rng.integers(85, 96)))
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return pil_img

    if degrade == "crisp_scan":
        # Flatbed scanner / crisp downscaled archival scan: ZERO optical blur, ZERO chromatic aberration,
        # optional monochrome desaturation and subtle sharpening (fixes wild_04, wild_09, wild_18, wild_23!)
        temp = float(rng.uniform(-0.25, 0.25))
        wb = np.array([1.0 - 0.06 * temp, 1.0, 1.0 + 0.06 * temp], dtype=np.float32)
        exposure = float(rng.uniform(0.88, 1.12))
        ang = float(rng.uniform(0, 2 * math.pi))
        grad_strength = float(rng.uniform(0.0, 0.09))
        light = 1.0 + grad_strength * (u * math.cos(ang) + v * math.sin(ang))
        img_lin = np.clip(R_lin * (exposure * light * gutter_shade)[:, :, None] * wb[None, None, :], 0.0, 1.0)
        srgb = np.power(img_lin, 1.0 / 2.2)
        if rng.random() < 0.38:
            # Monochrome / grayscale flatbed scan
            lum = (0.299 * srgb[:, :, 0] + 0.587 * srgb[:, :, 1] + 0.114 * srgb[:, :, 2])[:, :, None]
            srgb = np.repeat(lum, 3, axis=2)
        noise_std = float(rng.uniform(0.001, 0.007))
        srgb = np.clip(srgb + rng.standard_normal(srgb.shape).astype(np.float32) * noise_std, 0.0, 1.0)
        pil_img = Image.fromarray((srgb * 255.0).round().astype(np.uint8), mode="RGB")
        if rng.random() < 0.45:
            # Mimic LANCZOS downscale / scanner edge crisping
            pil_img = pil_img.filter(
                ImageFilter.UnsharpMask(radius=1.0, percent=int(rng.integers(35, 90)), threshold=2)
            )
        if rng.random() < 0.55:
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=int(rng.integers(82, 96)))
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return pil_img

    # 1. Warm/cool white balance tint (Planckian-like RGB multiplier)
    temp = float(rng.uniform(-1.0, 1.0))  # -1 = warm tungsten (0_p1.jpg), +1 = cool daylight
    wb = np.array([1.0 - 0.14 * temp, 1.0 - 0.02 * abs(temp), 1.0 + 0.16 * temp], dtype=np.float32)
    if degrade == "heavy":
        exp_lo = 0.64 if low_contrast else 0.54
        exposure = float(rng.uniform(exp_lo, 1.15))
    else:
        exp_lo = 0.76 if low_contrast else 0.70
        exposure = float(rng.uniform(exp_lo, 1.16))

    # 2. Smooth directional lighting falloff
    ang = float(rng.uniform(0, 2 * math.pi))
    if hard_shadows:
        grad_strength = float(rng.uniform(0.22, 0.44) if degrade == "heavy" else rng.uniform(0.14, 0.32))
    else:
        grad_strength = float(rng.uniform(0.16, 0.34) if degrade == "heavy" else rng.uniform(0.08, 0.22))
    light = np.clip(1.0 + grad_strength * (u * math.cos(ang) + v * math.sin(ang)), 0.38, 1.45)

    # 3. Soft-penumbra cast shadow (phone / hand shadow across part of the page)
    shadow_prob = (0.85 if degrade == "heavy" else 0.68) if hard_shadows else (0.70 if degrade == "heavy" else 0.38)
    if rng.random() < shadow_prob:
        if hard_shadows and rng.random() < 0.30:
            # Curved corner/phone-hand cast shadow
            scx = float(rng.choice([-1.15, 1.15]) * rng.uniform(0.75, 1.20))
            scy = float(rng.choice([-1.15, 1.15]) * rng.uniform(0.75, 1.20))
            srad = float(rng.uniform(0.95, 1.65))
            signed = srad - np.hypot(u - scx, v - scy)
        else:
            sa = float(rng.uniform(0, 2 * math.pi))
            off = float(rng.uniform(-0.4, 0.5))
            signed = u * math.cos(sa) + v * math.sin(sa) - off
        penumbra = float(rng.uniform(0.09, 0.32) if hard_shadows else rng.uniform(0.12, 0.35))
        if hard_shadows:
            max_drop = 0.42 if low_contrast else 0.58
            min_drop = 0.28 if degrade == "heavy" else 0.20
            hi_drop = max_drop if degrade == "heavy" else min(max_drop, 0.46)
            shadow_drop = float(rng.uniform(min_drop, max(min_drop + 0.04, hi_drop)))
        else:
            max_drop = 0.36 if low_contrast else 0.52
            shadow_drop = float(rng.uniform(0.24, max_drop) if degrade == "heavy" else rng.uniform(0.14, 0.30))
        s_mask = 1.0 / (1.0 + np.exp(-signed / penumbra))
        light *= 1.0 - shadow_drop * s_mask

    img_lin = np.clip(R_lin * (exposure * light * gutter_shade)[:, :, None] * wb[None, None, :], 0.0, 1.0)

    # 4. Camera defocus / slight blur (INPUT ONLY!) — scale-aware so micro/fine letters stay genuinely legible
    if stroke_scale == "micro":
        blur_sigma = float(rng.uniform(0.14, 0.30) if degrade == "heavy" else rng.uniform(0.08, 0.24))
    elif stroke_scale == "fine" or low_contrast:
        blur_sigma = float(rng.uniform(0.26, 0.48) if degrade == "heavy" else rng.uniform(0.16, 0.36))
    else:
        blur_sigma = float(rng.uniform(0.32, 0.62) if degrade == "heavy" else rng.uniform(0.18, 0.44))
    for c in range(3):
        img_lin[:, :, c] = gaussian_filter(img_lin[:, :, c], sigma=blur_sigma)

    # 5. Subtle lateral chromatic aberration (capped for small text so edges don't smear into unreadable ghosts)
    if stroke_scale == "micro":
        ca = float(rng.uniform(0.06, 0.16))
    elif stroke_scale == "fine":
        ca = float(rng.uniform(0.14, 0.28) if degrade == "heavy" else rng.uniform(0.08, 0.20))
    else:
        ca = float(rng.uniform(0.20, 0.40) if degrade == "heavy" else rng.uniform(0.12, 0.28))
    if rng.random() < (0.35 if stroke_scale == "micro" else 0.55):
        img_lin[:, :, 0] = map_coordinates(img_lin[:, :, 0], [yy, xx + ca], order=1, mode="nearest")
        img_lin[:, :, 2] = map_coordinates(img_lin[:, :, 2], [yy, xx - ca], order=1, mode="nearest")

    # 6. Gamma encode to sRGB + Poisson-Gaussian sensor noise
    srgb = np.power(np.clip(img_lin, 0.0, 1.0), 1.0 / 2.2)
    if low_contrast or stroke_scale == "micro":
        noise_std = float(rng.uniform(0.008, 0.015) if degrade == "heavy" else rng.uniform(0.005, 0.011))
    else:
        noise_std = float(rng.uniform(0.012, 0.022) if degrade == "heavy" else rng.uniform(0.007, 0.014))
    # Stronger relative noise in darker shadows
    noise = rng.standard_normal(srgb.shape).astype(np.float32) * noise_std * (1.20 - 0.40 * srgb)
    srgb = np.clip(srgb + noise, 0.0, 1.0)
    pil_img = Image.fromarray((srgb * 255.0).round().astype(np.uint8), mode="RGB")

    # 7. Real JPEG compression round-trip (keep higher quality on micro/fine so tiny letters don't turn to mush)
    if stroke_scale == "micro":
        q = int(rng.integers(82, 95))
    elif stroke_scale == "fine":
        q = int(rng.integers(74, 88) if degrade == "heavy" else rng.integers(80, 95))
    else:
        q = int(rng.integers(64, 82) if degrade == "heavy" else rng.integers(76, 94))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _compute_skeleton_heatmap(alpha_gt: np.ndarray, sigma: float = 0.85) -> np.ndarray:
    """Compute Gaussian-softened Lee centerline heatmap aligned with warped alpha_gt.

    Uses hysteresis thresholding (core > 0.30 propagated through connected stroke body > 0.14)
    so thin tapered strokes stay topologically continuous instead of fracturing into dots.
    """
    high = alpha_gt > 0.30
    if not np.any(high):
        high = alpha_gt > 0.20
    if not np.any(high):
        return np.zeros_like(alpha_gt, dtype=np.float32)
    low = alpha_gt > 0.14
    mask = binary_propagation(high, mask=low)
    skel = skeletonize(mask, method="lee")
    if not np.any(skel):
        return np.zeros_like(alpha_gt, dtype=np.float32)
    dist = distance_transform_edt(~skel).astype(np.float32)
    heat = np.exp(-0.5 * (dist / sigma) ** 2)
    heat[dist > 3.2] = 0.0
    return heat.astype(np.float32)


def _apply_center_spread_spine(
    rng: np.random.Generator,
    R_page: np.ndarray,
    alpha_ink: np.ndarray,
    distractor: np.ndarray,
    pad: int,
    return_gutter_info: bool = False,
    R_base: np.ndarray | None = None,
) -> tuple:
    """Draw a vertical center spine/gutter fold or twin-wire spiral coil for a two-page open spread (wild_15, wild_30)."""
    H, W, _ = R_page.shape
    vis_h = max(64, H - 2 * pad)
    cx = int(round(W * 0.5 + float(rng.uniform(-16.0, 16.0))))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    gutter_half = float(rng.uniform(12.0, 22.0))
    in_gutter = np.abs(xx - cx) < gutter_half

    # Soft V-shaped book-spine shadow across center
    spine_w = float(rng.uniform(18.0, 42.0))
    spine_drop = float(rng.uniform(0.18, 0.36))
    spine_shade = 1.0 - spine_drop * np.exp(-((xx - cx) ** 2) / (2.0 * (spine_w * 0.45) ** 2))

    # Crisp dark crease line down the center
    crease = np.exp(-((xx - cx) ** 2) / 3.2)

    # 58% chance: vertical twin-wire spiral coil down the center spine (wild_30!)
    has_spiral = bool(rng.random() < 0.58)

    if R_base is not None:
        # Baseline-GT-consistent mode: visual ink (R_page) and GT (alpha_ink + baselines) MUST agree.
        # Always clear a clean center gutter on two-page spreads (both spiral-bound and folded-crease
        # notebooks) so lines never bridge across the spine and RTL/LTR page reading order stays
        # 100% consistent without a 60/40 split-vs-unsplit label contradiction.
        if not has_spiral:
            _ = rng.random()
        # Holes extend up to 17 + 5.2 px from the spine. Leave blank
        # paper beyond the punches even after the soft edge transition.
        eff_half = max(gutter_half, 27.0 if has_spiral else 20.0)
        gut_soft = np.clip((eff_half + 1.5 - np.abs(xx - cx)) / 2.5, 0.0, 1.0).astype(np.float32)
        R_page = R_page * (1.0 - gut_soft[:, :, None]) + R_base * gut_soft[:, :, None]
        alpha_ink = alpha_ink * (np.abs(xx - cx) >= eff_half).astype(np.float32)
        gutter_half = eff_half
    else:
        alpha_ink = alpha_ink * (~in_gutter).astype(np.float32)

    R_page = R_page * spine_shade[:, :, None]
    R_page = R_page * (1.0 - 0.38 * crease[:, :, None])
    distractor = np.maximum(distractor, (crease > 0.22).astype(np.float32))

    if has_spiral:
        img = Image.fromarray(np.clip(np.power(np.clip(R_page, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        dmask = Image.new("L", (W, H), 0)
        ddraw = ImageDraw.Draw(dmask)
        pitch = float(rng.uniform(16.0, 26.0))
        hr = float(rng.uniform(3.2, 5.2))
        hole_off = float(rng.uniform(11.0, 17.0))
        y = float(pad + rng.uniform(6.0, pitch))
        while y < pad + vis_h - 6:
            # Punched holes on both sides of the spine
            for hx in (cx - hole_off, cx + hole_off):
                draw.ellipse((hx - hr, y - hr, hx + hr, y + hr), fill=(36, 36, 38), outline=(92, 90, 86), width=1)
                ddraw.ellipse((hx - hr - 2, y - hr - 2, hx + hr + 2, y + hr + 2), fill=255)
            # Twin dark metallic wire loops bridging the two pages
            for dy_w in (-2.0, 2.0):
                pts = [(cx - hole_off, y + dy_w), (cx, y + dy_w - 2.0), (cx + hole_off, y + dy_w)]
                draw.line(pts, fill=(28, 30, 34), width=2)
                draw.line([(cx - hole_off * 0.6, y + dy_w - 1.0), (cx + hole_off * 0.6, y + dy_w - 1.0)], fill=(125, 130, 138), width=1)
                ddraw.line(pts, fill=255, width=5)
            y += pitch
        R_page = np.power(np.asarray(img, dtype=np.float32) / 255.0, 2.2)
        d_arr = np.asarray(dmask, dtype=np.float32) / 255.0
        distractor = np.maximum(distractor, d_arr)
        alpha_ink = alpha_ink * (1.0 - (d_arr > 0.2).astype(np.float32))

    if return_gutter_info:
        if gutter_half <= 0.0:
            return R_page, alpha_ink, distractor, None, 0.0
        return R_page, alpha_ink, distractor, float(cx), float(gutter_half)
    return R_page, alpha_ink, distractor


def _filter_lines_and_region(
    rng: np.random.Generator,
    line_ys: list[float],
    vis_h: int,
    vis_w: int,
    pad: int,
    page_box: tuple[float, float, float, float] | None,
    composition: str,
    tight_edge: bool = False,
    line_spacing: float = 0.0,
    clean_lines: bool = False,
) -> tuple[list[float], np.ndarray | None, str]:
    """Select active writing lines + optional spatial ink keep-mask for full-page compositions.

    Returns (active_line_ys, region_keep_mask_or_None, fill_mode_label).
    """
    H = vis_h + 2 * pad
    W = vis_w + 2 * pad
    top_m, bot_m, left_m, right_m = page_box if page_box is not None else (0.04, 0.04, 0.04, 0.04)
    # Fix #1: allow edge-hugging handwriting (4-15px from paper edges/covers/fingers) so surround
    # suppression snaps crisply at the physical paper-edge drop shadow instead of bleeding inward.
    inner_m = float(rng.uniform(0.003, 0.014)) if (tight_edge and rng.random() < 0.62) else 0.03
    y_min = pad + vis_h * (top_m + inner_m)
    y_max = pad + vis_h * (1.0 - bot_m - inner_m)
    x_min = pad + vis_w * (left_m + inner_m)
    x_max = pad + vis_w * (1.0 - right_m - inner_m)
    in_page_ys = [y for y in line_ys if y_min <= y <= y_max]
    if not in_page_ys:
        in_page_ys = line_ys

    # When generating clean baseline GTs, decide baseline placement BEFORE drawing so lines have
    # real ascender/descender & paper-tilt clearance and don't get sliced by top/bottom paper borders.
    if clean_lines and line_spacing > 0.0:
        tilt_pad_top = 0.026 * vis_w if top_m > 1e-4 else 0.0
        tilt_pad_bot = 0.026 * vis_w if bot_m > 1e-4 else 0.0
        y_min_safe = max(y_min, pad + vis_h * top_m + 0.88 * line_spacing + tilt_pad_top)
        y_max_safe = min(y_max, pad + vis_h * (1.0 - bot_m) - 0.36 * line_spacing - tilt_pad_bot)
        safe_ys = [y for y in in_page_ys if y_min_safe <= y <= y_max_safe]
        if len(safe_ys) < 2:
            y_min_safe = max(y_min, pad + vis_h * top_m + 0.65 * line_spacing)
            y_max_safe = min(y_max, pad + vis_h * (1.0 - bot_m) - 0.25 * line_spacing)
            safe_ys = [y for y in in_page_ys if y_min_safe <= y <= y_max_safe]
        if len(safe_ys) >= 2:
            in_page_ys = safe_ys

    if composition == "layout":
        fill_mode = "full"
    elif composition == "sparse_partial":
        fill_mode = str(rng.choice(["upper_block", "lower_block", "scattered_sparse", "side_column"], p=[0.36, 0.24, 0.26, 0.14]))
    elif composition == "page_on_surround":
        fill_mode = str(rng.choice(["full", "upper_block", "scattered_sparse", "lower_block"], p=[0.38, 0.34, 0.16, 0.12]))
    elif composition == "two_page_spread":
        fill_mode = str(rng.choice(["full", "asymmetric_spread", "upper_block"], p=[0.50, 0.32, 0.18]))
    elif composition == "digital_screen":
        fill_mode = str(rng.choice(["full", "upper_block", "scattered_sparse"], p=[0.45, 0.35, 0.20]))
    else:
        fill_mode = str(rng.choice(["full", "upper_block"], p=[0.80, 0.20]))

    keep_mask = np.zeros((H, W), dtype=np.float32)
    if clean_lines and line_spacing > 0.0 and in_page_ys:
        km_y0 = int(max(0, round(min(in_page_ys) - 1.15 * line_spacing)))
        km_y1 = int(min(H, round(max(in_page_ys) + 0.45 * line_spacing)))
    else:
        km_y0 = int(max(0, y_min - 8))
        km_y1 = int(min(H, y_max + 8))
    keep_mask[km_y0:km_y1, int(max(0, x_min)) : int(min(W, x_max))] = 1.0

    n = len(in_page_ys)
    if fill_mode == "upper_block" and n >= 3:
        cut = max(2, int(round(n * float(rng.uniform(0.32, 0.68)))))
        active_ys = in_page_ys[:cut]
    elif fill_mode == "lower_block" and n >= 3:
        cut = min(n - 2, max(1, int(round(n * float(rng.uniform(0.30, 0.62))))))
        active_ys = in_page_ys[cut:]
    elif fill_mode == "scattered_sparse" and n >= 3:
        k = int(rng.integers(2, min(7, n + 1)))
        idxs = sorted(rng.choice(n, size=k, replace=False).tolist())
        active_ys = [in_page_ys[i] for i in idxs]
        # Narrow the horizontal span on some lines so 75-92% of the page stays genuinely blank (wild_07!)
        if rng.random() < 0.70:
            span_w = (x_max - x_min) * float(rng.uniform(0.38, 0.72))
            sx0 = float(rng.uniform(x_min, max(x_min + 1.0, x_max - span_w)))
            keep_mask[:] = 0.0
            keep_mask[km_y0:km_y1, int(max(0, sx0)) : int(min(W, sx0 + span_w))] = 1.0
    elif fill_mode == "side_column" and n >= 2:
        active_ys = in_page_ys
        mid_x = int(round((x_min + x_max) * float(rng.uniform(0.42, 0.58))))
        if rng.random() < 0.5:
            keep_mask[:, mid_x:] = 0.0
        else:
            keep_mask[:, :mid_x] = 0.0
    elif fill_mode == "asymmetric_spread" and n >= 3:
        # One half of the open spread is dense, the other half is sparse/mostly blank (wild_15!)
        active_ys = in_page_ys
        mid_x = int(round(W * 0.5))
        cut_y = int(round(y_min + (y_max - y_min) * float(rng.uniform(0.55, 0.80))))
        if clean_lines and line_spacing > 0.0 and len(in_page_ys) >= 2:
            # Snap cut_y cleanly just below line k_cut-1's baseline (its tiny descenders <20% are cleanly erased)
            # leaving ~0.95*line_spacing of full clearance above line k_cut's ascenders even with baseline wave.
            k_cut = int(np.searchsorted(in_page_ys, cut_y))
            k_cut = max(1, min(len(in_page_ys) - 1, k_cut))
            cut_y = int(round(in_page_ys[k_cut - 1] + 0.05 * (in_page_ys[k_cut] - in_page_ys[k_cut - 1])))
        if rng.random() < 0.5:
            keep_mask[:cut_y, :mid_x] = 0.0
        else:
            keep_mask[:cut_y, mid_x:] = 0.0
    else:
        active_ys = in_page_ys

    return active_ys, keep_mask, fill_mode


def _filter_htr_lines_flat(
    raw_htr_lines: list[dict],
    region_keep_mask: np.ndarray | None,
    alpha_ink: np.ndarray,
    *,
    edge_exclude_mask: np.ndarray | None = None,
    alpha_ink_raw: np.ndarray | None = None,
    page_mask_full: np.ndarray | None = None,
    min_ink_retention: float = 0.985,
) -> list[dict]:
    """Strictly drop any HTR line that is clipped or occluded by page bounds, masks, or binder holes."""
    if not raw_htr_lines:
        return []
    H, W = alpha_ink.shape
    kept: list[dict] = []
    for item in raw_htr_lines:
        all_pts = np.concatenate([item["top_pts"], item["base_pts"], item["bot_pts"]], axis=0)
        x0 = int(math.floor(float(all_pts[:, 0].min())))
        x1 = int(math.ceil(float(all_pts[:, 0].max())))
        y0 = int(math.floor(float(all_pts[:, 1].min())))
        y1 = int(math.ceil(float(all_pts[:, 1].max())))
        if x0 < 2 or y0 < 2 or x1 >= W - 2 or y1 >= H - 2 or x1 <= x0 + 6 or y1 <= y0 + 4:
            continue
        if region_keep_mask is not None:
            if float(region_keep_mask[y0 : y1 + 1, x0 : x1 + 1].min()) < 0.99:
                continue
        if page_mask_full is not None:
            if float(page_mask_full[y0 : y1 + 1, x0 : x1 + 1].min()) < 0.95:
                continue
        if edge_exclude_mask is not None:
            if float(edge_exclude_mask[y0 : y1 + 1, x0 : x1 + 1].max()) > 0.05:
                continue
        if alpha_ink_raw is not None:
            orig_m = float(alpha_ink_raw[y0 : y1 + 1, x0 : x1 + 1].sum())
            vis_m = float(alpha_ink[y0 : y1 + 1, x0 : x1 + 1].sum())
            if orig_m < 25.0 or (vis_m / max(orig_m, 1e-5)) < min_ink_retention:
                continue
        else:
            if float(alpha_ink[y0 : y1 + 1, x0 : x1 + 1].sum()) < 25.0:
                continue
        kept.append(item)
    return kept


def _finalize_htr_lines(
    warped_htr_lines: list[dict],
    vis_h: int,
    vis_w: int,
    page_mask_crop: np.ndarray,
    alpha_gt: np.ndarray,
    margin_px: float = 4.0,
) -> list[dict]:
    """Verify warped HTR lines are 100% inside the visible front page with ink at both ends."""
    if not warped_htr_lines:
        return []
    out: list[dict] = []
    for item in warped_htr_lines:
        top_pts = np.asarray(item["top_pts"], dtype=np.float32)
        base_pts = np.asarray(item["base_pts"], dtype=np.float32)
        bot_pts = np.asarray(item["bot_pts"], dtype=np.float32)
        end_pts = np.asarray(item["end_pts"], dtype=np.float32)
        all_pts = np.concatenate([top_pts, base_pts, bot_pts, end_pts], axis=0)
        if not np.all(np.isfinite(all_pts)):
            continue
        if (
            float(all_pts[:, 0].min()) < margin_px
            or float(all_pts[:, 0].max()) > float(vis_w - 1) - margin_px
            or float(all_pts[:, 1].min()) < margin_px
            or float(all_pts[:, 1].max()) > float(vis_h - 1) - margin_px
        ):
            continue
        ix = np.clip(np.round(all_pts[:, 0]).astype(np.int32), 0, vis_w - 1)
        iy = np.clip(np.round(all_pts[:, 1]).astype(np.int32), 0, vis_h - 1)
        if float(page_mask_crop[iy, ix].min()) < 0.85:
            continue

        # Verify foreground ink exists at BOTH ends of the line (last logical word on left, first on right)
        r_chk = max(6, int(round(float(item.get("font_px", 24)) * 0.45)))
        ends_ok = True
        for ex, ey in end_pts:
            exi, eyi = int(round(float(ex))), int(round(float(ey)))
            patch_a = alpha_gt[
                max(0, eyi - r_chk) : min(vis_h, eyi + r_chk + 1),
                max(0, exi - r_chk) : min(vis_w, exi + r_chk + 1),
            ]
            if patch_a.size == 0 or float(patch_a.max()) < 0.15:
                ends_ok = False
                break
        if not ends_ok:
            continue

        dx = float(base_pts[-1, 0] - base_pts[0, 0])
        dy = float(base_pts[-1, 1] - base_pts[0, 1])
        # Reject accidentally inverted or near-vertical lines (must stay upright L->R horizontal)
        if dx <= 12.0 or abs(dy) > dx * 0.55:
            continue
        angle_deg = math.degrees(math.atan2(dy, dx))
        poly = np.concatenate([top_pts, bot_pts[::-1]], axis=0)
        bx0 = float(poly[:, 0].min())
        by0 = float(poly[:, 1].min())
        bx1 = float(poly[:, 0].max())
        by1 = float(poly[:, 1].max())
        out.append(
            {
                "text": str(item["text"]),
                "text_source": str(item.get("text_source", "")),
                "baseline_px": [[round(float(x), 2), round(float(y), 2)] for x, y in base_pts],
                "top_px": [[round(float(x), 2), round(float(y), 2)] for x, y in top_pts],
                "bot_px": [[round(float(x), 2), round(float(y), 2)] for x, y in bot_pts],
                "polygon_px": [[round(float(x), 2), round(float(y), 2)] for x, y in poly],
                "bbox_px": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                "angle_deg": round(float(angle_deg), 2),
                "font_px": int(item.get("font_px", 0)),
                "line_spacing_px": round(float(item.get("line_spacing_px", 0.0)), 1),
                **({"mixed_token": item["mixed_token"]} if "mixed_token" in item else {}),
                **({"disfluency": item["disfluency"]} if "disfluency" in item else {}),
                **({"glyph_points": item["glyph_points"]} if "glyph_points" in item else {}),
                **({"artifact": item["artifact"]} if "artifact" in item else {}),
                **({"second_baseline": item["second_baseline"]} if "second_baseline" in item else {}),
                "_sort_y": float(np.median(base_pts[:, 1])),
            }
        )

    out.sort(key=lambda d: d["_sort_y"])
    for d in out:
        d.pop("_sort_y", None)
    return out


def _render_scene(
    cfg: SynthConfig,
    rng: np.random.Generator,
    vis_h: int,
    vis_w: int,
    composition_resolved: str = "patch",
    htr_spec: dict | None = None,
) -> dict:
    """Core scene renderer supporting both classic single-patch mode and full-page compositions."""
    is_full_page = composition_resolved != "patch"
    pad = max(64, min(vis_h, vis_w) // 5) if not is_full_page else 64
    H = vis_h + 2 * pad
    W = vis_w + 2 * pad

    # Resolve 'auto' / 'mixed' choices according to the Option A text-vs-media training distribution
    if composition_resolved == "digital_screen" and cfg.domain == "mixed":
        domain_resolved = "pure_negative" if rng.random() < 0.08 else "digital_notes"
    elif cfg.domain == "mixed":
        use_exotic = cfg.exotic_split != "off" and bool(_exotic_font_catalog(cfg.exotic_split))
        if use_exotic:
            domain_resolved = str(
                rng.choice(
                    ["hebrew_hand", "hebrew_all", "multiscript", "math_notes", "exotic_scripts", "casia_online", "asemic", "digital_notes", "pure_negative"],
                    p=[0.28, 0.12, 0.11, 0.08, 0.04, 0.09, 0.09, 0.08, 0.11] if is_full_page else [0.27, 0.12, 0.11, 0.08, 0.04, 0.09, 0.09, 0.08, 0.12],
                )
            )
        else:
            domain_resolved = str(
                rng.choice(
                    ["hebrew_hand", "hebrew_all", "multiscript", "math_notes", "casia_online", "asemic", "digital_notes", "pure_negative"],
                    p=[0.29, 0.12, 0.13, 0.08, 0.10, 0.09, 0.08, 0.11] if is_full_page else [0.28, 0.12, 0.13, 0.08, 0.10, 0.09, 0.08, 0.12],
                )
            )
    else:
        domain_resolved = cfg.domain

    is_digital = (domain_resolved == "digital_notes") or (composition_resolved == "digital_screen")

    if cfg.pen == "auto":
        if is_digital:
            pen_resolved = "stylus"
        else:
            pen_resolved = str(
                rng.choice(
                    ["ballpoint", "gel", "fountain", "graphite", "faint_pencil"],
                    p=[0.40, 0.20, 0.15, 0.15, 0.10],
                )
            )
            if cfg.bleed == "heavy" and pen_resolved == "faint_pencil":
                pen_resolved = "ballpoint"
    else:
        pen_resolved = cfg.pen

    if cfg.ruling == "auto":
        if is_digital:
            ruling_resolved = str(rng.choice(["blank", "grid", "ruled"], p=[0.62, 0.22, 0.16]))
        elif domain_resolved == "math_notes":
            ruling_resolved = str(
                rng.choice(
                    ["blank", "grid", "dense_grid", "ruled", "ruled_hard"],
                    p=[0.32, 0.24, 0.14, 0.20, 0.10],
                )
            )
        elif composition_resolved == "sparse_partial":
            ruling_resolved = str(
                rng.choice(
                    ["blank", "ruled", "shaded_bands", "dense_grid", "index_card", "ruled_hard", "printed_table"],
                    p=[0.30, 0.22, 0.14, 0.12, 0.08, 0.08, 0.06],
                )
            )
        else:
            ruling_resolved = str(
                rng.choice(
                    ["ruled", "ruled_hard", "ruled_hanging", "grid", "dense_grid", "printed_table", "shaded_bands", "index_card", "dots", "blank"],
                    p=[0.18, 0.14, 0.12, 0.08, 0.14, 0.11, 0.07, 0.06, 0.04, 0.06],
                )
            )
    else:
        ruling_resolved = cfg.ruling

    if cfg.stroke_scale == "auto":
        if domain_resolved == "math_notes":
            # 2D math has 0.62x subscripts/superscripts & 0.78x fractions; avoid unreadable micro scale
            scale_probs = [0.0, 0.42, 0.44, 0.14]
        elif composition_resolved == "two_page_spread":
            scale_probs = [0.36, 0.38, 0.20, 0.06]
        elif composition_resolved == "full_dense":
            scale_probs = [0.26, 0.36, 0.22, 0.16]
        elif ruling_resolved == "printed_table":
            scale_probs = [0.38, 0.34, 0.20, 0.08]
        else:
            scale_probs = [0.16, 0.34, 0.30, 0.20]
        scale_resolved = str(rng.choice(["micro", "fine", "medium", "thick"], p=scale_probs))
    else:
        scale_resolved = cfg.stroke_scale

    if cfg.bleed == "auto":
        bleed_resolved = "off" if is_digital else str(rng.choice(["off", "light", "strong"], p=[0.42, 0.34, 0.24]))
    else:
        bleed_resolved = cfg.bleed

    if cfg.degrade == "auto":
        if is_digital:
            degrade_resolved = "clean_digital"
        elif scale_resolved == "micro":
            # Never pair micro text with heavy camera blur/JPEG — keep micro scenes readable (like wild_04/09/14/18)
            degrade_resolved = str(rng.choice(["crisp_scan", "off", "mild"], p=[0.46, 0.08, 0.46]))
        else:
            degrade_resolved = str(rng.choice(["crisp_scan", "off", "mild", "heavy"], p=[0.30, 0.05, 0.40, 0.25]))
    else:
        degrade_resolved = cfg.degrade

    if cfg.curl == "auto":
        if is_digital:
            curl_resolved = "off"
        elif degrade_resolved == "crisp_scan":
            # Flatbed scans are mostly flat (skipping bilinear curl warp preserves razor-sharp 1px edges!)
            curl_resolved = str(rng.choice(["off", "mild", "strong"], p=[0.70, 0.24, 0.06]))
        else:
            curl_resolved = str(rng.choice(["off", "mild", "strong"], p=[0.18, 0.50, 0.32]))
    else:
        curl_resolved = cfg.curl

    if cfg.clutter == "auto":
        if is_digital:
            clutter_resolved = str(rng.choice(["ui_chrome", "printed_furniture", "off"], p=[0.74, 0.18, 0.08]))
        elif composition_resolved == "page_on_surround":
            clutter_resolved = str(
                rng.choice(["woven_fabric", "floral_desk", "stationery_cover", "all_clutter"], p=[0.48, 0.18, 0.18, 0.16])
            )
        else:
            clutter_resolved = str(
                rng.choice(
                    [
                        "off",
                        "floral_desk",
                        "stationery_cover",
                        "woven_fabric",
                        "binder_stacked",
                        "printed_furniture",
                        "stains_creases",
                        "finger_shadow",
                        "all_clutter",
                    ],
                    p=[0.10, 0.12, 0.10, 0.15, 0.14, 0.15, 0.07, 0.06, 0.11],
                )
            )
    else:
        clutter_resolved = cfg.clutter

    ann_resolved = (
        str(rng.choice(["off", "on"], p=[0.25, 0.75] if is_digital else [0.45, 0.55]))
        if cfg.annotations == "auto"
        else cfg.annotations
    )

    # Determine full-page surround box (top_m, bot_m, left_m, right_m) before laying out text
    if cfg.page_3d == "auto":
        if is_digital or clutter_resolved == "ui_chrome" or degrade_resolved == "crisp_scan":
            page_3d_resolved = "off"
        else:
            p_3d = 0.20 if domain_resolved == "pure_negative" else 0.28
            page_3d_resolved = "random" if rng.random() < p_3d else "off"
    else:
        page_3d_resolved = cfg.page_3d
    use_page_3d = (page_3d_resolved != "off") and (not is_digital) and (clutter_resolved != "ui_chrome")
    page_box: tuple[float, float, float, float] | None = None
    force_surround = False
    if cfg.allow_surround and is_full_page and not is_digital and not use_page_3d:
        if composition_resolved == "page_on_surround":
            force_surround = True
            if domain_resolved == "pure_negative" and rng.random() < 0.35:
                # 100% pure surround canvas (e.g. pure tufted beige carpet / floral / woven cloth)
                page_box = (0.55, 0.55, 0.55, 0.55)
            else:
                box_kind = str(rng.choice(["heavy_top", "four_sides", "heavy_side", "heavy_bottom"], p=[0.40, 0.26, 0.18, 0.16]))
                if box_kind == "heavy_top":
                    page_box = (float(rng.uniform(0.24, 0.44)), float(rng.uniform(0.02, 0.12)), float(rng.uniform(0.03, 0.14)), float(rng.uniform(0.03, 0.14)))
                elif box_kind == "four_sides":
                    page_box = (float(rng.uniform(0.14, 0.28)), float(rng.uniform(0.12, 0.24)), float(rng.uniform(0.08, 0.22)), float(rng.uniform(0.08, 0.22)))
                elif box_kind == "heavy_side":
                    if rng.random() < 0.5:
                        page_box = (float(rng.uniform(0.03, 0.12)), float(rng.uniform(0.03, 0.12)), float(rng.uniform(0.24, 0.42)), float(rng.uniform(0.02, 0.10)))
                    else:
                        page_box = (float(rng.uniform(0.03, 0.12)), float(rng.uniform(0.03, 0.12)), float(rng.uniform(0.02, 0.10)), float(rng.uniform(0.24, 0.42)))
                else:
                    page_box = (float(rng.uniform(0.02, 0.12)), float(rng.uniform(0.24, 0.44)), float(rng.uniform(0.03, 0.14)), float(rng.uniform(0.03, 0.14)))
        elif composition_resolved == "sparse_partial":
            if rng.random() < 0.55 or clutter_resolved in ("woven_fabric", "floral_desk", "stationery_cover", "all_clutter"):
                force_surround = True
                page_box = (float(rng.uniform(0.04, 0.24)), float(rng.uniform(0.02, 0.14)), float(rng.uniform(0.02, 0.14)), float(rng.uniform(0.02, 0.14)))
        elif composition_resolved == "two_page_spread":
            if rng.random() < 0.50 or clutter_resolved in ("woven_fabric", "floral_desk", "stationery_cover", "all_clutter"):
                force_surround = True
                page_box = (float(rng.uniform(0.04, 0.14)), float(rng.uniform(0.04, 0.14)), float(rng.uniform(0.02, 0.10)), float(rng.uniform(0.02, 0.10)))
        elif composition_resolved == "full_dense":
            if clutter_resolved in ("woven_fabric", "floral_desk", "stationery_cover", "all_clutter") or rng.random() < 0.40:
                force_surround = True
                side = int(rng.integers(0, 4))
                bm = [0.0, 0.0, 0.0, 0.0]
                bm[side] = float(rng.uniform(0.06, 0.16))
                if rng.random() < 0.45:
                    bm[(side + 1) % 4] = float(rng.uniform(0.03, 0.10))
                page_box = (bm[0], bm[1], bm[2], bm[3])

    # Shared line grid so foreground text and horizontal notebook rulings align naturally
    spacing_ranges = {"micro": (15.5, 23.0), "fine": (24.0, 40.0), "medium": (36.0, 54.0), "thick": (48.0, 70.0)}
    if htr_spec is not None and htr_spec.get("line_spacing_range") is not None:
        line_spacing = float(rng.uniform(*htr_spec["line_spacing_range"]))
    else:
        line_spacing = float(rng.uniform(*spacing_ranges[scale_resolved]))
    if cfg.layout != "off":
        from .layouts import PITCH, plan_list, plan_rows

        top, bottom, _, _ = page_box or (0, 0, 0, 0)
        line_spacing = max(16, vis_h * (1 - top - bottom) * PITCH[cfg.layout] * rng.uniform(0.9, 1.1))
    stroke_px = {
        "micro": float(rng.uniform(0.85, 1.40)),
        "fine": float(rng.uniform(1.4, 2.2)),
        "medium": float(rng.uniform(2.3, 3.4)),
        "thick": float(rng.uniform(3.5, 5.2)),
    }[scale_resolved]
    y_start = float(rng.uniform(8.0 if scale_resolved == "micro" else 12.0, 12.0 + line_spacing))
    line_ys = [y_start + k * line_spacing for k in range(int((H - y_start) / line_spacing) + 1)]

    if is_full_page:
        active_line_ys, region_keep_mask, fill_mode = _filter_lines_and_region(
            rng,
            line_ys,
            vis_h,
            vis_w,
            pad,
            page_box,
            "layout" if cfg.layout != "off" else composition_resolved,
            tight_edge=cfg.hard_shadows,
            line_spacing=line_spacing,
            clean_lines=cfg.return_baselines or cfg.crossouts != "off",
        )
    else:
        active_line_ys, region_keep_mask, fill_mode = line_ys, None, "patch"

    # Optional marginalia & short auxiliary lines (headers, folios, catchwords, interlinear edits, margin notes)
    # Uses a deterministic child RNG so toggling marginalia="off" leaves the base page 100% bit-identical.
    marginalia_active = False
    marg_rng: np.random.Generator | None = None
    want_marg: dict[str, bool] = {}
    side_margin_rect: tuple[float, float, float, float] | None = None
    short_line_cfg: dict | None = None
    font_meta: dict | None = None
    if cfg.layout == "off" and cfg.marginalia != "off" and is_full_page and domain_resolved != "pure_negative":
        marg_rng = np.random.default_rng((int(cfg.seed) * 2654435761 + 97) & 0xFFFFFFFF)
        marginalia_active = True if cfg.marginalia == "on" else bool(marg_rng.random() < 0.12)
        if marginalia_active:
            want_marg = {
                "top_header": bool(marg_rng.random() < 0.58),
                "folio": bool(marg_rng.random() < 0.48),
                "catchword": bool(marg_rng.random() < 0.38),
                "interlinear": bool(marg_rng.random() < 0.58),
                "side_margin": bool(marg_rng.random() < 0.42 and fill_mode != "side_column"),
            }
            if not any(want_marg.values()):
                want_marg[str(marg_rng.choice(["top_header", "interlinear", "folio", "side_margin"]))] = True

            top_m_g, bot_m_g, left_m_g, right_m_g = page_box if page_box is not None else (0.04, 0.04, 0.04, 0.04)
            tilt_t_g = 0.026 * vis_w if top_m_g > 1e-4 else 0.0
            tilt_b_g = 0.026 * vis_w if bot_m_g > 1e-4 else 0.0
            s_x0 = float(pad) + vis_w * (left_m_g + 0.028)
            s_x1 = float(pad) + vis_w * (1.0 - right_m_g - 0.028)
            s_y0 = float(pad) + vis_h * (top_m_g + 0.022) + tilt_t_g
            s_y1 = float(pad) + vis_h * (1.0 - bot_m_g - 0.022) - tilt_b_g

            # Reserve clean top/bottom/interior room when dense body lines reach all the way to the margins
            if (want_marg["top_header"] or want_marg["folio"]) and len(active_line_ys) >= 4:
                if (active_line_ys[0] - 0.85 * line_spacing - s_y0) < max(26.0, 0.95 * line_spacing):
                    active_line_ys = active_line_ys[1:]
            if (want_marg["catchword"] or want_marg["folio"]) and len(active_line_ys) >= 4:
                if (s_y1 - (active_line_ys[-1] + 0.25 * line_spacing)) < max(24.0, 0.90 * line_spacing):
                    active_line_ys = active_line_ys[:-1]
            if want_marg["interlinear"] and len(active_line_ys) >= 6 and marg_rng.random() < 0.42:
                drop_k = int(marg_rng.integers(1, len(active_line_ys) - 1))
                active_line_ys = active_line_ys[:drop_k] + active_line_ys[drop_k + 1 :]

            # Reserve a clean side margin strip inside the page for stacked marginalia notes
            if want_marg["side_margin"] and region_keep_mask is not None:
                avail_w = s_x1 - s_x0
                frac = float(marg_rng.uniform(0.14, 0.18)) if composition_resolved == "two_page_spread" else float(marg_rng.uniform(0.17, 0.23))
                strip_w = avail_w * frac
                if strip_w >= 76.0 and (avail_w - strip_w) >= 260.0:
                    on_left = bool(marg_rng.random() < 0.55)
                    if on_left:
                        cut_x = int(round(s_x0 + strip_w))
                        region_keep_mask[:, : cut_x + 8] = 0.0
                        side_margin_rect = (s_x0, s_y0, float(cut_x - 4), s_y1)
                    else:
                        cut_x = int(round(s_x1 - strip_w))
                        region_keep_mask[:, max(0, cut_x - 8) :] = 0.0
                        side_margin_rect = (float(cut_x + 4), s_y0, s_x1, s_y1)

            # Determine active body x-bounds for short body line alignment
            if region_keep_mask is not None and np.any(region_keep_mask > 0.5):
                cols_act = np.nonzero((region_keep_mask > 0.5).any(axis=0))[0]
                bx0_s, bx1_s = float(cols_act[0]), float(cols_act[-1])
            else:
                bx0_s, bx1_s = s_x0, s_x1
            short_line_cfg = {
                "rng": marg_rng,
                "x_bounds": (bx0_s, bx1_s),
                "spread_mid_x": (float(W) * 0.5) if composition_resolved == "two_page_spread" else None,
            }
            font_meta = {}

    # On realistic thin-paper heavy bleed-through pages, frequently generate short right/left-aligned
    # lists or prose+short-item blocks so verso bleed-through visibly continues on the same ruled lines
    # and fills empty rows below/above (uses an isolated child RNG so other modes stay bit-identical).
    if (
        htr_spec is None
        and bleed_resolved == "heavy"
        and cfg.layout == "off"
        and short_line_cfg is None
        and is_full_page
        and domain_resolved not in ("pure_negative", "math_notes", "asemic", "casia_online")
    ):
        bl_list_rng = np.random.default_rng((int(cfg.seed) * 1664525 + 1013904223) & 0xFFFFFFFF)
        if bl_list_rng.random() < 0.62:
            if region_keep_mask is not None and np.any(region_keep_mask > 0.5):
                cols_act = np.nonzero((region_keep_mask > 0.5).any(axis=0))[0]
                bx0_b, bx1_b = float(cols_act[0]), float(cols_act[-1])
            else:
                top_mb, bot_mb, left_mb, right_mb = page_box if page_box is not None else (0.04, 0.04, 0.04, 0.04)
                bx0_b = float(pad) + vis_w * (left_mb + 0.028)
                bx1_b = float(pad) + vis_w * (1.0 - right_mb - 0.028)
            short_line_cfg = {
                "rng": bl_list_rng,
                "x_bounds": (bx0_b, bx1_b),
                "spread_mid_x": (float(W) * 0.5) if composition_resolved == "two_page_spread" else None,
                "list_mode": True,
            }

    # 1. Foreground clean handwritten ink alpha (+ optional secondary color diagram/annotation ink)
    word_boxes: list[tuple[int, int, int, int]] = []
    raw_baselines: list[dict] | None = [] if cfg.return_baselines else None
    raw_char_pts: list[tuple[float, float, int]] | None = [] if cfg.return_char_map else None
    raw_htr_lines: list[dict] | None = [] if htr_spec is not None else None
    htr_spec_eff: dict | None = None
    if htr_spec is not None:
        top_mh, bot_mh, left_mh, right_mh = page_box if page_box is not None else (0.03, 0.03, 0.03, 0.03)
        hx0 = float(pad) + vis_w * (left_mh + 0.045)
        hx1 = float(pad) + vis_w * (1.0 - right_mh - 0.045)
        if region_keep_mask is not None and np.any(region_keep_mask > 0.5):
            cols_h = np.nonzero((region_keep_mask > 0.5).any(axis=0))[0]
            hx0 = max(hx0, float(cols_h[0]) + 10.0)
            hx1 = min(hx1, float(cols_h[-1]) - 10.0)
        htr_spec_eff = {
            **htr_spec,
            "safe_x_bounds": (hx0, hx1),
            "crossouts": cfg.crossouts,
            "crossout_style": cfg.crossout_style,
            "crossout_rate": cfg.crossout_rate,
            "crossout_rng": np.random.default_rng([cfg.seed, 0xC2055]) if cfg.crossouts != "off" else None,
            "crossout_dense_ink": scale_resolved == "thick" or degrade_resolved == "heavy",
            "overcrop_rng": np.random.default_rng([cfg.seed, 0xC20F]) if htr_spec.get("overcrop_rate") else None,
            "mixed_token_rng": np.random.default_rng([cfg.seed, 0xB1D1]) if htr_spec.get("mixed_token_rate") else None,
            "disfluency_rng": np.random.default_rng([cfg.seed, 0xD15F]) if htr_spec.get("disfluency_rate") else None,
            "disfluency_seed": cfg.seed,
            "second_baseline_rng": (
                np.random.default_rng([cfg.seed, 0x2BA5E]) if htr_spec.get("second_baseline_rate") else None
            ),
            "stroke_px": stroke_px,
        }
    source_desc = domain_resolved
    alpha_ink2 = np.zeros((H, W), dtype=np.float32)
    if domain_resolved == "pure_negative":
        alpha_ink = np.zeros((H, W), dtype=np.float32)
        source_desc = "none (pure negative)"
    elif domain_resolved == "asemic":
        alpha_ink = _draw_asemic_foreground(rng, H, W, active_line_ys, line_spacing, stroke_px, baselines_out=raw_baselines)
        source_desc = "asemic-splines"
    elif domain_resolved == "casia_online":
        alpha_ink = _draw_casia_foreground(rng, H, W, active_line_ys, line_spacing, stroke_px, baselines_out=raw_baselines)
        source_desc = "casia-1241-wptt"
    elif domain_resolved == "math_notes":
        from document_synth.math_render import draw_math_foreground

        hand_heb, _ = _hebrew_font_catalog()
        heb_bytes = None
        heb_lbl = ""
        heb_bl: frozenset[str] = frozenset()
        if hand_heb:
            hchoice = hand_heb[int(rng.integers(0, len(hand_heb)))]
            heb_lbl = Path(hchoice).name
            heb_bytes = _hebrew_font_bytes(hchoice)
            heb_bl = _font_char_blacklist(hchoice)
        # Prefer typeset proofs on blank paper (~60%) and handwritten math on ruled/grid notebooks
        prefer_ts = True if (ruling_resolved == "blank" and rng.random() < 0.62) else (False if ruling_resolved != "blank" else None)
        alpha_ink, source_desc, word_boxes = draw_math_foreground(
            rng,
            H,
            W,
            active_line_ys,
            line_spacing,
            stroke_scale=scale_resolved,
            crisp_mode=(degrade_resolved in ("crisp_scan", "off", "clean_digital")),
            hebrew_font_bytes=heb_bytes,
            hebrew_font_label=heb_lbl,
            hebrew_char_blacklist=heb_bl,
            prefer_typeset=prefer_ts,
            pad=pad,
            baselines_out=raw_baselines,
        )
    else:
        body_rows = None
        markers = {}
        if cfg.layout != "off" and region_keep_mask is not None:
            cols = np.flatnonzero(region_keep_mask.any(axis=0))
            x0, span = int(cols[0]), int(cols[-1] - cols[0])
            if cfg.layout in ("list", "prose_list", "note_list"):
                rows, markers = plan_list(rng, cfg.layout, len(active_line_ys))
            else:
                rows = plan_rows(rng, cfg.layout, len(active_line_ys))
            body_rows = {
                i: (x0 + span * left, x0 + span * right, fill)
                for i, (left, right, fill) in rows.items()
            }
            fill_mode = cfg.layout
        alpha_ink, source_desc, word_boxes = _draw_font_foreground(
            rng,
            H,
            W,
            active_line_ys,
            line_spacing,
            domain_resolved,
            hang_on_line=(ruling_resolved == "ruled_hanging"),
            stroke_scale=scale_resolved,
            crisp_mode=(degrade_resolved in ("crisp_scan", "off", "clean_digital")),
            exotic_split=cfg.exotic_split,
            baselines_out=raw_baselines,
            font_meta_out=font_meta,
            short_line_cfg=short_line_cfg,
            body_rows=body_rows,
            markers=markers,
            char_pts_out=raw_char_pts,
            htr_spec=htr_spec_eff,
            htr_lines_out=raw_htr_lines,
        )

    if region_keep_mask is not None and domain_resolved != "pure_negative":
        alpha_ink_pre_keep = alpha_ink.copy() if cfg.return_baselines else None
        alpha_ink = alpha_ink * region_keep_mask
        # Cleanly erase any amputated line sliver where region_keep_mask vertically sliced >20% of the line's ink
        if cfg.return_baselines and raw_baselines and alpha_ink_pre_keep is not None:
            band_up = max(5, int(round(line_spacing * 0.90)))
            band_dn = max(3, int(round(line_spacing * 0.32)))
            mid_x_split = W // 2 if composition_resolved == "two_page_spread" else None
            for item in raw_baselines:
                pts = np.asarray(item["pts"], dtype=np.float32).reshape(-1, 2)
                if pts.shape[0] < 2:
                    continue
                x_spans = [(0, mid_x_split), (mid_x_split, W)] if mid_x_split is not None else [(0, W)]
                for xa, xb in x_spans:
                    sub = pts[(pts[:, 0] >= xa) & (pts[:, 0] < xb)]
                    if sub.shape[0] < 2:
                        continue
                    y0 = max(0, int(round(float(sub[:, 1].min()))) - band_up)
                    y1 = min(H, int(round(float(sub[:, 1].max()))) + band_dn)
                    x0 = max(xa, int(round(float(sub[:, 0].min()))) - 4)
                    x1 = min(xb, int(round(float(sub[:, 0].max()))) + 5)
                    if y1 > y0 and x1 > x0:
                        # Restrict to columns horizontally inside region_keep_mask so side-margin trimming
                        # never counts as vertical slicing of a line
                        col_active = region_keep_mask[y0:y1, x0:x1].max(axis=0) > 0.5
                        if not np.any(col_active):
                            continue
                        orig_band = alpha_ink_pre_keep[y0:y1, x0:x1][:, col_active]
                        kept_band = alpha_ink[y0:y1, x0:x1][:, col_active]
                        m_orig = float(orig_band.sum())
                        m_kept = float(kept_band.sum())
                        if m_orig > 1.0 and 0.0 < (m_kept / m_orig) < 0.80:
                            alpha_ink[y0:y1, x0:x1] = 0.0
        word_boxes = [
            wb for wb in word_boxes
            if region_keep_mask[min(H - 1, max(0, (wb[1] + wb[3]) // 2)), min(W - 1, max(0, (wb[0] + wb[2]) // 2))] > 0.5
        ]

    if cfg.crossouts != "off":
        ann_resolved = "off"
    if domain_resolved not in ("pure_negative", "math_notes") and ann_resolved == "on":
        alpha_ink, alpha_ink2 = _add_messy_annotations(
            rng,
            alpha_ink,
            word_boxes,
            active_line_ys,
            stroke_px,
            allow_diagrams=True,
            allow_text_markers=not cfg.return_baselines,
        )
        if region_keep_mask is not None:
            alpha_ink = alpha_ink * region_keep_mask
            alpha_ink2 = alpha_ink2 * region_keep_mask

    marg_placed = 0
    if marginalia_active and marg_rng is not None:
        marg_placed = _draw_marginalia_and_aux_lines(
            marg_rng,
            alpha_ink,
            alpha_ink2,
            active_line_ys,
            line_spacing,
            vis_h=vis_h,
            vis_w=vis_w,
            pad=pad,
            page_box=page_box,
            composition=composition_resolved,
            domain_resolved=domain_resolved,
            font_meta=font_meta,
            want_flags=want_marg,
            side_margin_rect=side_margin_rect,
            pen_resolved=pen_resolved,
            stroke_scale=scale_resolved,
            curl_resolved=curl_resolved,
            baselines_out=raw_baselines,
        )

    ink_vis = alpha_ink
    ink_vis2 = alpha_ink2
    if domain_resolved != "pure_negative":
        allow_dil = domain_resolved != "casia_online"
        alpha_ink, ink_vis = _apply_pen_physics(
            rng, alpha_ink, pen_resolved, scale_resolved, allow_dilate=allow_dil, preserve_gaps=htr_spec is not None,
        )
        if np.any(alpha_ink2 > 0.05):
            alpha_ink2, ink_vis2 = _apply_pen_physics(rng, alpha_ink2, pen_resolved, scale_resolved, allow_dilate=allow_dil)

    # Ink optical absorption vector (Beer-Lambert k_ink in linear RGB) — calibrated to sRGB gamma (exp(-D/2.2))
    ink_palettes = {
        "black": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        "charcoal": np.array([0.92, 0.94, 0.98], dtype=np.float32),
        "navy_blue": np.array([1.25, 0.95, 0.42], dtype=np.float32),
        "royal_blue": np.array([1.40, 0.85, 0.25], dtype=np.float32),
        "light_blue": np.array([1.25, 0.78, 0.26], dtype=np.float32),        # thin faded blue pen (wild_20, wild_21)
        "pink_magenta": np.array([0.16, 1.24, 0.62], dtype=np.float32),      # pink/magenta ballpoint (wild_22!)
        "pastel_purple": np.array([0.58, 0.74, 0.20], dtype=np.float32),     # periwinkle/pastel purple stylus (wild_27!)
        "bright_red": np.array([0.14, 1.35, 1.38], dtype=np.float32),        # red math pen (wild_08, wild_27)
        "orange_brown": np.array([0.22, 0.88, 1.38], dtype=np.float32),      # orange/brown diagram pen (wild_20)
        "dark_green": np.array([1.20, 0.45, 1.15], dtype=np.float32),
    }
    if pen_resolved == "faint_pencil":
        ink_name = "charcoal"
        ink_density = float(rng.uniform(0.55, 0.95))
    elif pen_resolved == "graphite":
        ink_name = "charcoal"
        ink_density = float(rng.uniform(1.00, 2.35))
    elif pen_resolved == "stylus":
        ink_name = str(rng.choice(["black", "navy_blue", "bright_red", "pastel_purple"], p=[0.55, 0.20, 0.13, 0.12]))
        if ink_name == "pastel_purple":
            ink_density = float(rng.uniform(0.85, 1.35))
        elif ink_name == "black":
            # Log-uniform linear-RGB Beer-Lambert D ~ 1.8..6.8 spans sRGB ~ 10..98 evenly
            ink_density = float(np.exp(rng.uniform(np.log(1.80), np.log(6.80))))
        else:
            ink_density = float(rng.uniform(1.55, 3.00))
    else:
        ink_name = str(
            rng.choice(
                ["black", "charcoal", "navy_blue", "royal_blue", "light_blue", "pink_magenta", "bright_red", "orange_brown", "dark_green"],
                p=[0.28, 0.13, 0.17, 0.11, 0.10, 0.09, 0.05, 0.04, 0.03],
            )
        )
        if ink_name in ("pink_magenta", "light_blue"):
            ink_density = float(rng.uniform(0.85, 1.65))
        elif ink_name == "black":
            # Log-uniform linear-RGB D spans realistic black gel/marker/fountain/ballpoint ink (sRGB ~ 12..120)
            lo_d, hi_d = (1.30, 5.00) if pen_resolved == "ballpoint" else (1.60, 6.20)
            ink_density = float(np.exp(rng.uniform(np.log(lo_d), np.log(hi_d))))
        elif ink_name == "charcoal":
            lo_d, hi_d = (1.15, 3.60) if pen_resolved == "ballpoint" else (1.30, 4.40)
            ink_density = float(np.exp(rng.uniform(np.log(lo_d), np.log(hi_d))))
        else:
            ink_density = float(rng.uniform(1.25, 2.85) if pen_resolved != "ballpoint" else rng.uniform(1.05, 2.35))
    ink_k = ink_palettes[ink_name]
    if htr_spec is not None and use_page_3d and pen_resolved not in ("graphite", "faint_pencil"):
        # Oblique lighting and the camera pass can wash out small, colored
        # handwriting. Keep the color, but give the foreground enough contrast.
        ink_density = max(ink_density, 2.15)

    sec_name = str(rng.choice(["bright_red", "pastel_purple", "orange_brown", "royal_blue", "pink_magenta"]))
    ink_k2 = ink_palettes[sec_name]
    ink_density2 = float(rng.uniform(0.90, 1.55) if sec_name in ("pastel_purple", "pink_magenta") else rng.uniform(1.25, 2.10))

    # 2. Paper base (context-aware tones matching yellow pads, bright scans, dim gray, digital white)
    if is_digital:
        paper_hint = "digital"
    elif degrade_resolved == "crisp_scan" and rng.random() < 0.55:
        paper_hint = str(rng.choice(["white", "high_key", "cream", "aged_tan"], p=[0.42, 0.28, 0.16, 0.14]))
    elif ruling_resolved == "dense_grid" and rng.random() < 0.58:
        paper_hint = str(rng.choice(["yellow_pad", "aged_tan", "white"], p=[0.62, 0.22, 0.16]))
    elif composition_resolved in ("page_on_surround", "sparse_partial") and rng.random() < 0.48:
        paper_hint = str(rng.choice(["yellow_pad", "aged_tan", "warm", "high_key", "white"], p=[0.34, 0.26, 0.16, 0.14, 0.10]))
    elif pen_resolved == "faint_pencil" and rng.random() < 0.72:
        paper_hint = str(rng.choice(["high_key", "white", "warm", "cream", "dim_gray"], p=[0.36, 0.26, 0.16, 0.12, 0.10]))
    elif ink_name == "light_blue" and rng.random() < 0.50:
        paper_hint = str(rng.choice(["aged_tan", "warm", "high_key"], p=[0.42, 0.28, 0.30]))
    else:
        paper_hint = "auto"

    R_paper = _render_paper_base(rng, H, W, paper_hint=paper_hint)
    distractor = np.zeros((H, W), dtype=np.float32)

    if bleed_resolved in ("light", "strong"):
        bleed_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        bleed_ys = [float(bleed_rng.uniform(8, 30)) + k * line_spacing * float(bleed_rng.uniform(0.9, 1.1)) for k in range(len(line_ys))]
        if bleed_rng.random() < 0.65:
            bleed_alpha, _, _ = _draw_font_foreground(bleed_rng, H, W, bleed_ys, line_spacing, "hebrew_hand", False, scale_resolved)
        else:
            bleed_alpha = _draw_asemic_foreground(bleed_rng, H, W, bleed_ys, line_spacing, stroke_px)
        bleed_alpha = np.fliplr(bleed_alpha)
        crisp_light = (
            domain_resolved != "pure_negative"
            and pen_resolved != "faint_pencil"
            and ink_density >= 0.65
            and bleed_rng.random() < 0.55
        )
        if crisp_light:
            sigma_b = float(rng.uniform(0.45, 1.05))
            nonunif_s = float(bleed_rng.uniform(0.0, 0.22))
        else:
            sigma_b = float(rng.uniform(1.4, 2.8))
            nonunif_s = float(bleed_rng.uniform(0.35, 0.68))
        bleed_alpha = gaussian_filter(bleed_alpha, sigma=sigma_b)
        if nonunif_s > 0.02:
            bleed_alpha = bleed_alpha * _make_bleed_nonuniform_field(bleed_rng, H, W, nonunif_s)
        b_strength = float(rng.uniform(0.09, 0.18) if bleed_resolved == "light" else rng.uniform(0.18, 0.34))
        if domain_resolved == "pure_negative":
            b_strength = min(b_strength, 0.22)
        else:
            b_strength = min(b_strength, 0.38 * ink_density)
        k_bleed = np.array([0.85, 0.90, 0.96], dtype=np.float32) * b_strength
        R_paper = R_paper * np.exp(-bleed_alpha[:, :, None] * k_bleed[None, None, :])
        distractor = np.maximum(distractor, (bleed_alpha * b_strength > 0.035).astype(np.float32))

    # 3. Stains, creases & stray fibers on paper
    if clutter_resolved in ("stains_creases", "all_clutter") or (is_full_page and not is_digital and rng.random() < 0.28):
        R_paper, distractor = _apply_stains_and_creases(rng, R_paper, distractor)

    # 4. Notebook rulings / dense grids / printed tables / shaded bands + Beer-Lambert ink compositing
    allow_text = (domain_resolved != "pure_negative") and (not cfg.return_baselines)
    absorb_rule, rule_dist, tbl_txt_a, tbl_txt_absorb = _render_rulings(
        rng, H, W, ruling_resolved, line_ys, line_spacing, ink_k, pad=pad, include_printed_text=allow_text
    )
    distractor = np.maximum(distractor, rule_dist)

    if tbl_txt_a is not None and np.any(tbl_txt_a > 0.15):
        clear_m = gaussian_filter((tbl_txt_a > 0.15).astype(np.float32), sigma=1.6) > 0.10
        keep_m = (~clear_m).astype(np.float32)
        alpha_ink = alpha_ink * keep_m
        ink_vis = ink_vis * keep_m
        alpha_ink2 = alpha_ink2 * keep_m
        ink_vis2 = ink_vis2 * keep_m

    R_base = R_paper * np.exp(-absorb_rule)
    R_page = R_base * np.exp(-ink_vis[:, :, None] * ink_density * ink_k[None, None, :])

    # Perceptual sRGB legibility floor: guarantee every non-negative sample remains human-readable
    fg_contrast_measured = 0.55
    if domain_resolved != "pure_negative":
        core_m = alpha_ink > 0.55
        if not np.any(core_m):
            core_m = alpha_ink > 0.30
        if np.any(core_m):
            base_srgb = np.power(np.clip(R_base[core_m], 1e-4, 1.0), 1.0 / 2.2)
            ink_srgb = np.power(np.clip(R_page[core_m], 1e-4, 1.0), 1.0 / 2.2)
            cur_contrast = float(np.median(np.max(base_srgb - ink_srgb, axis=-1)))
            if bleed_resolved == "heavy" and pen_resolved != "faint_pencil":
                min_contrast = 0.44
            elif pen_resolved == "faint_pencil":
                min_contrast = 0.17
            elif pen_resolved == "graphite" or ink_name in ("light_blue", "pink_magenta", "pastel_purple"):
                min_contrast = 0.24
            else:
                min_contrast = 0.30
            if cur_contrast < min_contrast and cur_contrast > 1e-4:
                boost = min(3.2, (min_contrast / cur_contrast) * 1.08)
                ink_density *= boost
                R_page = R_base * np.exp(-ink_vis[:, :, None] * ink_density * ink_k[None, None, :])
                ink_srgb = np.power(np.clip(R_page[core_m], 1e-4, 1.0), 1.0 / 2.2)
                cur_contrast = float(np.median(np.max(base_srgb - ink_srgb, axis=-1)))
            fg_contrast_measured = cur_contrast

    if bleed_resolved == "heavy":
        h_bleed_rng = np.random.default_rng((int(cfg.seed) * 2246822519 + 3266489917) & 0xFFFFFFFF)
        absorb_bleed, bleed_dist = _render_heavy_bleed_layer(
            h_bleed_rng,
            H,
            W,
            line_ys,
            line_spacing,
            stroke_px,
            scale_resolved,
            domain_resolved,
            R_base,
            fg_contrast=fg_contrast_measured,
            is_pure_negative=(domain_resolved == "pure_negative"),
            pad=pad,
            page_box=page_box,
        )
        R_page = R_page * np.exp(-absorb_bleed)
        distractor = np.maximum(distractor, bleed_dist)

    if np.any(alpha_ink2 > 0.02):
        R_page = R_page * np.exp(-ink_vis2[:, :, None] * ink_density2 * ink_k2[None, None, :])
        alpha_ink = np.maximum(alpha_ink, alpha_ink2)

    if tbl_txt_a is not None and tbl_txt_absorb is not None:
        R_page = R_page * np.exp(-tbl_txt_absorb)
        alpha_ink = np.maximum(alpha_ink, tbl_txt_a)

    # 5. Page furniture
    if clutter_resolved in ("printed_furniture", "all_clutter") or (
        ruling_resolved in ("printed_table", "shaded_bands", "index_card") and rng.random() < 0.45
    ) or (is_digital and rng.random() < 0.60):
        R_page, alpha_ink, distractor = _apply_printed_furniture(
            rng,
            R_page,
            alpha_ink,
            distractor,
            word_boxes,
            pad=pad,
            strong_mode=(clutter_resolved in ("printed_furniture", "all_clutter")),
            allow_text=allow_text,
        )

    # Save pre-occlusion ink (after pen physics) so ink visibility is measured cleanly without dilation bias
    alpha_ink_pre_occl = alpha_ink.copy() if ((cfg.return_baselines and raw_baselines) or (raw_htr_lines)) else None

    # 5b. Two-page open spread spine/coil
    spine_cx: float | None = None
    gutter_half: float = 0.0
    if composition_resolved == "two_page_spread":
        R_page, alpha_ink, distractor, spine_cx, gutter_half = _apply_center_spread_spine(
            rng, R_page, alpha_ink, distractor, pad=pad, return_gutter_info=True, R_base=R_base
        )

    # 6. Punched/torn binder holes, stacked card edges, spiral coils (wild_21, wild_24, wild_30, wild_31)
    edge_exclude_mask = np.zeros((H, W), dtype=np.float32)
    if (
        clutter_resolved in ("binder_stacked", "all_clutter")
        or (ruling_resolved == "index_card" and rng.random() < 0.55)
        or (not is_digital and composition_resolved in ("page_on_surround", "full_dense", "sparse_partial") and rng.random() < 0.22)
    ):
        R_page, alpha_ink, distractor, edge_exclude_mask = _apply_binder_and_stacked_edges(
            rng, R_page, alpha_ink, distractor, pad=pad, return_mask=True
        )

    # 7-10. Either lean 3D page-in-a-box rendering OR legacy 2D surround + cylindrical curl warp
    sl_y = slice(pad, pad + vis_h)
    sl_x = slice(pad, pad + vis_w)
    p3d_meta: dict[str, object] | None = None
    warped_baselines: list[dict] = []
    warped_char_pts: list[tuple[float, float, int]] = []
    warped_htr_lines: list[dict] = []
    if use_page_3d:
        flat_baselines: list[dict] = []
        if cfg.return_baselines and raw_baselines:
            flat_baselines = _clip_and_split_baselines_flat(
                raw_baselines,
                region_keep_mask,
                alpha_ink,
                line_spacing=line_spacing,
                spine_cx=spine_cx,
                gutter_half=gutter_half,
                edge_exclude_mask=edge_exclude_mask,
                alpha_ink_raw=alpha_ink_pre_occl,
            )
        flat_htr_lines: list[dict] = (
            _filter_htr_lines_flat(
                raw_htr_lines,
                region_keep_mask,
                alpha_ink,
                edge_exclude_mask=edge_exclude_mask,
                alpha_ink_raw=alpha_ink_pre_occl,
            )
            if raw_htr_lines
            else []
        )
        bg_size = min(512, max(384, max(vis_h, vis_w)))
        near_style = "stationery_cover" if clutter_resolved == "stationery_cover" else "photo"
        bg_near_lin = _sample_bg_plane_texture(rng, bg_size, bg_size, style=near_style, texture_split=cfg.texture_split)
        bg_far_lin = _sample_bg_plane_texture(rng, bg_size, bg_size, style="photo", texture_split=cfg.texture_split)
        if is_full_page:
            framing = "full_page"
        elif cfg.bg_depth in ("far_floor", "table_and_floor") or page_3d_resolved in ("rolled_corner", "flat_tilted"):
            framing = "full_page" if rng.random() < 0.72 else "patch_crop"
        else:
            framing = "full_page" if rng.random() < 0.50 else "patch_crop"

        p3d_polys = None
        if cfg.return_baselines:
            p3d_polys = []
            for b in flat_baselines:
                b_crop = dict(b)
                b_crop["pts"] = b["pts"] - np.array([float(pad), float(pad)], dtype=np.float32)
                p3d_polys.append(b_crop)

        p3d_char_in: np.ndarray | None = None
        p3d_char_ids: list[int] = []
        if cfg.return_char_map and raw_char_pts:
            # Keep only characters whose pre-3D ink is actually present inside the visible page crop
            a_crop_pre = alpha_ink[sl_y, sl_x]
            pts_tmp = []
            for cx_p, cy_p, cid in raw_char_pts:
                lx = cx_p - float(pad)
                ly = cy_p - float(pad)
                ix, iy = int(round(lx)), int(round(ly))
                if 0 <= ix < vis_w and 0 <= iy < vis_h:
                    r_chk = 5
                    patch_a = a_crop_pre[max(0, iy - r_chk) : min(vis_h, iy + r_chk + 1), max(0, ix - r_chk) : min(vis_w, ix + r_chk + 1)]
                    if patch_a.size > 0 and float(patch_a.max()) > 0.15:
                        pts_tmp.append((lx, ly))
                        p3d_char_ids.append(cid)
            if pts_tmp:
                p3d_char_in = np.asarray(pts_tmp, dtype=np.float32)

        n_char_p3d = int(p3d_char_in.shape[0]) if p3d_char_in is not None else 0
        p3d_pts_combined = p3d_char_in
        if flat_htr_lines:
            htr_chunks = [
                np.concatenate([ln["top_pts"], ln["base_pts"], ln["bot_pts"], ln["end_pts"]], axis=0)
                - np.array([float(pad), float(pad)], dtype=np.float32)
                for ln in flat_htr_lines
            ]
            htr_glyph_chunks = [
                ln["glyph_points"].reshape(-1, 2) - np.float32(pad)
                for ln in flat_htr_lines if "glyph_points" in ln
            ]
            htr_arr = np.concatenate(htr_chunks + htr_glyph_chunks, axis=0).astype(np.float32)
            p3d_pts_combined = (
                np.concatenate([p3d_char_in, htr_arr], axis=0) if p3d_char_in is not None else htr_arr
            )

        p3d = render_page_3d(
            rng=rng,
            R_page=R_page[sl_y, sl_x],
            alpha_ink=alpha_ink[sl_y, sl_x],
            distractor=distractor[sl_y, sl_x],
            bg_near_lin=bg_near_lin,
            bg_far_lin=bg_far_lin,
            out_h=vis_h,
            out_w=vis_w,
            geometry_mode=page_3d_resolved,
            bg_depth=cfg.bg_depth,
            framing=framing,
            polylines_px=p3d_polys,
            char_pts_px=p3d_pts_combined,
            preserve_text_detail=htr_spec is not None,
        )
        R_crop = p3d["R_lin"]
        alpha_gt = p3d["alpha_gt"]
        distractor_gt = p3d["distractor_gt"]
        page_mask_crop = p3d["page_mask"]
        gutter_crop = np.ones((vis_h, vis_w), dtype=np.float32)
        p3d_meta = p3d["meta"]
        if cfg.return_baselines:
            warped_baselines = p3d.get("polylines_px", [])
        proj_c = p3d.get("char_pts_px")
        vis_c = p3d.get("char_pts_vis")
        if cfg.return_char_map and p3d_char_in is not None and proj_c is not None and vis_c is not None:
            for idx_c in range(n_char_p3d):
                if bool(vis_c[idx_c]):
                    warped_char_pts.append((float(proj_c[idx_c, 0]), float(proj_c[idx_c, 1]), p3d_char_ids[idx_c]))
        if flat_htr_lines and proj_c is not None and vis_c is not None:
            glyph_offset = n_char_p3d + 50 * len(flat_htr_lines)
            h_proj = proj_c[n_char_p3d:glyph_offset].reshape(len(flat_htr_lines), 50, 2)
            h_vis = vis_c[n_char_p3d:glyph_offset].reshape(len(flat_htr_lines), 50)
            for idx_h, ln in enumerate(flat_htr_lines):
                glyphs = ln.get("glyph_points")
                glyph_end = glyph_offset + (glyphs.size // 2 if glyphs is not None else 0)
                if bool(h_vis[idx_h].all()):
                    entry = dict(ln)
                    entry["top_pts"] = h_proj[idx_h, 0:16]
                    entry["base_pts"] = h_proj[idx_h, 16:32]
                    entry["bot_pts"] = h_proj[idx_h, 32:48]
                    entry["end_pts"] = h_proj[idx_h, 48:50]
                    if glyphs is not None:
                        if bool(vis_c[glyph_offset:glyph_end].all()):
                            entry["glyph_points"] = proj_c[glyph_offset:glyph_end].reshape(glyphs.shape)
                        else:
                            entry.pop("glyph_points")
                    warped_htr_lines.append(entry)
                glyph_offset = glyph_end

        if clutter_resolved in ("finger_shadow", "all_clutter"):
            R_crop, alpha_gt, distractor_gt, fmask = _apply_finger_occluder(
                rng, R_crop, alpha_gt, distractor_gt, pad=0, return_mask=True
            )
            page_mask_crop = page_mask_crop * (1.0 - fmask)
            distractor_gt = distractor_gt * (alpha_gt < 0.08).astype(np.float32)
    else:
        # 7. Non-page surround clutter
        page_mask_full = np.ones((H, W), dtype=np.float32)
        if cfg.allow_surround and (force_surround or clutter_resolved in ("woven_fabric", "floral_desk", "stationery_cover", "all_clutter")):
            if clutter_resolved == "woven_fabric":
                sur_style = "woven_fabric"
            elif clutter_resolved == "floral_desk":
                sur_style = "floral_desk"
            elif clutter_resolved == "stationery_cover":
                sur_style = "stationery_cover"
            else:
                sur_style = str(rng.choice(["woven_fabric", "stationery_cover", "floral_desk"], p=[0.50, 0.26, 0.24]))
            page_mask_full, outside_lin, out_dist = _render_surround_overlay(
                rng,
                H,
                W,
                pad=pad,
                style=sur_style,
                page_box=page_box,
                texture_split=cfg.texture_split,
                allow_narrow_edge=cfg.hard_shadows,
            )
            R_page = R_page * page_mask_full[:, :, None] + outside_lin * (1.0 - page_mask_full[:, :, None])
            alpha_ink = alpha_ink * page_mask_full
            distractor = np.maximum(distractor, out_dist)
        page_mask_full = page_mask_full * (1.0 - edge_exclude_mask)

        # 8. Finger / thumb occluder
        if cfg.allow_surround and clutter_resolved in ("finger_shadow", "all_clutter"):
            R_page, alpha_ink, distractor, fmask = _apply_finger_occluder(
                rng, R_page, alpha_ink, distractor, pad=pad, return_mask=True
            )
            page_mask_full = page_mask_full * (1.0 - fmask)

        # 9. Mobile/tablet UI screenshot chrome
        if cfg.allow_surround and clutter_resolved == "ui_chrome":
            R_page, alpha_ink, distractor, cmask = _apply_ui_chrome(
                rng, R_page, alpha_ink, distractor, pad=pad, return_mask=True
            )
            page_mask_full = page_mask_full * (1.0 - cmask)

        # 10. Shared 3D cylindrical curl + tilt warp, then center-crop to vis_h x vis_w
        need_wparams = bool(cfg.return_baselines or cfg.return_char_map or (raw_htr_lines is not None))
        if need_wparams:
            flat_baselines = (
                _clip_and_split_baselines_flat(
                    raw_baselines,
                    region_keep_mask,
                    alpha_ink,
                    line_spacing=line_spacing,
                    spine_cx=spine_cx,
                    gutter_half=gutter_half,
                    edge_exclude_mask=edge_exclude_mask,
                    alpha_ink_raw=alpha_ink_pre_occl,
                    page_mask_full=page_mask_full,
                )
                if (cfg.return_baselines and raw_baselines)
                else []
            )
            flat_htr_lines_2d = (
                _filter_htr_lines_flat(
                    raw_htr_lines,
                    region_keep_mask,
                    alpha_ink,
                    edge_exclude_mask=edge_exclude_mask,
                    alpha_ink_raw=alpha_ink_pre_occl,
                    page_mask_full=page_mask_full,
                )
                if raw_htr_lines
                else []
            )
            R_warped, alpha_warped, dist_warped, gutter_shade, pmask_warped, wparams = _warp_curl_and_perspective(
                rng,
                R_page,
                alpha_ink,
                distractor,
                curl_resolved,
                page_mask=page_mask_full,
                return_warp_params=True,
                allow_rot90=cfg.allow_curl_rot90,
            )
            if cfg.return_baselines:
                mapped = _map_baselines_through_2d_warp(flat_baselines, H, W, wparams)
                for b in mapped:
                    b_crop = dict(b)
                    b_crop["pts"] = b["pts"] - np.array([float(pad), float(pad)], dtype=np.float32)
                    warped_baselines.append(b_crop)
            if flat_htr_lines_2d:
                htr_flat_pts = np.concatenate(
                    [
                        np.concatenate([ln["top_pts"], ln["base_pts"], ln["bot_pts"], ln["end_pts"]], axis=0)
                        for ln in flat_htr_lines_2d
                    ],
                    axis=0,
                ).astype(np.float32)
                mapped_h = _map_points_through_2d_warp(htr_flat_pts, H, W, wparams) - np.array([float(pad), float(pad)], dtype=np.float32)
                mapped_h = mapped_h.reshape(len(flat_htr_lines_2d), 50, 2)
                for idx_h, ln in enumerate(flat_htr_lines_2d):
                    entry = dict(ln)
                    entry["top_pts"] = mapped_h[idx_h, 0:16]
                    entry["base_pts"] = mapped_h[idx_h, 16:32]
                    entry["bot_pts"] = mapped_h[idx_h, 32:48]
                    entry["end_pts"] = mapped_h[idx_h, 48:50]
                    if "glyph_points" in entry:
                        glyphs = entry["glyph_points"]
                        mapped_glyphs = _map_points_through_2d_warp(glyphs.reshape(-1, 2), H, W, wparams)
                        entry["glyph_points"] = mapped_glyphs.reshape(glyphs.shape) - np.float32(pad)
                    warped_htr_lines.append(entry)
            if cfg.return_char_map and raw_char_pts:
                pts_keep = []
                ids_keep = []
                for cx_p, cy_p, cid in raw_char_pts:
                    ix, iy = int(round(cx_p)), int(round(cy_p))
                    if 0 <= ix < W and 0 <= iy < H:
                        r_chk = 5
                        pa = alpha_ink[max(0, iy - r_chk) : min(H, iy + r_chk + 1), max(0, ix - r_chk) : min(W, ix + r_chk + 1)]
                        if pa.size > 0 and float(pa.max()) > 0.15:
                            pts_keep.append((cx_p, cy_p))
                            ids_keep.append(cid)
                if pts_keep:
                    mapped_c = _map_points_through_2d_warp(np.asarray(pts_keep, dtype=np.float32), H, W, wparams)
                    for idx_c in range(len(ids_keep)):
                        warped_char_pts.append(
                            (float(mapped_c[idx_c, 0]) - float(pad), float(mapped_c[idx_c, 1]) - float(pad), ids_keep[idx_c])
                        )
        else:
            R_warped, alpha_warped, dist_warped, gutter_shade, pmask_warped = _warp_curl_and_perspective(
                rng,
                R_page,
                alpha_ink,
                distractor,
                curl_resolved,
                page_mask=page_mask_full,
                allow_rot90=cfg.allow_curl_rot90,
            )
        R_crop = R_warped[sl_y, sl_x]
        alpha_gt = np.clip(alpha_warped[sl_y, sl_x], 0.0, 1.0).astype(np.float32)
        pos_a = alpha_gt[alpha_gt > 0.12]
        if pos_a.size > 0:
            p92 = float(np.percentile(pos_a, 92))
            if p92 < 0.86:
                alpha_gt = np.clip(alpha_gt / max(p92, 0.45), 0.0, 1.0)
        gutter_crop = gutter_shade[sl_y, sl_x]
        distractor_gt = np.clip(dist_warped[sl_y, sl_x], 0.0, 1.0).astype(np.float32)
        distractor_gt = distractor_gt * (alpha_gt < 0.08).astype(np.float32)
        page_mask_crop = np.clip(pmask_warped[sl_y, sl_x], 0.0, 1.0).astype(np.float32)

    # 11. Ground-truth centerline heatmap & final degraded RGB camera raster
    skip_skel = bool(htr_spec is not None and htr_spec.get("skip_skeleton", True))
    skel_gt = None if skip_skel else _compute_skeleton_heatmap(alpha_gt, sigma=0.85)
    low_contrast_ink = (pen_resolved == "faint_pencil") or (ink_name in ("light_blue", "pink_magenta", "pastel_purple"))
    raster_img = _apply_illumination_and_camera(
        rng,
        R_crop,
        gutter_crop,
        degrade_resolved,
        low_contrast=low_contrast_ink,
        stroke_scale=scale_resolved,
        hard_shadows=cfg.hard_shadows,
    )

    ink_ratio = float((alpha_gt > 0.25).mean())
    dist_ratio = float((distractor_gt > 0.25).mean())

    result: dict = {
        "raster": raster_img,
        "alpha_gt": alpha_gt,
        "skel_gt": skel_gt,
        "distractor_gt": distractor_gt,
        "page_mask": page_mask_crop,
        "config": asdict(cfg),
        "resolved": {
            "composition": composition_resolved,
            "fill_mode": fill_mode,
            "list_markers": list(markers.values()) if cfg.layout in ("list", "prose_list", "note_list") and fill_mode == cfg.layout else [],
            "page_size": f"{vis_w}x{vis_h}",
            "domain": domain_resolved,
            "source": source_desc,
            "pen": pen_resolved,
            "ink_color": ink_name,
            "stroke_scale": scale_resolved,
            "line_spacing_px": round(line_spacing, 1),
            "ruling": ruling_resolved,
            "bleed": bleed_resolved,
            "curl": curl_resolved,
            "clutter": clutter_resolved,
            "annotations": ann_resolved,
            "marginalia": "on" if marginalia_active else "off",
            "marginalia_count": int(marg_placed),
            "degrade": degrade_resolved,
            "page_3d": p3d_meta["page_3d"] if p3d_meta else "off",
            "bg_depth": p3d_meta["bg_depth"] if p3d_meta else "flat_2d",
            "page_3d_meta": p3d_meta,
            "ink_coverage_pct": round(ink_ratio * 100.0, 2),
            "distractor_coverage_pct": round(dist_ratio * 100.0, 2),
        },
    }
    if cfg.return_char_map:
        G_ch = 64
        cmap = np.zeros((len(SYNTH_CHAR_VOCAB), G_ch, G_ch), dtype=np.uint8)
        for wx, wy, cid in warped_char_pts:
            ix, iy = int(round(wx)), int(round(wy))
            if 0 <= ix < vis_w and 0 <= iy < vis_h:
                r_chk = 5
                pa = alpha_gt[max(0, iy - r_chk) : min(vis_h, iy + r_chk + 1), max(0, ix - r_chk) : min(vis_w, ix + r_chk + 1)]
                if pa.size > 0 and float(pa.max()) > 0.12:
                    gx = min(G_ch - 1, max(0, int((wx / float(max(vis_w, 1))) * G_ch)))
                    gy = min(G_ch - 1, max(0, int((wy / float(max(vis_h, 1))) * G_ch)))
                    cmap[cid, gy, gx] = 1
        result["char_map_gt"] = cmap
    if cfg.return_baselines:
        is_rtl = any(bool(b.get("rtl", False)) for b in warped_baselines)
        b_px, b_norm = _finalize_baselines(
            warped_baselines,
            vis_h=vis_h,
            vis_w=vis_w,
            page_mask_crop=page_mask_crop,
            alpha_gt=alpha_gt,
            line_spacing=line_spacing,
            is_two_page_spread=(composition_resolved == "two_page_spread" and spine_cx is not None),
            is_rtl=is_rtl,
            num_points=16,
        )
        result["baselines_px"] = b_px
        result["baselines_norm"] = b_norm
        result["reading_direction"] = "rtl" if is_rtl else "ltr"
        result["resolved"]["num_baselines"] = len(b_px)
        result["resolved"]["reading_direction"] = result["reading_direction"]
    if htr_spec is not None:
        htr_final = _finalize_htr_lines(
            warped_htr_lines,
            vis_h=vis_h,
            vis_w=vis_w,
            page_mask_crop=page_mask_crop,
            alpha_gt=alpha_gt,
        )
        result["htr_lines"] = htr_final
        result["resolved"]["num_htr_lines"] = len(htr_final)
        if (htr_spec.get("include_transcript") or cfg.crossouts != "off"
                or htr_spec.get("overcrop_rate") or htr_spec.get("mixed_token_rate")
                or htr_spec.get("disfluency_rate")):
            # An incomplete set of verified rows isn't suitable as a whole-page label.
            result["transcript"] = (
                "\n".join(line["text"] for line in htr_final if line["text"])
                if htr_final and len(htr_final) == len(raw_htr_lines) else None
            )
    return result


def _make_bleed_nonuniform_field(
    rng: np.random.Generator,
    H: int,
    W: int,
    strength: float,
) -> np.ndarray:
    """Multi-scale paper-soak non-uniformity (ink sinks harder in some strokes/patches than others)."""
    if strength <= 1e-4:
        return np.ones((H, W), dtype=np.float32)
    coarse = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=38.0)
    mid = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=12.0)
    field = 0.65 * (coarse / (float(coarse.std()) + 1e-6)) + 0.35 * (mid / (float(mid.std()) + 1e-6))
    norm = np.clip(0.5 + 0.32 * field, 0.0, 1.0)
    gain = (1.0 - strength) + strength * (0.12 + 1.55 * (norm ** 1.35))
    return gain.astype(np.float32)


def _render_heavy_bleed_layer(
    bleed_rng: np.random.Generator,
    H: int,
    W: int,
    line_ys: list[float],
    line_spacing: float,
    stroke_px: float,
    scale_resolved: str,
    domain_resolved: str,
    R_base: np.ndarray,
    fg_contrast: float,
    is_pure_negative: bool,
    pad: int = 0,
    page_box: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render physically realistic thin-paper verso / next-sheet bleed-through absorbance.

    Directly models real spiral-notebook bleed-through:
    - Same-ruled-grid mirrored verso (sitting on the exact same ruled lines as short
      foreground rows and empty rows above/below)
    - Offset mirrored verso (independent spacing/offset)
    - Unmirrored next-sheet show-through from the page underneath
    - Optional faint mirrored footer/URL watermark
    - Calibrated in perceptual sRGB contrast relative to the true foreground ink contrast
      so bleed-through is crisp and realistic yet unambiguously fainter/softer than foreground.
    """
    if is_pure_negative:
        reg_mode = str(bleed_rng.choice(["same_grid_verso", "offset_verso"], p=[0.65, 0.35]))
    else:
        reg_mode = str(
            bleed_rng.choice(
                ["same_grid_verso", "offset_verso", "next_sheet_unmirrored"],
                p=[0.68, 0.18, 0.14],
            )
        )
    if reg_mode == "same_grid_verso" and line_ys:
        y_shift = float(bleed_rng.uniform(-2.2, 2.2))
        bleed_ys = [
            float(y) + y_shift + float(bleed_rng.uniform(-1.1, 1.1))
            for y in line_ys
            if 6.0 <= float(y) + y_shift <= float(H - 6)
        ]
    else:
        sp = line_spacing * float(bleed_rng.uniform(0.86, 1.16))
        y0 = float(bleed_rng.uniform(8.0, 28.0))
        bleed_ys = [y0 + k * sp for k in range(max(4, int((H - y0) / max(12.0, sp)) + 1))]

    # Verso script matches foreground mostly (Hebrew handwritten verso on Hebrew notebooks)
    if domain_resolved in ("hebrew_hand", "hebrew_all", "pure_negative"):
        verso_domain = "hebrew_hand" if bleed_rng.random() < 0.84 else "multiscript"
    elif domain_resolved in ("multiscript", "exotic_scripts", "math_notes"):
        verso_domain = "multiscript" if bleed_rng.random() < 0.72 else "hebrew_hand"
    else:
        verso_domain = "hebrew_hand" if bleed_rng.random() < 0.65 else "multiscript"

    # Build optional short-line verso layout (after fliplr, right-aligned verso stubs land on the LEFT!)
    verso_short_cfg: dict | None = None
    if bleed_rng.random() < 0.45 and len(bleed_ys) >= 4:
        verso_short_cfg = {
            "rng": bleed_rng,
            "x_bounds": (float(pad + 18), float(W - pad - 18)),
            "spread_mid_x": None,
            "list_mode": bool(bleed_rng.random() < 0.55),
        }

    if bleed_rng.random() < 0.82:
        bleed_alpha, _, _ = _draw_font_foreground(
            bleed_rng,
            H,
            W,
            bleed_ys,
            line_spacing,
            verso_domain,
            hang_on_line=False,
            stroke_scale=scale_resolved,
            short_line_cfg=verso_short_cfg,
        )
    else:
        bleed_alpha = _draw_asemic_foreground(bleed_rng, H, W, bleed_ys, line_spacing, stroke_px)

    # Optionally mask verso to a realistic partial block (e.g. left/bottom/middle region) so not every page is 100% covered
    if bleed_rng.random() < 0.38:
        cov_kind = str(bleed_rng.choice(["lower", "upper", "band", "left_heavy"]))
        vmask = np.zeros((H, W), dtype=np.float32)
        if cov_kind == "lower":
            y_cut = int(round(H * float(bleed_rng.uniform(0.22, 0.52))))
            vmask[y_cut:, :] = 1.0
        elif cov_kind == "upper":
            y_cut = int(round(H * float(bleed_rng.uniform(0.50, 0.82))))
            vmask[:y_cut, :] = 1.0
        elif cov_kind == "band":
            ya = int(round(H * float(bleed_rng.uniform(0.10, 0.35))))
            yb = int(round(H * float(bleed_rng.uniform(0.65, 0.92))))
            vmask[ya:yb, :] = 1.0
        else:
            # Right side before fliplr -> becomes left side after fliplr
            x_cut = int(round(W * float(bleed_rng.uniform(0.28, 0.58))))
            vmask[:, x_cut:] = 1.0
        bleed_alpha = bleed_alpha * vmask

    # Optional faint mirrored printed footer / website URL (like www.tipulit.co.il showing through)
    if bleed_rng.random() < 0.24:
        url_pool = ["www.tipulit.co.il", "www.mahberet.co.il", "www.notes.org.il", "PAGE 14  |  NOTEBOOK"]
        url_txt = str(url_pool[int(bleed_rng.integers(0, len(url_pool)))])
        f_sz = max(11, int(round(line_spacing * float(bleed_rng.uniform(0.32, 0.46)))))
        try:
            u_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", f_sz)
        except Exception:
            u_font = ImageFont.load_default()
        u_img = Image.new("L", (W, H), 0)
        u_dr = ImageDraw.Draw(u_img)
        top_m, bot_m, left_m, right_m = page_box if page_box is not None else (0.04, 0.04, 0.04, 0.04)
        vis_h_est = max(128, H - 2 * pad)
        vis_w_est = max(128, W - 2 * pad)
        uy = (
            int(round(pad + vis_h_est * (1.0 - bot_m - float(bleed_rng.uniform(0.03, 0.07)))))
            if bleed_rng.random() < 0.72
            else int(round(pad + vis_h_est * (top_m + float(bleed_rng.uniform(0.02, 0.05)))))
        )
        ux = int(round(pad + vis_w_est * float(bleed_rng.uniform(left_m + 0.10, max(left_m + 0.12, 0.65 - right_m)))))
        u_dr.text((ux, max(4, min(H - f_sz - 4, uy))), url_txt, font=u_font, fill=215)
        bleed_alpha = np.maximum(bleed_alpha, np.asarray(u_img, dtype=np.float32) / 255.0)

    # Mirror horizontally for verso (reverse side of same sheet); keep unmirrored for next-sheet show-through.
    # Regime-dependent paper-transmission physics (ORLI v7):
    # - On dark-ink pages (fg_contrast >= 0.34), real thin-paper spiral-notebook verso bleed is predominantly
    #   CRISP and UNIFORM (72% crisp_verso: sigma_b 0.35-0.90, nonunif 0.0-0.22, 24-44% of fg_contrast),
    #   clearly separated by page-relative contrast (2.3-4x fainter) + mirrored script. Remaining 28% keep
    #   diffused/blotchy soak for thicker papers.
    # - On pure-negative, faint-pencil (fg_contrast < 0.34), or unmirrored next-sheet pages (no strong dark
    #   anchor), keep human-calibrated diffused + non-uniform physics so bleed stays distinguishable from faint ink.
    crisp_verso = False
    if reg_mode != "next_sheet_unmirrored":
        bleed_alpha = np.fliplr(bleed_alpha)
        dx = int(bleed_rng.integers(-12, 13))
        if dx != 0:
            shifted = np.zeros_like(bleed_alpha)
            if dx > 0:
                shifted[:, dx:] = bleed_alpha[:, :-dx]
            else:
                shifted[:, :dx] = bleed_alpha[:, -dx:]
            bleed_alpha = shifted
        if is_pure_negative:
            sigma_b = float(bleed_rng.uniform(1.45, 2.45))
        elif fg_contrast >= 0.34 and bleed_rng.random() < 0.72:
            crisp_verso = True
            sigma_b = float(bleed_rng.uniform(0.35, 0.90))
        else:
            sigma_b = float(bleed_rng.uniform(1.15, 2.20))
    else:
        dx = int(bleed_rng.integers(-18, 19))
        dy = int(bleed_rng.integers(-10, 11))
        shifted = np.zeros_like(bleed_alpha)
        sy0 = max(0, dy)
        sy1 = min(H, H + dy)
        sx0 = max(0, dx)
        sx1 = min(W, W + dx)
        shifted[sy0:sy1, sx0:sx1] = bleed_alpha[sy0 - dy : sy1 - dy, sx0 - dx : sx1 - dx]
        bleed_alpha = shifted
        # Next-sheet show-through passes through a full sheet + air gap -> always visibly softer
        sigma_b = float(bleed_rng.uniform(1.75, 2.65))

    bleed_alpha = gaussian_filter(bleed_alpha, sigma=sigma_b)
    if crisp_verso:
        nonunif_strength = float(bleed_rng.uniform(0.0, 0.22))
    elif is_pure_negative or reg_mode == "next_sheet_unmirrored":
        nonunif_strength = float(bleed_rng.uniform(0.55, 0.80))
    else:
        nonunif_strength = float(bleed_rng.uniform(0.45, 0.78))
    if nonunif_strength > 0.02:
        bleed_alpha = bleed_alpha * _make_bleed_nonuniform_field(bleed_rng, H, W, nonunif_strength)
    nz = bleed_alpha[bleed_alpha > 0.06]
    if nz.size < 20:
        return np.zeros((H, W, 3), dtype=np.float32), np.zeros((H, W), dtype=np.float32)

    p90 = float(np.percentile(nz, 90))
    p_srgb = float(np.median(np.power(np.clip(R_base, 1e-4, 1.0), 1.0 / 2.2)))

    if is_pure_negative:
        target_c = float(bleed_rng.uniform(0.06, 0.14))
    else:
        if reg_mode == "next_sheet_unmirrored":
            ratio = float(bleed_rng.uniform(0.18, 0.36))
        elif fg_contrast < 0.25:
            ratio = float(bleed_rng.uniform(0.18, 0.42))
        elif crisp_verso:
            ratio = float(bleed_rng.uniform(0.24, 0.44))
        else:
            # 15% hard-end tail up to 0.56 only when paper diffusion + blotchiness clearly separate it
            if sigma_b >= 1.60 and nonunif_strength >= 0.60 and bleed_rng.random() < 0.15:
                ratio = float(bleed_rng.uniform(0.45, 0.56))
            else:
                ratio = float(bleed_rng.uniform(0.20, 0.46))
        target_c = float(np.clip(ratio * max(0.14, fg_contrast), 0.035, 0.24))
    target_c = min(target_c, max(0.04, p_srgb - 0.14))

    ratio_lin = max(0.05, ((p_srgb - target_c) / max(0.16, p_srgb)) ** 2.2)
    od = float(-np.log(ratio_lin) / max(0.12, p90))
    od = float(np.clip(od, 0.12, 2.20))

    # Realistic ink hue transmitted through thin paper pulp
    tint_choice = int(bleed_rng.choice([0, 1, 2, 3], p=[0.45, 0.30, 0.15, 0.10]))
    tints = (
        np.array([1.08, 0.95, 0.72], dtype=np.float32),  # blue-grey ballpoint verso (most common!)
        np.array([0.90, 0.92, 0.96], dtype=np.float32),  # neutral graphite / black gel
        np.array([0.80, 0.88, 0.98], dtype=np.float32),  # warm grey / sepia
        np.array([1.14, 0.96, 0.68], dtype=np.float32),  # indigo / navy gel
    )
    k_unit = tints[tint_choice]
    k_bleed = (k_unit / float(np.mean(k_unit))) * od
    absorb_bleed = bleed_alpha[:, :, None] * k_bleed[None, None, :]
    bleed_dist = (bleed_alpha * od > 0.04).astype(np.float32)
    return absorb_bleed, bleed_dist


def generate_full_page(
    config: SynthConfig | None = None,
    page_w: int | None = None,
    page_h: int | None = None,
    *,
    htr_spec: dict | None = None,
) -> dict:
    """Synthesize a full-page document scene (e.g. 640x896..896x640) ready for multi-tile slicing."""
    cfg = (config or SynthConfig(composition="auto")).validate()
    rng = np.random.default_rng(cfg.seed)

    if cfg.crossouts != "off":
        if (cfg.domain != "hebrew_hand" or cfg.layout != "off" or cfg.marginalia != "off"
                or cfg.composition in ("two_page_spread", "digital_screen")):
            raise ValueError("Crossouts require single-page Hebrew handwriting without structured layout or marginalia")
        if htr_spec is None:
            htr_spec = _default_htr_spec(cfg.seed)
        elif not _is_regular_oh_handwriting_font(htr_spec["font_archive_path"]):
            raise ValueError("Crossouts require a regular OH Hebrew handwriting face")

    if cfg.composition in ("auto", "patch"):
        comp_resolved = "full_dense" if cfg.crossouts != "off" else str(
            rng.choice(
                ["page_on_surround", "sparse_partial", "full_dense", "two_page_spread", "digital_screen"],
                p=[0.30, 0.20, 0.30, 0.12, 0.08],
            )
        )
    else:
        comp_resolved = cfg.composition

    if page_w is None or page_h is None:
        if comp_resolved == "two_page_spread":
            sizes = [(896, 640), (960, 672), (832, 576)]
        elif comp_resolved == "digital_screen":
            sizes = [(640, 896), (704, 960), (768, 1024)]
        else:
            sizes = [(640, 896), (704, 960), (768, 1024), (896, 640)]
        if cfg.layout != "off":
            sizes = [(768, 768)] if cfg.layout == "note" else [(640, 896), (704, 960), (768, 1024)]
        vis_w, vis_h = sizes[int(rng.integers(0, len(sizes)))]
    else:
        vis_w, vis_h = int(page_w), int(page_h)

    min_dim = max(384, cfg.size)
    vis_w = max(vis_w, min_dim)
    vis_h = max(vis_h, min_dim)
    return _render_scene(cfg, rng, vis_h=vis_h, vis_w=vis_w, composition_resolved=comp_resolved, htr_spec=htr_spec)


def slice_page_tiles(
    page: dict,
    tile_size: int = 384,
    n_tiles: int = 6,
    seed: int | None = None,
    allow_rot90: bool = True,
    roles: list[str] | None = None,
) -> list[dict]:
    """Slice ``n_tiles`` diverse ``tile_size x tile_size`` training crops from a full synthetic page.

    Stratified crop roles naturally expose the model to every real tiling geometry:
    - ``surround_boundary``: 40-92% surround (carpet/fabric/floral) + paper edge (fixes wild_19 top!)
    - ``sparse_edge``: 65-95% blank paper + 1-2 thin lines near an edge (fixes wild_19 bottom & wild_07!)
    - ``hard_negative``: 0%-ink tile (100% carpet, blank ruled/grid paper, or UI chrome)
    - ``text_anchor``: ink-centered interior tile
    - ``random`` / ``random_rot``: uniform random crop (with optional 90°/180°/270° rotation)
    """
    raster_full = np.asarray(page["raster"], dtype=np.uint8)
    alpha_full = page["alpha_gt"]
    skel_full = page["skel_gt"]
    dist_full = page["distractor_gt"]
    pmask_full = page.get("page_mask", np.ones_like(alpha_full, dtype=np.float32))

    H, W = alpha_full.shape
    ts = int(tile_size)
    if H < ts or W < ts:
        raise ValueError(f"Page ({W}x{H}) smaller than tile_size={ts}")

    rng = np.random.default_rng(seed if seed is not None else int(page.get("config", {}).get("seed", 42)) ^ 0x5A17)
    max_y = H - ts
    max_x = W - ts

    # Precompute lightweight 16x downsampled occupancy grids for fast O(1) candidate scoring
    ink_bin = (alpha_full > 0.25).astype(np.float32)
    sur_bin = (pmask_full < 0.5).astype(np.float32)
    dist_bin = (dist_full > 0.25).astype(np.float32)

    # Integral images (summed-area tables) for exact O(1) tile fraction queries!
    def _sat(m: np.ndarray) -> np.ndarray:
        s = np.zeros((H + 1, W + 1), dtype=np.float64)
        s[1:, 1:] = m.cumsum(axis=0).cumsum(axis=1)
        return s

    sat_ink = _sat(ink_bin)
    sat_sur = _sat(sur_bin)
    sat_dist = _sat(dist_bin)
    area = float(ts * ts)

    def _frac(sat: np.ndarray, y0: int, x0: int) -> float:
        y1, x1 = y0 + ts, x0 + ts
        return float((sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]) / area)

    has_ink = float(sat_ink[H, W]) > 40.0
    has_sur = float(sat_sur[H, W]) > 0.04 * H * W
    ink_coords = np.argwhere(ink_bin > 0.5) if has_ink else np.empty((0, 2), dtype=np.int64)

    if roles is None:
        default_cycle = ["random", "text_anchor", "surround_boundary", "sparse_edge", "hard_negative", "random_rot"]
        roles = [default_cycle[i % len(default_cycle)] for i in range(max(1, int(n_tiles)))]

    def _pick_box(role: str) -> tuple[int, int, str]:
        # Sample a small candidate pool (48 random boxes) and pick the best match for the role
        cand_y = rng.integers(0, max_y + 1, size=48) if max_y > 0 else np.zeros(48, dtype=np.int64)
        cand_x = rng.integers(0, max_x + 1, size=48) if max_x > 0 else np.zeros(48, dtype=np.int64)

        if role == "surround_boundary" and has_sur:
            # Prefer tiles with 45-92% surround (matches wild_19 top tile row!)
            best = None
            best_score = -1e9
            for y0, x0 in zip(cand_y, cand_x):
                sf = _frac(sat_sur, int(y0), int(x0))
                if 0.35 <= sf <= 0.96:
                    # Target peak around 0.70 surround
                    sc = -abs(sf - 0.70)
                    if sc > best_score:
                        best_score = sc
                        best = (int(y0), int(x0))
            if best is not None:
                return best[0], best[1], "surround_boundary"

        if role == "sparse_edge" and has_ink:
            # Prefer tiles with small positive ink fraction (0.2% - 3.5%) on mostly blank paper (wild_19 bottom & wild_07!)
            best = None
            best_score = -1e9
            for y0, x0 in zip(cand_y, cand_x):
                inf = _frac(sat_ink, int(y0), int(x0))
                sf = _frac(sat_sur, int(y0), int(x0))
                if 0.0015 <= inf <= 0.036 and sf < 0.55:
                    sc = -abs(inf - 0.012) - 0.2 * sf
                    if sc > best_score:
                        best_score = sc
                        best = (int(y0), int(x0))
            if best is not None:
                return best[0], best[1], "sparse_edge"

        if role == "hard_negative":
            # Prefer 0%-ink tiles with real non-ink visual structure (100% carpet, blank grid/rules, UI chrome)
            best = None
            best_score = -1e9
            for y0, x0 in zip(cand_y, cand_x):
                inf = _frac(sat_ink, int(y0), int(x0))
                if inf < 0.0003:
                    df = _frac(sat_dist, int(y0), int(x0))
                    sf = _frac(sat_sur, int(y0), int(x0))
                    sc = df + 0.5 * sf
                    if sc > best_score:
                        best_score = sc
                        best = (int(y0), int(x0))
            if best is not None:
                return best[0], best[1], "hard_negative"

        if role == "text_anchor" and len(ink_coords) > 0:
            pt = ink_coords[int(rng.integers(0, len(ink_coords)))]
            jy = int(rng.integers(-ts // 3, ts // 3 + 1))
            jx = int(rng.integers(-ts // 3, ts // 3 + 1))
            y0 = int(np.clip(int(pt[0]) - ts // 2 + jy, 0, max_y))
            x0 = int(np.clip(int(pt[1]) - ts // 2 + jx, 0, max_x))
            return y0, x0, "text_anchor"

        return int(cand_y[0]), int(cand_x[0]), "random"

    tiles: list[dict] = []
    base_cfg = dict(page.get("config", {}))
    base_res = dict(page.get("resolved", {}))
    for role in roles:
        y0, x0, actual_role = _pick_box(role)
        r_crop = raster_full[y0 : y0 + ts, x0 : x0 + ts].copy()
        a_crop = alpha_full[y0 : y0 + ts, x0 : x0 + ts].copy()
        s_crop = skel_full[y0 : y0 + ts, x0 : x0 + ts].copy()
        d_crop = dist_full[y0 : y0 + ts, x0 : x0 + ts].copy()

        rot_k = 0
        if allow_rot90 and role == "random_rot" and rng.random() < 0.40:
            rot_k = int(rng.integers(1, 4))
            r_crop = np.ascontiguousarray(np.rot90(r_crop, k=rot_k))
            a_crop = np.ascontiguousarray(np.rot90(a_crop, k=rot_k))
            s_crop = np.ascontiguousarray(np.rot90(s_crop, k=rot_k))
            d_crop = np.ascontiguousarray(np.rot90(d_crop, k=rot_k))

        ink_ratio = float((a_crop > 0.25).mean())
        dist_ratio = float((d_crop > 0.25).mean())
        res = dict(base_res)
        res.update(
            {
                "crop_role": actual_role,
                "crop_box": f"{x0},{y0}+{ts}",
                "rot90": rot_k * 90,
                "ink_coverage_pct": round(ink_ratio * 100.0, 2),
                "distractor_coverage_pct": round(dist_ratio * 100.0, 2),
            }
        )
        tiles.append(
            {
                "raster": Image.fromarray(r_crop, mode="RGB"),
                "alpha_gt": a_crop,
                "skel_gt": s_crop,
                "distractor_gt": d_crop,
                "config": base_cfg,
                "resolved": res,
            }
        )
    return tiles


def generate_patch(config: SynthConfig | None = None) -> dict:
    """Synthesize one training/inspection patch and return images + exact targets + metadata.

    When ``config.composition == "patch"`` (default), renders directly at ``size x size`` for fast
    deterministic single-patch inspection. When ``config.composition`` is ``"auto"`` or a full-page
    layout (e.g. ``"page_on_surround"``, ``"sparse_partial"``, ``"two_page_spread"``), synthesizes
    a full page and returns one representative ``size x size`` tile slice.
    """
    cfg = (config or SynthConfig()).validate()
    if cfg.composition == "patch":
        if cfg.crossouts != "off":
            raise ValueError("Crossouts are rendered on full Hebrew pages; use generate_full_page")
        rng = np.random.default_rng(cfg.seed)
        res = _render_scene(cfg, rng, vis_h=cfg.size, vis_w=cfg.size, composition_resolved="patch")
        res.pop("page_mask", None)
        return res

    page = generate_full_page(cfg)
    role_map = {
        "page_on_surround": ["surround_boundary"],
        "sparse_partial": ["sparse_edge"],
        "two_page_spread": ["random"],
        "full_dense": ["random"],
        "digital_screen": ["random"],
    }
    comp_res = str(page["resolved"].get("composition", "full_dense"))
    roles = role_map.get(comp_res, ["random"])
    if cfg.domain == "pure_negative":
        roles = ["hard_negative"]
    return slice_page_tiles(page, tile_size=cfg.size, n_tiles=1, seed=cfg.seed ^ 0x1357, allow_rot90=False, roles=roles)[0]


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def list_in_the_wild_samples(wild_dir: Path | None = None) -> list[dict[str, object]]:
    """Return local in-the-wild contributor sample metadata + paths (from manifest.json or directory scan)."""
    wdir = Path(wild_dir) if wild_dir is not None else IN_THE_WILD_DIR
    if not wdir.is_dir():
        return []
    manifest_path = wdir / "manifest.json"
    entries: list[dict[str, object]] = []
    seen_files: set[str] = set()
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in data.get("samples", []):
                fname = str(item.get("filename", ""))
                fpath = wdir / fname
                if fname and fpath.is_file() and fpath.resolve() != REAL_PAGE.resolve():
                    seen_files.add(fname)
                    rec = dict(item)
                    rec["path"] = fpath
                    entries.append(rec)
        except Exception:
            pass
    for p in sorted(wdir.iterdir()):
        if p.name.startswith("."):
            continue
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS and p.name not in seen_files and p.resolve() != REAL_PAGE.resolve():
            entries.append(
                {
                    "id": p.stem,
                    "filename": p.name,
                    "path": p,
                }
            )
    return entries


def list_real_sources(wild_dir: Path | None = None) -> list[dict[str, object]]:
    """List selectable real-world comparison pages (0_p1.jpg + local in_the_wild samples)."""
    sources: list[dict[str, object]] = []
    if REAL_PAGE.is_file():
        sources.append(
            {
                "id": "0_p1",
                "label": "0_p1.jpg (baseline notebook)",
                "filename": REAL_PAGE.name,
                "path": REAL_PAGE,
            }
        )
    for item in list_in_the_wild_samples(wild_dir):
        decade = item.get("decade_written") or ""
        ext = item.get("doc_ext") or ""
        leg = item.get("legibility_score")
        bits = [b for b in (decade, ext, f"leg={leg}" if leg is not None else "") if b]
        suffix = f" ({', '.join(bits)})" if bits else ""
        sources.append(
            {
                "id": str(item["id"]),
                "label": f"{item['id']}: {item['filename']}{suffix}",
                "filename": str(item["filename"]),
                "decade_written": decade,
                "doc_ext": ext,
                "legibility_score": leg,
                "path": item["path"],
            }
        )
    return sources


def sample_real_page_crop_with_meta(
    seed: int = 0,
    size: int = 384,
    source: str = "0_p1",
    wild_dir: Path | None = None,
) -> tuple[Image.Image, dict[str, object]] | None:
    """Return a matching-size real reference crop + source metadata from 0_p1.jpg or in_the_wild/."""
    sources = list_real_sources(wild_dir)
    if not sources:
        return None
    rng = np.random.default_rng(seed)
    chosen: dict[str, object] | None = None
    if source in ("random_wild", "wild"):
        wild_only = [s for s in sources if s["id"] != "0_p1"]
        pool = wild_only or sources
        chosen = pool[int(rng.integers(0, len(pool)))]
    elif source == "any":
        chosen = sources[int(rng.integers(0, len(sources)))]
    else:
        chosen = next((s for s in sources if s["id"] == source), None) or sources[0]

    img = Image.open(Path(chosen["path"])).convert("RGB")
    w, h = img.size
    cw, ch = min(size, w), min(size, h)
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    crop = img.crop((x0, y0, x0 + cw, y0 + ch))
    if crop.size != (size, size):
        crop = crop.resize((size, size), Image.Resampling.LANCZOS)
    meta = {
        "source_id": chosen["id"],
        "label": chosen["label"],
        "filename": chosen["filename"],
        "crop_box": [x0, y0, x0 + cw, y0 + ch],
        "orig_size": [w, h],
    }
    return crop, meta


def sample_real_page_crop(
    seed: int = 0,
    size: int = 384,
    source: str = "0_p1",
    wild_dir: Path | None = None,
) -> Image.Image | None:
    """Return a matching-size real reference crop from 0_p1.jpg (or an in_the_wild page) for side-by-side realism checks."""
    out = sample_real_page_crop_with_meta(seed=seed, size=size, source=source, wild_dir=wild_dir)
    return out[0] if out is not None else None
