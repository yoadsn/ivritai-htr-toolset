"""Physics-based single-line RTL Hebrew handwriting HTR dataset generator.

Extracts exact-GT single-line cutouts directly from full degraded ``document_synth`` pages
(real pen physics, notebook rulings, crisp+diffused thin-paper verso bleed, elastic baseline
curvature, 2D curl, 3D page warp, uneven lighting, and camera degradation) while enforcing:
  - Strict writer-disjoint train/validation split matching ``alignheb`` seed-731 (92 train / 20 held-out).
  - Exact RTL visual layout via Pillow ``Layout.BASIC`` (zero RAQM dependency).
  - Zero synthetic random niqqud, zero untracked markers, zero clipped/occluded words.
  - Rich Hebrew text diversity mixing real Hebrew Wikipedia prose, ``HEBREW_WORDS``, and
    rare/final-letter-balanced sampling.
  - Full-page HTR metadata retention so full-page HTR export is trivial later.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import lru_cache, partial
import hashlib
import html
import io
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
import tarfile
import time
from typing import Any
import urllib.request

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from document_synth.crossouts import CROSSOUT_MODES
from document_synth.htr_font import HtrFont, glyph_issue
from document_synth.overcrops import DEFAULT_OVERCROP_RATE, measure_overcrop
from document_synth.synth import (
    HEBREW_WORDS,
    SynthConfig,
    _font_char_blacklist,
    _hebrew_font_bytes,
    _hebrew_font_catalog,
    _htr_word_to_visual,
    _is_regular_oh_handwriting_font,
    _load_pil_font,
    _printed_hebrew_fonts,
    generate_full_page,
)

HEBREW_LETTERS: str = "אבגדהוזחטיךכלםמןנסעףפץצקרשת"
HEBREW_LETTER_SET: frozenset[str] = frozenset(HEBREW_LETTERS)
FINAL_AND_RARE_LETTERS: frozenset[str] = frozenset("ךםןףץטזצגסעפכ")
SAFE_PUNCT: str = ".,?!:-\"'()"
SAFE_PUNCT_SET: frozenset[str] = frozenset(SAFE_PUNCT)
HTR_FONT_CHARS = HEBREW_LETTERS + "0123456789" + SAFE_PUNCT + "׳״"
MIXED_TOKEN_RATE = 0.003
ASCII_DIGITS = frozenset("0123456789")
CORPUS_TEXT_CHARS = HEBREW_LETTER_SET | ASCII_DIGITS
CORPUS_TOKEN_CHARS = CORPUS_TEXT_CHARS | SAFE_PUNCT_SET
_DECIMAL_POINT_RE = re.compile(r"(?<=[0-9])\.(?=[0-9])")

_NIQQUD_RE = re.compile(r"[\u0591-\u05c7\u200b-\u200f\u202a-\u202e\ufeff]")
_NORM_TRANS = str.maketrans(
    {
        "׳": "'",
        "״": '"',
        "“": '"',
        "”": '"',
        "„": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "־": "-",
    }
)
# Pure-RTL Hebrew token validator:
# - optional single opening quote/paren (paired within same token for safety!)
# - Hebrew letters with optional single internal geresh/gershayim or hyphen joining Hebrew parts
# - optional single trailing punctuation mark (.,?!:)
_SINGLE_TOKEN_RE = re.compile(
    r'^(?:(?:\([א-ת]{2,}(?:-[א-ת]{2,})?\))|(?:"[א-ת]{2,}(?:-[א-ת]{2,})?")|(?:[א-ת]+(?:["\'-][א-ת]+)?[.,?!:]?)|(?:[א-ת]{1,3}\'))$'
)


# ---------------------------------------------------------------------------
# Writer-disjoint curated OH Hebrew handwriting font catalog (matches alignheb)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def eligible_hebrew_fonts() -> tuple[dict[str, Any], ...]:
    """Return one verified regular OH handwriting font per writer with full 27-letter coverage.

    Matches ``alignheb.control.eligible_fonts()`` exactly without importing ``alignheb``.
    """
    hand, _ = _hebrew_font_catalog()
    selected: dict[str, dict[str, Any]] = {}
    needed_ords = {ord(c) for c in HEBREW_LETTERS}

    for idx, archive_path in enumerate(hand):
        p = PurePosixPath(archive_path)
        writer = p.parent.name.lower()
        if not _is_regular_oh_handwriting_font(archive_path):
            continue
        if writer in selected:
            continue
        bl = _font_char_blacklist(archive_path)
        if bl & HEBREW_LETTER_SET:
            continue
        try:
            data = _hebrew_font_bytes(archive_path)
            tt = TTFont(io.BytesIO(data), lazy=True)
            try:
                cmap = set((tt.getBestCmap() or {}).keys())
            finally:
                tt.close()
        except Exception:
            continue
        if not needed_ords <= cmap:
            continue
        supported_punct = frozenset(c for c in SAFE_PUNCT if ord(c) in cmap and c not in bl)
        selected[writer] = {
            "id": str(idx),
            "label": p.stem,
            "writer": writer,
            "path": archive_path,
            "blacklist": "".join(sorted(bl)),
            "supported_punct": "".join(sorted(supported_punct)),
            "mixed_token_chars": "".join(c for c in "0123456789-׳'" if ord(c) in cmap and c not in bl),
        }
    return tuple(selected.values())


@lru_cache(maxsize=256)
def _usable_htr_glyphs(path: str) -> frozenset[str]:
    data = _hebrew_font_bytes(path)
    with TTFont(io.BytesIO(data), lazy=True) as tt:
        cmap = tt.getBestCmap() or {}
    font = _load_pil_font(data, 48, layout_engine=ImageFont.Layout.BASIC)
    blacklist = _font_char_blacklist(path)
    return frozenset(c for c in HTR_FONT_CHARS if not glyph_issue(font, cmap, blacklist, c))


@lru_cache(maxsize=8)
def _glyph_donors(train_paths: tuple[str, ...], heldout_paths: tuple[str, ...]) -> dict[str, str]:
    donors = {}
    for path in (*sorted(train_paths), *sorted(heldout_paths)):
        try:
            usable = _usable_htr_glyphs(path)
        except (OSError, ValueError):
            continue
        for char in HTR_FONT_CHARS:
            if char in usable:
                donors.setdefault(char, path)
        if len(donors) == len(HTR_FONT_CHARS):
            break
    return donors


def split_writer_fonts(seed: int = 731, heldout_count: int = 20) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic writer-disjoint split identical to ``alignheb.encoder.split_fonts()``."""
    fonts = sorted(eligible_hebrew_fonts(), key=lambda f: f["path"])
    if len(fonts) <= heldout_count:
        raise ValueError(f"Not enough eligible fonts ({len(fonts)}) for heldout_count={heldout_count}")
    rng = random.Random(seed)
    rng.shuffle(fonts)
    train, heldout = fonts[heldout_count:], fonts[:heldout_count]
    donors = _glyph_donors(tuple(f["path"] for f in train), tuple(f["path"] for f in heldout))
    return ([dict(f, glyph_donors=donors) for f in train],
            [dict(f, glyph_donors=donors) for f in heldout])


@lru_cache(maxsize=1)
def default_glyph_donors() -> dict[str, str]:
    if len(eligible_hebrew_fonts()) <= 20:
        return _glyph_donors(tuple(f["path"] for f in eligible_hebrew_fonts()), ())
    train, _ = split_writer_fonts()
    return train[0]["glyph_donors"]


def htr_font_with_fallback(font, primary_path: str, donors: dict[str, str]):
    usable = _usable_htr_glyphs(primary_path)
    missing = {char: path for char, path in donors.items() if char not in usable}
    faces = {
        path: _load_pil_font(_hebrew_font_bytes(path), font.size, layout_engine=ImageFont.Layout.BASIC)
        for path in set(missing.values())
    }
    return HtrFont(font, {char: faces[path] for char, path in missing.items()}) if missing else font


# ---------------------------------------------------------------------------
# Rich Hebrew text corpus: Wikipedia prose + HEBREW_WORDS + rare/final balance
# ---------------------------------------------------------------------------

def clean_hebrew_token(tok: str) -> str | None:
    """Normalize and strictly validate a single pure-RTL Hebrew token (zero Latin/digits/niqqud)."""
    t = _NIQQUD_RE.sub("", tok).translate(_NORM_TRANS).strip()
    if not t:
        return None
    if not _SINGLE_TOKEN_RE.match(t):
        return None
    # Require at least one Hebrew letter
    if not any(c in HEBREW_LETTER_SET for c in t):
        return None
    # Verify all characters are strictly Hebrew letters or safe punctuation
    if not all(c in HEBREW_LETTER_SET or c in SAFE_PUNCT_SET for c in t):
        return None
    # Avoid orphan quotes/parens
    if t.count("(") != t.count(")"):
        return None
    if t.startswith('"') != t.endswith('"') and t.count('"') == 1:
        # Allow internal gershayim (e.g. צה"ל) only when between Hebrew letters
        pos = t.index('"')
        if pos == 0 or pos == len(t) - 1:
            return None
    return t


def extract_clean_hebrew_spans(raw_text: str, min_words: int = 4, max_words: int = 24) -> list[str]:
    """Split raw Hebrew Wikipedia text into contiguous clean pure-RTL Hebrew prose spans."""
    text = _NIQQUD_RE.sub("", raw_text).translate(_NORM_TRANS)
    spans: list[str] = []
    # Split on newlines and sentence breaks while preserving sentence-final punctuation on the last word
    for para in text.splitlines():
        para = para.strip()
        if len(para) < 20 or para.startswith(("=", "*", "|", "{", "}")):
            continue
        cur: list[str] = []
        for raw_tok in para.split():
            ct = clean_hebrew_token(raw_tok)
            if ct is None:
                if len(cur) >= min_words:
                    spans.append(" ".join(cur))
                cur = []
                continue
            cur.append(ct)
            if len(cur) >= max_words or (len(cur) >= min_words + 4 and ct[-1] in ".?!"):
                spans.append(" ".join(cur))
                cur = []
        if len(cur) >= min_words:
            spans.append(" ".join(cur))
    return spans


def fetch_hewiki_corpus(
    cache_path: Path,
    *,
    num_articles: int = 2500,
    max_workers: int = 8,
    verbose: bool = True,
) -> Path:
    """Download and clean a slice of Hebrew Wikipedia via HF datasets-server into a local text cache."""
    if cache_path.is_file() and cache_path.stat().st_size > 100_000:
        if verbose:
            print(f"[Corpus] Reusing cached Hebrew Wikipedia corpus: {cache_path}", flush=True)
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    batch_size = 100
    offsets = list(range(0, num_articles, batch_size))

    def _fetch_batch(off: int) -> list[str]:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=wikimedia/wikipedia&config=20231101.he&split=train&offset={off}&length={batch_size}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ivritai-htr-toolset/1.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return [str(r["row"].get("text", "")) for r in payload.get("rows", [])]
            except Exception:
                if attempt == 2:
                    return []
                time.sleep(0.5 * (attempt + 1))
        return []

    t0 = time.perf_counter()
    all_spans: list[str] = []
    n_articles = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for batch in pool.map(_fetch_batch, offsets):
            n_articles += len(batch)
            for article in batch:
                all_spans.extend(extract_clean_hebrew_spans(article))

    # Deduplicate while preserving order
    unique_spans = list(dict.fromkeys(all_spans))
    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text("\n".join(unique_spans) + "\n", encoding="utf-8")
    tmp_path.replace(cache_path)
    if verbose:
        print(
            f"[Corpus] Fetched {n_articles} hewiki articles -> {len(unique_spans):,} clean prose spans "
            f"in {time.perf_counter() - t0:.1f}s -> {cache_path}",
            flush=True,
        )
    return cache_path


def _is_corpus_word(word: str) -> bool:
    chars = set(word)
    return chars <= CORPUS_TOKEN_CHARS and bool(chars & CORPUS_TEXT_CHARS)


@dataclass(frozen=True)
class ExternalCorpus:
    lines: tuple[str, ...]
    starts: tuple[int, ...]

    @classmethod
    def load(cls, path: Path) -> "ExternalCorpus":
        try:
            with Path(path).expanduser().open(encoding="utf-8-sig") as f:
                lines = tuple(_NIQQUD_RE.sub("", line.translate(_NORM_TRANS)).strip() for line in f)
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Cannot read Hebrew corpus {path}: {exc}") from exc
        starts = tuple(
            i for i, line in enumerate(lines)
            if line and _is_corpus_word(line.split(maxsplit=1)[0])
        )
        if not starts or not any(HEBREW_LETTER_SET.intersection(lines[i]) for i in starts):
            raise ValueError(f"Hebrew corpus {path} has no usable Hebrew lines")
        return cls(lines, starts)

    def iter_words(self, rng: np.random.Generator, font_chars: frozenset[str]) -> Iterator[str]:
        start = self.starts[int(rng.integers(len(self.starts)))]
        for i in range(start, len(self.lines)):
            line = self.lines[i]
            if not line:
                break
            for word in line.split():
                if not _is_corpus_word(word) or (ASCII_DIGITS.intersection(word) - font_chars):
                    return
                if "." not in font_chars and _DECIMAL_POINT_RE.search(word):
                    return
                yield "".join(c for c in word if c in font_chars)


class HebrewTextSampler:
    """Multi-source pure-RTL Hebrew line text sampler with per-font punctuation hygiene."""

    def __init__(
        self, prose_lines: list[str] | None = None, *, external_corpora: tuple[ExternalCorpus, ...] = (),
    ) -> None:
        self.external_corpora = external_corpora
        self.base_words: tuple[str, ...] = tuple(
            w for w in HEBREW_WORDS if len(w) >= 2 and set(w) <= HEBREW_LETTER_SET
        )
        self.prose_lines: tuple[str, ...] = tuple(prose_lines or ())

        # Build enriched word vocabulary (base HEBREW_WORDS + frequent prose words)
        vocab_counts: Counter[str] = Counter()
        for line in self.prose_lines:
            for tok in line.split():
                bare = "".join(c for c in tok if c in HEBREW_LETTER_SET)
                if 2 <= len(bare) <= 14:
                    vocab_counts[bare] += 1
        wiki_words = [w for w, cnt in vocab_counts.most_common(40000) if cnt >= 2]
        self.all_words: tuple[str, ...] = tuple(dict.fromkeys(list(self.base_words) + wiki_words))

        # Rare & final-letter word pool for balanced 27-letter coverage
        self.rare_words: tuple[str, ...] = tuple(
            w for w in self.all_words if any(c in FINAL_AND_RARE_LETTERS for c in w)
        ) or self.base_words

        # Index words by each of the 27 letters for guaranteed uniform rare-letter reinforcement
        by_letter: dict[str, list[str]] = {ch: [] for ch in HEBREW_LETTERS}
        for w in self.all_words:
            for ch in set(w):
                if ch in by_letter:
                    by_letter[ch].append(w)
        self.by_letter: dict[str, tuple[str, ...]] = {
            ch: tuple(ws) if ws else self.base_words for ch, ws in by_letter.items()
        }

    @classmethod
    def from_corpus_files(cls, corpus_paths: tuple[Path, ...]) -> "HebrewTextSampler":
        return cls(external_corpora=tuple(ExternalCorpus.load(path) for path in corpus_paths))

    @classmethod
    def from_corpus_file(cls, corpus_path: Path | None) -> "HebrewTextSampler":
        if corpus_path is not None and corpus_path.is_file():
            lines = [ln.strip() for ln in corpus_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            return cls(prose_lines=lines)
        return cls(prose_lines=None)

    def _sanitize_word_for_font(self, word: str, supported_punct: frozenset[str]) -> str | None:
        if all(c in HEBREW_LETTER_SET or c in supported_punct for c in word):
            return word
        # Strip unsupported punctuation cleanly; drop unmatched quotes/parens
        cleaned = "".join(c for c in word if c in HEBREW_LETTER_SET or c in supported_punct)
        if cleaned.count("(") != cleaned.count(")"):
            cleaned = cleaned.replace("(", "").replace(")", "")
        if cleaned.count('"') == 1 and (cleaned.startswith('"') or cleaned.endswith('"')):
            cleaned = cleaned.replace('"', "")
        cleaned = cleaned.strip("-")
        if not cleaned or not any(c in HEBREW_LETTER_SET for c in cleaned):
            return None
        return clean_hebrew_token(cleaned)

    def sample_page_words(
        self, rng: np.random.Generator, *, font_chars: frozenset[str],
    ) -> tuple[Iterator[str], str]:
        """Choose one source and starting row, then stream its words in order."""
        source = int(rng.integers(len(self.external_corpora)))
        return self.external_corpora[source].iter_words(rng, font_chars), f"external_corpus:{source + 1}"

    def render_text_spec(self, font_entry: dict) -> dict:
        donors = font_entry["glyph_donors"] if "glyph_donors" in font_entry else default_glyph_donors()
        usable = _usable_htr_glyphs(font_entry["path"]) | donors.keys()
        punct = SAFE_PUNCT_SET & usable
        if self.external_corpora:
            digits = ASCII_DIGITS.intersection(font_entry.get("mixed_token_chars", ""))
            return {"sample_page_words_fn": partial(
                self.sample_page_words, font_chars=HEBREW_LETTER_SET | punct | digits,
            )}
        return {"sample_words_fn": partial(self.sample_words, supported_punct=punct)}

    def sample_words(
        self,
        rng: np.random.Generator,
        target_chars: int,
        supported_punct: frozenset[str],
        supported_digits: frozenset[str] = frozenset(),
    ) -> tuple[list[str], str]:
        """Sample logical Hebrew words and their source tag."""
        if self.external_corpora:
            chars = HEBREW_LETTER_SET | supported_punct | supported_digits
            stream, source = self.sample_page_words(rng, font_chars=chars)
            words: list[str] = []
            n_chars = 0
            for word in stream:
                words.append(word)
                n_chars += len(word) + 1
                if n_chars >= target_chars + 18:
                    break
            return words, source

        u = float(rng.random())
        use_prose = bool(self.prose_lines) and u < 0.65
        use_rare = (not use_prose) and (u >= 0.85 if self.prose_lines else u >= 0.65)

        raw_words: list[str] = []
        if use_prose:
            source = "hewiki_prose"
            span = self.prose_lines[int(rng.integers(0, len(self.prose_lines)))]
            toks = span.split()
            if len(toks) > 6 and rng.random() < 0.55:
                start = int(rng.integers(0, max(1, len(toks) - 4)))
                toks = toks[start:]
            raw_words = list(toks)
            # If span is shorter than needed, append another prose fragment cleanly
            while sum(len(w) + 1 for w in raw_words) < target_chars + 18 and len(raw_words) < 18:
                span2 = self.prose_lines[int(rng.integers(0, len(self.prose_lines)))]
                raw_words.extend(span2.split()[:8])
        elif use_rare:
            source = "rare_char_balanced"
            n_chars = 0
            allowed_end_punct = [p for p in (".", ",", "?", "!", ":") if p in supported_punct]
            while n_chars < target_chars + 18 and len(raw_words) < 16:
                if rng.random() < 0.55:
                    ch = HEBREW_LETTERS[int(rng.integers(0, len(HEBREW_LETTERS)))]
                    pool = self.by_letter[ch]
                    w = pool[int(rng.integers(0, len(pool)))]
                else:
                    w = self.rare_words[int(rng.integers(0, len(self.rare_words)))]
                if allowed_end_punct and rng.random() < 0.14:
                    w = w + allowed_end_punct[int(rng.integers(0, len(allowed_end_punct)))]
                raw_words.append(w)
                n_chars += len(w) + 1
        else:
            source = "hebrew_words_bag"
            n_chars = 0
            allowed_end_punct = [p for p in (".", ",", "?", "!", ":") if p in supported_punct]
            allow_quotes = '"' in supported_punct
            allow_parens = "(" in supported_punct and ")" in supported_punct
            while n_chars < target_chars + 18 and len(raw_words) < 16:
                # 50% document_synth HEBREW_WORDS, 50% full expanded Hebrew vocab
                pool = self.base_words if rng.random() < 0.50 else self.all_words
                w = pool[int(rng.integers(0, len(pool)))]
                r_p = float(rng.random())
                if allowed_end_punct and r_p < 0.14:
                    w = w + allowed_end_punct[int(rng.integers(0, len(allowed_end_punct)))]
                elif allow_quotes and r_p < 0.18 and len(w) >= 2:
                    w = f'"{w}"'
                elif allow_parens and r_p < 0.21 and len(w) >= 2:
                    w = f"({w})"
                raw_words.append(w)
                n_chars += len(w) + 1

        sanitized: list[str] = []
        for w in raw_words:
            sw = self._sanitize_word_for_font(w, supported_punct)
            if sw:
                sanitized.append(sw)
        return sanitized, source


# ---------------------------------------------------------------------------
# Full-page SynthConfig sampling & ORLI-style single-line cutout extraction
# ---------------------------------------------------------------------------

def sample_htr_page_config(
    rng: np.random.Generator,
    *,
    seed: int,
    texture_split: str = "train",
) -> tuple[SynthConfig, int, int, tuple[float, float]]:
    """Sample a rich, realistic ``hebrew_hand`` full-page ``SynthConfig`` for HTR line cutouts."""
    pen = str(
        rng.choice(
            ["ballpoint", "gel", "fountain", "graphite", "faint_pencil"],
            p=[0.41, 0.24, 0.16, 0.14, 0.05],
        )
    )
    if pen == "faint_pencil":
        ruling = str(rng.choice(["ruled", "grid", "blank", "ruled_hanging"], p=[0.42, 0.22, 0.26, 0.10]))
        bleed = "off" if rng.random() < 0.72 else "light"
        degrade = str(rng.choice(["mild", "crisp_scan", "off"], p=[0.50, 0.30, 0.20]))
    else:
        ruling = str(
            rng.choice(
                ["ruled", "ruled_hard", "ruled_hanging", "grid", "blank", "dots", "shaded_bands"],
                p=[0.36, 0.11, 0.13, 0.14, 0.20, 0.03, 0.03],
            )
        )
        bleed = str(rng.choice(["off", "light", "strong", "heavy"], p=[0.34, 0.24, 0.18, 0.24]))
        degrade = str(rng.choice(["mild", "crisp_scan", "heavy", "off"], p=[0.46, 0.24, 0.18, 0.12]))

    stroke_scale = str(rng.choice(["fine", "medium", "thick"], p=[0.22, 0.56, 0.22]))
    composition = str(rng.choice(["full_dense", "sparse_partial"], p=[0.82, 0.18]))
    clutter = str(rng.choice(["off", "stains_creases", "binder_stacked"], p=[0.68, 0.22, 0.10]))

    # Keep orientation upright while preserving realistic baseline curl + gentle 3D shading/warp
    u_geo = float(rng.random())
    if degrade == "crisp_scan" or u_geo < 0.48:
        curl = "off"
        page_3d = "off"
    elif u_geo < 0.82:
        curl = "mild"
        page_3d = "off"
    else:
        curl = "off"
        page_3d = str(rng.choice(["flat_tilted", "arch", "crumpled_wave"], p=[0.45, 0.35, 0.20]))

    # Render Sinai-scale full pages so single-line cutouts are naturally 60-130px tall, 450-1024px wide
    sizes = [(1088, 1344), (1152, 1408), (1216, 1472), (1024, 1280)]
    page_w, page_h = sizes[int(rng.integers(0, len(sizes)))]
    line_spacing_range = (56.0, 92.0)

    cfg = SynthConfig(
        seed=int(seed),
        size=512,
        domain="hebrew_hand",
        pen=pen,
        stroke_scale=stroke_scale,
        ruling=ruling,
        bleed=bleed,
        curl=curl,
        clutter=clutter,
        annotations="off",
        degrade=degrade,
        composition=composition,
        texture_split=texture_split,
        exotic_split="off",
        hard_shadows=True,
        page_3d=page_3d,
        bg_depth="table",
        allow_surround=(page_3d != "off" or rng.random() < 0.35),
        return_baselines=False,
        return_char_map=False,
        marginalia="off",
        layout="off",
        allow_curl_rot90=False,
    )
    return cfg, page_w, page_h, line_spacing_range


def _rotate_points_ccw(pts: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """Rotate 2D points around (cx, cy) matching PIL Image.rotate(angle_deg) (CCW in screen coords)."""
    rad = math.radians(angle_deg)
    ca = math.cos(rad)
    sa = math.sin(rad)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    # In screen coords (+x right, +y down), PIL CCW rotation by +theta maps (dx, dy) -> (dx*c + dy*s, -dx*s + dy*c)
    rx = cx + dx * ca + dy * sa
    ry = cy - dx * sa + dy * ca
    return np.stack([rx, ry], axis=-1).astype(np.float32)


def extract_line_cutout(
    page_im: Image.Image,
    alpha_gt: np.ndarray,
    line: dict[str, Any],
    rng: np.random.Generator,
    *,
    max_edge: int = 1024,
    clean_white_prob: float = 0.20,
    overcrop_info: dict | None = None,
    overcrop_mode: str = "mixed",
    overcrop_seed: int | None = None,
) -> tuple[Image.Image, str] | None:
    """Extract an upright, realistic ORLI/Sinai-style single-line RGB cutout from a full page.

    - 80% ``raw_rect``: unmasked rectangular page crop with varied margins (natural paper texture,
      rulings, verso bleed, and peeking neighboring ascenders/descenders — matching Sinai).
      Rejects or polygon-masks any case where a neighboring line intrudes heavily into the core band.
    - 20% ``clean_white``: curved-polygon-masked cutout matching ``orli_ft.pipeline.crop_line_cutout``.
    """
    ow, oh = page_im.size
    poly = np.asarray(line["polygon_px"], dtype=np.float32)
    if poly.ndim != 2 or poly.shape[0] < 6:
        return None

    angle_deg = float(line.get("angle_deg", 0.0))
    font_px = max(16.0, float(line.get("font_px") or 34.0))
    line_step = max(24.0, float(line.get("line_spacing_px") or (font_px * 1.35)))

    # If the page/line has tilt > 2.2 deg, gently deskew upright (leaving realistic ±1.5 deg jitter)
    # so rectangular crops never pull full words from adjacent lines into opposite corners.
    rot_apply = 0.0
    if abs(angle_deg) > 2.2:
        rot_apply = angle_deg + float(rng.uniform(-1.5, 1.5))

    # Extract a generous working ROI around the line before optional gentle deskew
    pad_roi = int(math.ceil(max(44.0, line_step * 1.4)))
    rx0 = max(0, int(math.floor(float(poly[:, 0].min()))) - pad_roi)
    ry0 = max(0, int(math.floor(float(poly[:, 1].min()))) - pad_roi)
    rx1 = min(ow, int(math.ceil(float(poly[:, 0].max()))) + pad_roi)
    ry1 = min(oh, int(math.ceil(float(poly[:, 1].max()))) + pad_roi)
    if rx1 - rx0 < 40 or ry1 - ry0 < 20:
        return None

    roi_im = page_im.crop((rx0, ry0, rx1, ry1)).convert("RGB")
    roi_alpha = alpha_gt[ry0:ry1, rx0:rx1]
    poly_loc = poly - np.array([float(rx0), float(ry0)], dtype=np.float32)

    rw, rh = roi_im.size
    if abs(rot_apply) > 0.35:
        cx, cy = rw * 0.5, rh * 0.5
        # Fill tiny corner margins with local paper median color
        med_rgb = tuple(int(v) for v in np.percentile(np.asarray(roi_im).reshape(-1, 3), 85, axis=0))
        roi_im = roi_im.rotate(rot_apply, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=med_rgb)
        a_u8 = np.clip(np.round(roi_alpha * 255.0), 0, 255).astype(np.uint8)
        a_rot = Image.fromarray(a_u8, mode="L").rotate(rot_apply, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        roi_alpha = np.asarray(a_rot, dtype=np.float32) / 255.0
        poly_loc = _rotate_points_ccw(poly_loc, cx, cy, rot_apply)

    px0_f, py0_f = float(poly_loc[:, 0].min()), float(poly_loc[:, 1].min())
    px1_f, py1_f = float(poly_loc[:, 0].max()), float(poly_loc[:, 1].max())
    if px0_f < 2.0 or py0_f < 2.0 or px1_f > rw - 3.0 or py1_f > rh - 3.0:
        return None

    use_clean_white = bool(rng.random() < clean_white_prob)

    if not use_clean_white:
        pad_l = float(rng.uniform(max(8.0, 0.18 * font_px), max(18.0, 0.58 * font_px)))
        pad_r = float(rng.uniform(max(8.0, 0.18 * font_px), max(18.0, 0.58 * font_px)))
        pad_t = float(rng.uniform(max(4.0, 0.08 * font_px), max(12.0, 0.28 * font_px)))
        pad_b = float(rng.uniform(max(4.0, 0.08 * font_px), max(12.0, 0.28 * font_px)))
    else:
        pad_l = float(rng.uniform(max(8.0, 0.14 * font_px), max(14.0, 0.34 * font_px)))
        pad_r = float(rng.uniform(max(8.0, 0.14 * font_px), max(14.0, 0.34 * font_px)))
        pad_t = float(rng.uniform(max(5.0, 0.10 * font_px), max(10.0, 0.24 * font_px)))
        pad_b = float(rng.uniform(max(5.0, 0.10 * font_px), max(10.0, 0.24 * font_px)))

    cx0 = max(0, int(math.floor(px0_f - pad_l)))
    cy0 = max(0, int(math.floor(py0_f - pad_t)))
    cx1 = min(rw, int(math.ceil(px1_f + pad_r)))
    cy1 = min(rh, int(math.ceil(py1_f + pad_b)))
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw < 48 or ch < 24:
        return None

    crop = roi_im.crop((cx0, cy0, cx1, cy1))
    crop_a = roi_alpha[cy0:cy1, cx0:cx1]
    poly_crop = poly_loc - np.array([float(cx0), float(cy0)], dtype=np.float32)

    # Build a slightly expanded polygon mask around THIS line's ink contour
    n_half = poly_crop.shape[0] // 2
    top_c = poly_crop[:n_half].copy()
    bot_c = poly_crop[n_half:].copy()  # ordered R->L
    exp_y = max(3.5, 0.12 * font_px)
    exp_x = max(3.5, 0.10 * font_px)
    top_c[:, 1] -= exp_y
    bot_c[:, 1] += exp_y
    top_c[0, 0] -= exp_x
    top_c[-1, 0] += exp_x
    bot_c[0, 0] += exp_x
    bot_c[-1, 0] -= exp_x
    poly_exp = np.concatenate([top_c, bot_c], axis=0)

    mask_2x = Image.new("L", (cw * 2, ch * 2), 0)
    ImageDraw.Draw(mask_2x).polygon([(float(p[0]) * 2.0, float(p[1]) * 2.0) for p in poly_exp], fill=255)
    mask_im = mask_2x.resize((cw, ch), Image.Resampling.BILINEAR)
    m_in = np.asarray(mask_im, dtype=np.float32) / 255.0

    # Verify own-line ink mass is healthy
    own_ink = float((crop_a * (m_in > 0.35)).sum())
    if own_ink < 30.0:
        return None

    # For raw_rect cutouts, check foreign-line ink intrusion so adjacent lines only peek gently at edges
    if not use_clean_white:
        foreign_ink = float((crop_a * (m_in < 0.15)).sum())
        mid_y0 = int(round(ch * 0.25))
        mid_y1 = int(round(ch * 0.75))
        foreign_mid = float((crop_a[mid_y0:mid_y1, :] * (m_in[mid_y0:mid_y1, :] < 0.15)).sum())
        if foreign_ink > 0.24 * own_ink or foreign_mid > 0.06 * own_ink:
            # Seamlessly upgrade to clean_white curved-polygon mask rather than emitting an ambiguous double-line crop
            use_clean_white = True

    if use_clean_white:
        arr = np.asarray(crop, dtype=np.float32)
        inside = arr[m_in > 0.5]
        if inside.shape[0] >= 16:
            paper_rgb = np.clip(np.percentile(inside, 86, axis=0).astype(np.float32), 90.0, 255.0)
        else:
            paper_rgb = np.array([248.0, 246.0, 242.0], dtype=np.float32)
        m3 = m_in[:, :, None]
        out_arr = np.clip(arr * m3 + paper_rgb[None, None, :] * (1.0 - m3), 0.0, 255.0).astype(np.uint8)
        crop = Image.fromarray(out_arr, mode="RGB")
        style = "clean_white"
    else:
        style = "raw_rect"

    if overcrop_info is not None and "glyph_points" in line:
        glyphs = line["glyph_points"] - np.array([rx0, ry0], dtype=np.float32)
        if abs(rot_apply) > 0.35:
            glyphs = _rotate_points_ccw(glyphs.reshape(-1, 2), cx, cy, rot_apply).reshape(glyphs.shape)
        glyphs -= np.array([cx0, cy0], dtype=np.float32)
        overcrop_rng = np.random.default_rng(overcrop_seed) if overcrop_seed is not None else rng
        result = measure_overcrop(crop_a * m_in, glyphs, font_px, overcrop_rng, overcrop_mode)
        if result is not None:
            box, info = result
            crop = crop.crop(box)
            overcrop_info.update(info)
            text = line["text"]
            overcrop_info.update({
                "word_lengths": [sum(c in HEBREW_LETTER_SET for c in word) for word in text.split()],
                "lamed_count": text.count("ל"),
                "potential_descender_count": sum(c in "ךןףץק" for c in text),
            })

    if max(crop.width, crop.height) > max_edge:
        scale = float(max_edge) / float(max(crop.width, crop.height))
        crop = crop.resize(
            (max(32, int(round(crop.width * scale))), max(20, int(round(crop.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    return crop, style


# ---------------------------------------------------------------------------
# Multiprocessing dataset generator
# ---------------------------------------------------------------------------

_WORKER_SAMPLER: HebrewTextSampler | None = None
_WORKER_FONTS: list[dict[str, Any]] | None = None
_WORKER_TEXTURE_SPLIT: str = "train"
_WORKER_OUT_IMG_DIR: Path | None = None
_WORKER_REL_IMG_PREFIX: str = "train_images"
_WORKER_JPEG_QUALITY: int = 93


def _init_worker(
    corpus_path_str: str | None,
    fonts: list[dict[str, Any]],
    texture_split: str,
    out_img_dir_str: str,
    rel_img_prefix: str,
    jpeg_quality: int,
    sampler: HebrewTextSampler | None = None,
) -> None:
    global _WORKER_SAMPLER, _WORKER_FONTS, _WORKER_TEXTURE_SPLIT
    global _WORKER_OUT_IMG_DIR, _WORKER_REL_IMG_PREFIX, _WORKER_JPEG_QUALITY
    _WORKER_SAMPLER = sampler or HebrewTextSampler.from_corpus_file(Path(corpus_path_str) if corpus_path_str else None)
    _WORKER_FONTS = fonts
    _WORKER_TEXTURE_SPLIT = texture_split
    _WORKER_OUT_IMG_DIR = Path(out_img_dir_str)
    _WORKER_REL_IMG_PREFIX = rel_img_prefix
    _WORKER_JPEG_QUALITY = int(jpeg_quality)


def _resolve_overcrop_rate(rate: float | None, texture_split: str) -> float:
    if rate is None:
        return DEFAULT_OVERCROP_RATE if texture_split == "train" else 0.0
    if not 0 <= rate <= 1:
        raise ValueError("Overcrop rate must be between 0 and 1")
    return rate


def _overcrop_candidate_rate(rate: float) -> float:
    # In the Hebrew exporter smoke run, about 88% of selected lines admitted
    # a safe crop. Select a few extra candidates to target the emitted rate.
    return min(1.0, rate / 0.88)


def mixed_token_spec(font_entry: dict, rate: float) -> dict:
    donors = font_entry["glyph_donors"] if "glyph_donors" in font_entry else default_glyph_donors()
    usable = _usable_htr_glyphs(font_entry["path"]) | donors.keys()
    chars = "".join(c for c in "0123456789-׳'" if c in usable)
    return {
        "glyph_donors": donors,
        "mixed_token_chars": chars,
        "mixed_token_rate": rate if any(c in chars for c in "123456789") else 0.0,
    }


def _check_corpus_progress(corpus_paths: tuple[Path, ...], empty_pages: int) -> None:
    if corpus_paths and empty_pages >= 32:
        raise ValueError("External Hebrew corpora produced no usable line crops in 32 or more consecutive pages")


def _render_page_task(
    task: tuple[int, int, int], crossouts: str = "off", overcrop_rate: float = 0.0,
) -> list[dict[str, Any]]:
    """Worker: synthesize one full page and save its verified single-line cutouts."""
    page_idx, page_seed, max_lines_from_page = task
    assert _WORKER_SAMPLER is not None and _WORKER_FONTS is not None and _WORKER_OUT_IMG_DIR is not None

    rng = np.random.default_rng(page_seed)
    # Balanced round-robin writer coverage across pages so every writer is uniformly represented
    font_entry = _WORKER_FONTS[page_idx % len(_WORKER_FONTS)]

    cfg, page_w, page_h, line_spacing_range = sample_htr_page_config(
        rng,
        seed=int(rng.integers(0, 2**31 - 1)),
        texture_split=_WORKER_TEXTURE_SPLIT,
    )
    cfg = replace(cfg, crossouts=crossouts)

    htr_spec = {
        "font_archive_path": font_entry["path"],
        **_WORKER_SAMPLER.render_text_spec(font_entry),
        "line_spacing_range": line_spacing_range,
        "skip_skeleton": True,
        "overcrop_rate": _overcrop_candidate_rate(overcrop_rate),
        **mixed_token_spec(
            font_entry, MIXED_TOKEN_RATE if _WORKER_TEXTURE_SPLIT == "train" and not _WORKER_SAMPLER.external_corpora else 0.0,
        ),
    }
    page = generate_full_page(cfg, page_w=page_w, page_h=page_h, htr_spec=htr_spec)
    htr_lines = page.get("htr_lines") or []
    if not htr_lines:
        return []

    im_page = page["raster"]
    alpha_gt = page["alpha_gt"]
    res = page["resolved"]

    records: list[dict[str, Any]] = []
    # Slight random shuffle of line order when capping per-page lines so top/middle/bottom are equally represented
    indices = list(range(len(htr_lines)))
    if len(indices) > max_lines_from_page:
        rng.shuffle(indices)
        indices = sorted(indices[:max_lines_from_page])

    for li in indices:
        ln = htr_lines[li]
        overcrop = {}
        out = extract_line_cutout(im_page, alpha_gt, ln, rng, overcrop_info=overcrop,
                                  overcrop_seed=page_seed + li)
        if out is None:
            continue
        crop, crop_style = out
        fname = f"p{page_idx:05d}_l{li:02d}.jpg"
        fpath = _WORKER_OUT_IMG_DIR / fname
        crop.save(fpath, format="JPEG", quality=_WORKER_JPEG_QUALITY, subsampling=0)
        records.append(
            {
                "id": f"p{page_idx:05d}_l{li:02d}",
                "image": f"{_WORKER_REL_IMG_PREFIX}/{fname}",
                "text": ln["text"],
                **({"artifact": ln["artifact"]} if "artifact" in ln else {}),
                **({"overcrop": overcrop} if overcrop else {}),
                **({"mixed_token": ln["mixed_token"]} if "mixed_token" in ln else {}),
                "font_id": font_entry["id"],
                "writer": font_entry["writer"],
                "group": font_entry["writer"],
                "pen": res["pen"],
                "ruling": res["ruling"],
                "bleed": res["bleed"],
                "source": ln["text_source"],
                "crop_style": crop_style,
                "degrade": res["degrade"],
                "curl": res["curl"],
                "page_3d": res["page_3d"],
                "stroke_scale": res["stroke_scale"],
                "size": [crop.width, crop.height],
                "page_seed": int(page_seed),
            }
        )
    return records


def generate_split(
    *,
    out_dir: Path,
    jsonl_name: str,
    img_subdir: str,
    target_lines: int,
    fonts: list[dict[str, Any]],
    corpus_path: Path | None = None,
    corpus_paths: tuple[Path, ...] = (),
    base_seed: int,
    texture_split: str,
    workers: int = 8,
    max_lines_per_page: int = 24,
    jpeg_quality: int = 93,
    verbose: bool = True,
    crossouts: str = "off",
    overcrop_rate: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate ``target_lines`` exact-GT single-line cutouts into ``out_dir`` with multiprocessing."""
    overcrop_rate = _resolve_overcrop_rate(overcrop_rate, texture_split)
    sampler = HebrewTextSampler.from_corpus_files(corpus_paths) if corpus_paths else None
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / img_subdir
    img_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_records: list[dict[str, Any]] = []
    page_counter = 0
    pages_rendered = 0
    batch_pages = max(workers * 4, 16)
    empty_pages = 0

    corpus_str = str(corpus_path) if corpus_path is not None else None
    if workers <= 1:
        _init_worker(corpus_str, fonts, texture_split, str(img_dir), img_subdir, jpeg_quality, sampler)
        while len(all_records) < target_lines:
            pseed = base_seed + page_counter * 10007
            recs = _render_page_task((page_counter, pseed, max_lines_per_page), crossouts, overcrop_rate)
            page_counter += 1
            pages_rendered += 1
            all_records.extend(recs)
            empty_pages = 0 if recs else empty_pages + 1
            _check_corpus_progress(corpus_paths, empty_pages)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(corpus_str, fonts, texture_split, str(img_dir), img_subdir, jpeg_quality, sampler),
        ) as ex:
            while len(all_records) < target_lines:
                remaining = target_lines - len(all_records)
                est_pages_needed = max(1, int(math.ceil(remaining / 11.0)))
                n_submit = min(batch_pages, max(workers, est_pages_needed + workers))
                tasks = [
                    (page_counter + k, base_seed + (page_counter + k) * 10007, max_lines_per_page)
                    for k in range(n_submit)
                ]
                page_counter += n_submit
                before = len(all_records)
                futs = [ex.submit(_render_page_task, t, crossouts, overcrop_rate) for t in tasks]
                for fut in as_completed(futs):
                    recs = fut.result()
                    pages_rendered += 1
                    all_records.extend(recs)
                empty_pages = 0 if len(all_records) > before else empty_pages + n_submit
                _check_corpus_progress(corpus_paths, empty_pages)
                if verbose:
                    dt = time.perf_counter() - t0
                    rate = len(all_records) / max(dt, 1e-6)
                    print(
                        f"  [{jsonl_name}] {min(len(all_records), target_lines):,}/{target_lines:,} lines "
                        f"({pages_rendered} pages, {rate:.1f} lines/s, {dt:.1f}s)",
                        flush=True,
                    )

    # Deterministic order by (page_idx, line_idx) and trim exact count, removing any surplus images
    all_records.sort(key=lambda r: r["id"])
    surplus = all_records[target_lines:]
    for rec in surplus:
        p = out_dir / rec["image"]
        if p.is_file():
            p.unlink()
    kept = all_records[:target_lines]

    # Rename sequentially (000001.jpg ...) for ultra-clean train_images/000001.jpg paths
    final_records: list[dict[str, Any]] = []
    for i, rec in enumerate(kept, start=1):
        old_p = out_dir / rec["image"]
        new_rel = f"{img_subdir}/{i:06d}.jpg"
        new_p = out_dir / new_rel
        if old_p != new_p and old_p.is_file():
            old_p.replace(new_p)
        row = dict(rec)
        row["id"] = f"{img_subdir}_{i:06d}"
        row["image"] = new_rel
        final_records.append(row)

    jsonl_path = out_dir / jsonl_name
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in final_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - t0
    stats = summarize_records(final_records, elapsed_sec=elapsed, pages_rendered=pages_rendered)
    stats["overcrop_rate"] = overcrop_rate
    return final_records, stats


def _init_bytes_worker(
    corpus_path_str: str | None,
    fonts: list[dict[str, Any]],
    texture_split: str,
    jpeg_quality: int,
    sampler: HebrewTextSampler | None = None,
) -> None:
    """Initialize a worker that returns encoded JPEG bytes in memory (zero /tmp file churn)."""
    global _WORKER_SAMPLER, _WORKER_FONTS, _WORKER_TEXTURE_SPLIT, _WORKER_JPEG_QUALITY
    _WORKER_SAMPLER = sampler or HebrewTextSampler.from_corpus_file(Path(corpus_path_str) if corpus_path_str else None)
    _WORKER_FONTS = fonts
    _WORKER_TEXTURE_SPLIT = texture_split
    _WORKER_JPEG_QUALITY = int(jpeg_quality)


def _render_page_bytes_task(
    task: tuple[int, int, int, int], crossouts: str = "off", overcrop_rate: float = 0.0,
) -> list[tuple[dict[str, Any], bytes]]:
    """Worker: synthesize one full page and return (record_meta, jpeg_bytes) pairs."""
    page_idx, page_seed, max_lines_from_page, writer_offset = task
    assert _WORKER_SAMPLER is not None and _WORKER_FONTS is not None

    rng = np.random.default_rng(page_seed)
    font_entry = _WORKER_FONTS[(page_idx + writer_offset) % len(_WORKER_FONTS)]

    cfg, page_w, page_h, line_spacing_range = sample_htr_page_config(
        rng,
        seed=int(rng.integers(0, 2**31 - 1)),
        texture_split=_WORKER_TEXTURE_SPLIT,
    )
    cfg = replace(cfg, crossouts=crossouts)

    htr_spec = {
        "font_archive_path": font_entry["path"],
        **_WORKER_SAMPLER.render_text_spec(font_entry),
        "line_spacing_range": line_spacing_range,
        "skip_skeleton": True,
        "overcrop_rate": _overcrop_candidate_rate(overcrop_rate),
        **mixed_token_spec(
            font_entry, MIXED_TOKEN_RATE if _WORKER_TEXTURE_SPLIT == "train" and not _WORKER_SAMPLER.external_corpora else 0.0,
        ),
    }
    page = generate_full_page(cfg, page_w=page_w, page_h=page_h, htr_spec=htr_spec)
    htr_lines = page.get("htr_lines") or []
    if not htr_lines:
        return []

    im_page = page["raster"]
    alpha_gt = page["alpha_gt"]
    res = page["resolved"]

    out_items: list[tuple[dict[str, Any], bytes]] = []
    indices = list(range(len(htr_lines)))
    if len(indices) > max_lines_from_page:
        rng.shuffle(indices)
        indices = sorted(indices[:max_lines_from_page])

    for li in indices:
        ln = htr_lines[li]
        overcrop = {}
        out = extract_line_cutout(im_page, alpha_gt, ln, rng, overcrop_info=overcrop,
                                  overcrop_seed=page_seed + li)
        if out is None:
            continue
        crop, crop_style = out
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=_WORKER_JPEG_QUALITY, subsampling=0)
        rec = {
            "_sort_key": (page_idx, li),
            "text": ln["text"],
            **({"artifact": ln["artifact"]} if "artifact" in ln else {}),
            **({"overcrop": overcrop} if overcrop else {}),
            **({"mixed_token": ln["mixed_token"]} if "mixed_token" in ln else {}),
            "font_id": font_entry["id"],
            "writer": font_entry["writer"],
            "group": font_entry["writer"],
            "pen": res["pen"],
            "ruling": res["ruling"],
            "bleed": res["bleed"],
            "source": ln["text_source"],
            "crop_style": crop_style,
            "degrade": res["degrade"],
            "curl": res["curl"],
            "page_3d": res["page_3d"],
            "stroke_scale": res["stroke_scale"],
            "size": [crop.width, crop.height],
            "page_seed": int(page_seed),
        }
        out_items.append((rec, buf.getvalue()))
    return out_items


def generate_shard_tar(
    *,
    tar_path: Path,
    jsonl_path: Path,
    img_subdir: str,
    file_prefix: str,
    primary_jsonl_in_tar: str,
    alias_jsonls_in_tar: tuple[str, ...] = (),
    target_lines: int,
    fonts: list[dict[str, Any]],
    corpus_path: Path | None = None,
    corpus_paths: tuple[Path, ...] = (),
    base_seed: int,
    texture_split: str,
    writer_offset: int = 0,
    shard_id: str = "",
    workers: int = 8,
    max_lines_per_page: int = 24,
    jpeg_quality: int = 93,
    executor: ProcessPoolExecutor | None = None,
    verbose: bool = True,
    crossouts: str = "off",
    overcrop_rate: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream-generate a single deterministic uncompressed .tar shard with minimal /tmp usage.

    Workers return encoded JPEG bytes directly to the parent process, which streams each
    cutout straight into ``tar_path`` (zero loose image files on tmpfs).
    A caller-supplied executor must already be initialized with the requested corpus.
    """
    overcrop_rate = _resolve_overcrop_rate(overcrop_rate, texture_split)
    sampler = HebrewTextSampler.from_corpus_files(corpus_paths) if corpus_paths and executor is None else None
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    page_counter = 0
    pages_rendered = 0
    batch_pages = max(workers * 3, 12)
    final_records: list[dict[str, Any]] = []
    seq_idx = 0
    tar_tmp = tar_path.with_suffix(".tar.part")

    own_executor = False
    ex = executor
    if ex is None and workers > 1:
        corpus_str = str(corpus_path) if corpus_path is not None else None
        ex = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_bytes_worker,
            initargs=(corpus_str, fonts, texture_split, jpeg_quality, sampler),
        )
        own_executor = True
    elif ex is None:
        _init_bytes_worker(str(corpus_path) if corpus_path else None, fonts, texture_split, jpeg_quality, sampler)

    try:
        with tarfile.open(tar_tmp, mode="w") as tf:
            def _write_batch_items(items: list[tuple[dict[str, Any], bytes]]) -> None:
                nonlocal seq_idx
                # Deterministic order within each batch by (page_idx, line_idx)
                items.sort(key=lambda pair: pair[0]["_sort_key"])
                for rec, jpg_bytes in items:
                    if seq_idx >= target_lines:
                        break
                    seq_idx += 1
                    row = {k: v for k, v in rec.items() if k != "_sort_key"}
                    row["id"] = f"{file_prefix}{seq_idx:06d}"
                    rel_img = f"{img_subdir}/{file_prefix}{seq_idx:06d}.jpg"
                    row["image"] = rel_img
                    if shard_id:
                        row["shard"] = shard_id
                    ti = tarfile.TarInfo(name=rel_img)
                    ti.size = len(jpg_bytes)
                    ti.mtime = int(t0)
                    tf.addfile(ti, io.BytesIO(jpg_bytes))
                    final_records.append(row)

            empty_pages = 0
            while seq_idx < target_lines:
                before = seq_idx
                first_page = page_counter
                if ex is None:
                    pseed = base_seed + page_counter * 10007
                    batch_items = _render_page_bytes_task(
                        (page_counter, pseed, max_lines_per_page, writer_offset), crossouts, overcrop_rate,
                    )
                    page_counter += 1
                    pages_rendered += 1
                    _write_batch_items(batch_items)
                else:
                    remaining = target_lines - seq_idx
                    est_pages = max(1, int(math.ceil(remaining / 11.0)))
                    n_submit = min(batch_pages, max(workers, est_pages + max(2, workers // 2)))
                    tasks = [
                        (page_counter + k, base_seed + (page_counter + k) * 10007, max_lines_per_page, writer_offset)
                        for k in range(n_submit)
                    ]
                    page_counter += n_submit
                    futs = [ex.submit(_render_page_bytes_task, t, crossouts, overcrop_rate) for t in tasks]
                    batch_items_all: list[tuple[dict[str, Any], bytes]] = []
                    for fut in as_completed(futs):
                        batch_items_all.extend(fut.result())
                        pages_rendered += 1
                    _write_batch_items(batch_items_all)
                    if verbose:
                        dt = time.perf_counter() - t0
                        rate = seq_idx / max(dt, 1e-6)
                        print(
                            f"  [{shard_id or tar_path.name}] {seq_idx:,}/{target_lines:,} lines "
                            f"({pages_rendered} pages, {rate:.1f} lines/s, {dt:.1f}s)",
                            flush=True,
                        )
                empty_pages = 0 if seq_idx > before else empty_pages + page_counter - first_page
                _check_corpus_progress(corpus_paths, empty_pages)

            jsonl_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in final_records) + "\n").encode("utf-8")
            for name_in_tar in (primary_jsonl_in_tar, *alias_jsonls_in_tar):
                ti_j = tarfile.TarInfo(name=name_in_tar)
                ti_j.size = len(jsonl_bytes)
                ti_j.mtime = int(t0)
                tf.addfile(ti_j, io.BytesIO(jsonl_bytes))
    finally:
        if own_executor and ex is not None:
            ex.shutdown(wait=True)

    tar_tmp.replace(tar_path)
    jsonl_path.write_bytes(jsonl_bytes)

    # Compute tar size & sha256 for manifest integrity
    h = hashlib.sha256()
    with tar_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    tar_bytes = tar_path.stat().st_size

    elapsed = time.perf_counter() - t0
    stats = summarize_records(final_records, elapsed_sec=elapsed, pages_rendered=pages_rendered)
    stats.update(
        {
            "shard_id": shard_id or tar_path.stem,
            "tar_name": tar_path.name,
            "jsonl_name": jsonl_path.name,
            "tar_bytes": int(tar_bytes),
            "tar_sha256": h.hexdigest(),
            "base_seed": int(base_seed),
            "writer_offset": int(writer_offset),
            "crossouts": crossouts,
            "overcrop_rate": overcrop_rate,
        }
    )
    return final_records, stats


def summarize_records(
    records: list[dict[str, Any]],
    *,
    elapsed_sec: float = 0.0,
    pages_rendered: int = 0,
) -> dict[str, Any]:
    """Compute comprehensive distribution & vocabulary statistics for a generated split."""
    n = len(records)
    if n == 0:
        return {"num_samples": 0}
    wlens = sorted(len(r["text"].split()) for r in records)
    clens = sorted(len(r["text"]) for r in records)
    ws = sorted(r["size"][0] for r in records)
    hs = sorted(r["size"][1] for r in records)
    vocab = Counter(w for r in records for w in r["text"].split())
    char_counts = Counter(c for r in records for c in r["text"] if c != " ")
    heb_letter_counts = {ch: char_counts.get(ch, 0) for ch in HEBREW_LETTERS}
    crossout_counts = Counter(r["artifact"]["case"] for r in records if "artifact" in r)
    overcrop_counts = Counter(r["overcrop"]["mode"] for r in records if "overcrop" in r)
    mixed_token_counts = Counter(r["mixed_token"]["kind"] for r in records if "mixed_token" in r)

    def _med(arr: list[int]) -> int:
        return arr[len(arr) // 2]

    return {
        "num_samples": n,
        "overcrop_count": sum(overcrop_counts.values()),
        "overcrop_by_mode": dict(overcrop_counts),
        "mixed_token_count": sum(mixed_token_counts.values()),
        "mixed_token_by_kind": dict(mixed_token_counts),
        "pages_rendered": pages_rendered,
        "lines_per_page_avg": round(n / max(1, pages_rendered), 2) if pages_rendered else None,
        "elapsed_sec": round(elapsed_sec, 2),
        "lines_per_sec": round(n / max(elapsed_sec, 1e-6), 2) if elapsed_sec > 0 else None,
        "num_writers": len({r["writer"] for r in records}),
        "writers": sorted({r["writer"] for r in records}),
        "unique_word_tokens": len(vocab),
        "total_word_tokens": sum(vocab.values()),
        "word_len": {"min": wlens[0], "median": _med(wlens), "max": wlens[-1]},
        "char_len": {"min": clens[0], "median": _med(clens), "max": clens[-1]},
        "image_width": {"min": ws[0], "median": _med(ws), "max": ws[-1]},
        "image_height": {"min": hs[0], "median": _med(hs), "max": hs[-1]},
        "by_source": dict(Counter(r["source"] for r in records)),
        "by_pen": dict(Counter(r["pen"] for r in records)),
        "by_ruling": dict(Counter(r["ruling"] for r in records)),
        "by_bleed": dict(Counter(r["bleed"] for r in records)),
        "by_crop_style": dict(Counter(r["crop_style"] for r in records)),
        "by_degrade": dict(Counter(r["degrade"] for r in records)),
        "by_page_3d": dict(Counter(r["page_3d"] for r in records)),
        "hebrew_letter_min_count": min(heb_letter_counts.values()),
        "hebrew_letter_counts": heb_letter_counts,
        **({"by_crossout_case": dict(crossout_counts), "empty_targets": clens.count(0)} if crossout_counts else {}),
    }


# ---------------------------------------------------------------------------
# Visual QA contact sheet PNG + interactive HTML browser
# ---------------------------------------------------------------------------

def _load_reference_hebrew_font(px_size: int = 24) -> ImageFont.FreeTypeFont:
    printed = _printed_hebrew_fonts()
    # Prefer crisp sans-serif Alef / Heebo / Arimo / Assistant for ultra-legible QA reference text
    chosen = None
    for pref in ("heebo-regular", "alef-regular", "arimo-regular", "assistant-regular", "rubik-regular"):
        for name in printed:
            if pref in name.lower():
                chosen = name
                break
        if chosen:
            break
    if chosen is None and printed:
        chosen = printed[0]
    if chosen is not None:
        return ImageFont.truetype(
            io.BytesIO(_hebrew_font_bytes(chosen)),
            px_size,
            layout_engine=ImageFont.Layout.BASIC,
        )
    return ImageFont.load_default()


def _visual_reference_line(logical_text: str) -> str:
    """Convert pure-RTL logical Hebrew string into LTR visual string for BASIC Pillow QA display."""
    toks = [t for t in logical_text.split(" ") if t]
    return " ".join(_htr_word_to_visual(t) for t in reversed(toks))


def _pick_diverse_samples(records: list[dict[str, Any]], k: int, seed: int) -> list[dict[str, Any]]:
    """Pick up to ``k`` samples stratified across distinct writers/pages, pens, rulings, and bleeds."""
    if len(records) <= k:
        return list(records)
    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)
    picked: list[dict[str, Any]] = []
    seen_pages: set[int] = set()
    seen_writers: set[str] = set()
    # Pass 1: maximize distinct writers and distinct pages
    for r in pool:
        if len(picked) >= k:
            break
        ps = r.get("page_seed", id(r))
        wr = r.get("writer", "")
        if ps not in seen_pages and wr not in seen_writers:
            picked.append(r)
            seen_pages.add(ps)
            seen_writers.add(wr)
    # Pass 2: maximize distinct pages
    if len(picked) < k:
        picked_ids = {r["id"] for r in picked}
        for r in pool:
            if len(picked) >= k:
                break
            ps = r.get("page_seed", id(r))
            if r["id"] not in picked_ids and ps not in seen_pages:
                picked.append(r)
                picked_ids.add(r["id"])
                seen_pages.add(ps)
    # Pass 3: fill remaining if needed
    if len(picked) < k:
        picked_ids = {r["id"] for r in picked}
        for r in pool:
            if len(picked) >= k:
                break
            if r["id"] not in picked_ids:
                picked.append(r)
                picked_ids.add(r["id"])
    return picked


def build_qa_sheet(
    dataset_dir: Path,
    records: list[dict[str, Any]],
    out_png: Path,
    *,
    num_samples: int = 20,
    seed: int = 123,
) -> Path:
    """Render a crisp visual QA contact sheet PNG pairing cutouts with reference GT & metadata."""
    chosen = _pick_diverse_samples(records, num_samples, seed)

    ref_font = _load_reference_hebrew_font(24)
    meta_font = ImageFont.load_default(size=13)
    sheet_w = 1360
    pad = 16
    row_items: list[tuple[dict[str, Any], Image.Image, int]] = []
    total_h = 54  # header

    for rec in chosen:
        im = Image.open(dataset_dir / rec["image"]).convert("RGB")
        # Fit cutout nicely within sheet_w - 2*pad while preserving crispness
        max_cw = sheet_w - 2 * pad
        max_ch = 124
        scale = min(1.0, max_cw / max(im.width, 1), max_ch / max(im.height, 1))
        if scale < 1.0:
            im = im.resize(
                (max(32, int(round(im.width * scale))), max(20, int(round(im.height * scale)))),
                Image.Resampling.LANCZOS,
            )
        row_h = im.height + 64
        row_items.append((rec, im, row_h))
        total_h += row_h + 10

    sheet = Image.new("RGB", (sheet_w, total_h + pad), (245, 246, 248))
    dr = ImageDraw.Draw(sheet)
    dr.rectangle((0, 0, sheet_w, 46), fill=(24, 34, 48))
    dr.text(
        (pad, 14),
        f"Hebrew HTR Synthetic QA Sheet ({len(row_items)} diverse samples) - Verify exact RTL order (right-to-left) vs reference GT below each cutout",
        fill=(255, 255, 255),
        font=meta_font,
    )

    y = 54
    for idx, (rec, im, row_h) in enumerate(row_items, start=1):
        dr.rectangle((pad - 6, y, sheet_w - pad + 6, y + row_h), fill=(255, 255, 255), outline=(210, 216, 224))
        # Right-align cutout like RTL Hebrew!
        ix = sheet_w - pad - im.width
        sheet.paste(im, (ix, y + 6))
        dr.rectangle((ix - 1, y + 5, ix + im.width, y + 6 + im.height), outline=(180, 188, 200))

        # Reference logical GT rendered in crisp printed Hebrew (right-aligned directly underneath!)
        vis_gt = _visual_reference_line(rec["text"])
        gt_y = y + im.height + 12
        try:
            gbb = ref_font.getbbox(vis_gt)
            gw = (gbb[2] - gbb[0]) if gbb else 0
        except Exception:
            gw = 0
        gx = max(pad, sheet_w - pad - gw)
        dr.text((gx, gt_y), vis_gt, font=ref_font, fill=(15, 23, 42))

        meta_str = (
            f"#{idx:02d}  {rec['id']}  |  writer={rec['writer']}  |  pen={rec['pen']}  |  "
            f"ruling={rec['ruling']}  |  bleed={rec['bleed']}  |  style={rec['crop_style']}  |  "
            f"3d={rec['page_3d']}  |  src={rec['source']}  |  {rec['size'][0]}x{rec['size'][1]}"
        )
        dr.text((pad, y + im.height + 42), meta_str, font=meta_font, fill=(71, 85, 105))
        y += row_h + 10

    sheet.save(out_png, format="PNG")
    return out_png


def build_qa_html(
    dataset_dir: Path,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    out_html: Path,
    *,
    n_train: int = 40,
    n_val: int = 20,
    seed: int = 123,
    embed_images: bool = False,
) -> Path:
    """Build a self-contained HTML QA browser (native browser RTL text + interactive filters)."""
    rng = random.Random(seed)
    tr_pick = list(train_records)
    vl_pick = list(val_records)
    rng.shuffle(tr_pick)
    rng.shuffle(vl_pick)
    samples = [("train", r) for r in tr_pick[:n_train]] + [("val_heldout", r) for r in vl_pick[:n_val]]

    cards_html: list[str] = []
    for idx, (split, r) in enumerate(samples, start=1):
        badge_cls = "badge-val" if split != "train" else "badge-train"
        if embed_images:
            raw_b = (dataset_dir / r["image"]).read_bytes()
            img_src = "data:image/jpeg;base64," + base64.b64encode(raw_b).decode("ascii")
        else:
            img_src = html.escape(r["image"])
        cards_html.append(
            f"""
            <div class="card" data-split="{split}" data-bleed="{html.escape(r['bleed'])}" data-ruling="{html.escape(r['ruling'])}" data-source="{html.escape(r['source'])}">
              <div class="meta">
                <span class="badge {badge_cls}">{split}</span>
                <b>#{idx:02d}</b> {html.escape(r['id'])}
                · writer: <code>{html.escape(r['writer'])}</code>
                · pen: <b>{html.escape(r['pen'])}</b>
                · ruling: <b>{html.escape(r['ruling'])}</b>
                · bleed: <b>{html.escape(r['bleed'])}</b>
                · style: {html.escape(r['crop_style'])}
                · 3D: {html.escape(r['page_3d'])}
                · src: {html.escape(r['source'])}
                · {r['size'][0]}×{r['size'][1]}
              </div>
              <div class="img-wrap"><img src="{img_src}" loading="lazy" alt="{html.escape(r['id'])}"></div>
              <div class="gt" dir="rtl">{html.escape(r['text'])}</div>
            </div>"""
        )

    doc = f"""<!doctype html>
<html lang="he">
<head>
  <meta charset="utf-8">
  <title>Hebrew HTR Synthetic QA Preview ({len(samples)} samples)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; background: #f3f5f8; color: #0f172a; margin: 0; padding: 20px; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 22px; }}
    .sub {{ color: #475569; font-size: 13px; margin-bottom: 16px; }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; align-items: center; background: #fff; padding: 10px 14px; border-radius: 10px; border: 1px solid #dbe2ea; }}
    select {{ padding: 5px 8px; border-radius: 6px; border: 1px solid #cbd5e1; font-size: 13px; }}
    .card {{ background: #fff; border: 1px solid #dbe2ea; border-radius: 10px; padding: 12px 14px; margin-bottom: 12px; }}
    .meta {{ font-size: 12px; color: #475569; margin-bottom: 8px; line-height: 1.5; }}
    .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-weight: 600; font-size: 11px; margin-right: 4px; }}
    .badge-train {{ background: #dbeafe; color: #1d4ed8; }}
    .badge-val {{ background: #dcfce7; color: #15803d; }}
    .img-wrap {{ text-align: right; background: #f8fafc; padding: 6px; border-radius: 6px; border: 1px solid #e2e8f0; overflow-x: auto; }}
    .img-wrap img {{ max-width: 100%; max-height: 120px; height: auto; display: inline-block; }}
    .gt {{ font-size: 22px; font-weight: 500; margin-top: 8px; padding: 6px 10px; background: #f8fafc; border-radius: 6px; letter-spacing: 0.2px; color: #0f172a; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Hebrew Handwriting HTR Synthetic QA Preview</h1>
    <div class="sub">Showing {len(samples)} samples ({min(n_train, len(train_records))} train + {min(n_val, len(val_records))} held-out writers). Native browser RTL text below each cutout.</div>
    <div class="filters">
      <label>Split: <select id="fSplit"><option value="">All</option><option value="train">train</option><option value="val_heldout">val_heldout</option></select></label>
      <label>Bleed: <select id="fBleed"><option value="">All</option><option value="off">off</option><option value="light">light</option><option value="strong">strong</option><option value="heavy">heavy</option></select></label>
      <label>Source: <select id="fSrc"><option value="">All</option><option value="hewiki_prose">hewiki_prose</option><option value="hebrew_words_bag">hebrew_words_bag</option><option value="rare_char_balanced">rare_char_balanced</option></select></label>
      <span id="fCount" style="margin-left:auto;font-size:13px;color:#475569;"></span>
    </div>
    <div id="list">{''.join(cards_html)}</div>
  </div>
  <script>
    const cards = Array.from(document.querySelectorAll('.card'));
    function apply() {{
      const sp = fSplit.value, bl = fBleed.value, sr = fSrc.value;
      let vis = 0;
      for (const c of cards) {{
        const ok = (!sp || c.dataset.split === sp) && (!bl || c.dataset.bleed === bl) && (!sr || c.dataset.source === sr);
        c.style.display = ok ? '' : 'none';
        if (ok) vis++;
      }}
      fCount.textContent = vis + ' / ' + cards.length + ' shown';
    }}
    fSplit.onchange = fBleed.onchange = fSrc.onchange = apply;
    apply();
  </script>
</body>
</html>"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Generate physics-based single-line RTL Hebrew HTR dataset from document_synth.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory (keep outside git!)")
    p.add_argument("--train-lines", type=int, default=40000, help="Number of training single-line cutouts")
    p.add_argument("--val-lines", type=int, default=1000, help="Number of held-out-writer validation cutouts")
    p.add_argument("--workers", type=int, default=8, help="Number of parallel worker processes")
    p.add_argument("--seed", type=int, default=20261225, help="Base deterministic seed")
    p.add_argument("--writer-split-seed", type=int, default=731, help="Writer-disjoint split seed (default: 731)")
    p.add_argument("--heldout-writers", type=int, default=20, help="Number of held-out writers for validation")
    p.add_argument("--wiki-articles", type=int, default=2500, help="Hebrew Wikipedia articles to fetch for prose corpus (0 to skip)")
    p.add_argument("--corpus-cache", type=Path, default=None, help="Path to cached cleaned Hebrew prose lines file")
    p.add_argument("--corpus-file", type=Path, action="append", default=[],
                   help="Use a local UTF-8 Hebrew text source for training (repeat for multiple sources)")
    p.add_argument("--qa-samples", type=int, default=20, help="Number of samples in qa_sheet.png")
    p.add_argument("--jpeg-quality", type=int, default=93, help="JPEG quality for saved line cutouts")
    p.add_argument("--crossouts", choices=CROSSOUT_MODES, default="off",
                   help="Enable handwritten deletions in training lines; validation stays unchanged")
    p.add_argument("--overcrop-rate", type=float, default=DEFAULT_OVERCROP_RATE,
                   help="Fraction of training lines selected for guarded overcropping (default: 0.05)")
    args = p.parse_args()
    try:
        _resolve_overcrop_rate(args.overcrop_rate, "train")
    except ValueError as exc:
        p.error(str(exc))

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_fonts, val_fonts = split_writer_fonts(seed=args.writer_split_seed, heldout_count=args.heldout_writers)
    assert not ({f["writer"] for f in train_fonts} & {f["writer"] for f in val_fonts}), "Writer overlap detected!"
    print(f"[Fonts] {len(train_fonts)} train writers | {len(val_fonts)} held-out val writers (seed={args.writer_split_seed})", flush=True)

    corpus_path: Path | None = None
    if args.wiki_articles > 0 and (not args.corpus_file or args.val_lines > 0):
        cache_p = args.corpus_cache or (out_dir / "_corpus_cache" / f"hewiki_{args.wiki_articles}.txt")
        try:
            corpus_path = fetch_hewiki_corpus(cache_p, num_articles=args.wiki_articles)
        except Exception as exc:
            print(f"[Corpus] Warning: failed to fetch hewiki ({exc}); falling back to HEBREW_WORDS", flush=True)
            corpus_path = None

    t_all = time.perf_counter()
    train_records: list[dict[str, Any]] = []
    train_stats: dict[str, Any] = {}
    if args.train_lines > 0:
        print(f"[Generate] Building {args.train_lines:,} train lines ({args.workers} workers)...", flush=True)
        train_records, train_stats = generate_split(
            out_dir=out_dir,
            jsonl_name="train.jsonl",
            img_subdir="train_images",
            target_lines=args.train_lines,
            fonts=train_fonts,
            corpus_path=corpus_path,
            corpus_paths=tuple(args.corpus_file),
            base_seed=args.seed,
            texture_split="train",
            workers=args.workers,
            jpeg_quality=args.jpeg_quality,
            crossouts=args.crossouts,
            overcrop_rate=args.overcrop_rate,
        )

    val_records: list[dict[str, Any]] = []
    val_stats: dict[str, Any] = {}
    if args.val_lines > 0:
        print(f"[Generate] Building {args.val_lines:,} held-out-writer val lines ({args.workers} workers)...", flush=True)
        val_records, val_stats = generate_split(
            out_dir=out_dir,
            jsonl_name="val_heldout_writers.jsonl",
            img_subdir="val_images",
            target_lines=args.val_lines,
            fonts=val_fonts,
            corpus_path=corpus_path,
            base_seed=args.seed + 50_000_000,
            texture_split="holdout",
            workers=args.workers,
            jpeg_quality=args.jpeg_quality,
        )

    n_qa_tr = args.qa_samples // 2 if (train_records and val_records) else (args.qa_samples if train_records else 0)
    n_qa_vl = args.qa_samples - n_qa_tr if val_records else 0
    qa_pool = _pick_diverse_samples(train_records, n_qa_tr, args.seed) + _pick_diverse_samples(val_records, n_qa_vl, args.seed + 1)
    if not qa_pool:
        qa_pool = train_records or val_records
    qa_png = build_qa_sheet(out_dir, qa_pool, out_dir / "qa_sheet.png", num_samples=len(qa_pool), seed=args.seed)
    qa_html = build_qa_html(out_dir, _pick_diverse_samples(train_records, 48, args.seed + 2), _pick_diverse_samples(val_records, 24, args.seed + 3), out_dir / "qa_preview.html", n_train=48, n_val=24, seed=args.seed)

    total_sec = round(time.perf_counter() - t_all, 2)
    full_stats = {
        "generator": "document_synth.htr_lines",
        "seed": args.seed,
        "writer_split_seed": args.writer_split_seed,
        "crossouts": args.crossouts,
        "overcrop_rate": args.overcrop_rate,
        "total_elapsed_sec": total_sec,
        "corpus_cache": str(corpus_path) if corpus_path else None,
        "train_corpus_files": [str(path) for path in args.corpus_file],
        "train": train_stats,
        "val_heldout_writers": val_stats,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(full_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved dataset to {out_dir} in {total_sec:.1f}s", flush=True)
    print(f"  QA sheet:   {qa_png}", flush=True)
    print(f"  QA preview: {qa_html}", flush=True)
    print(f"  Stats:      {out_dir / 'dataset_stats.json'}", flush=True)


if __name__ == "__main__":
    main()
