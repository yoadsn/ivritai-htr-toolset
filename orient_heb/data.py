"""Synthetic 4-rotation Hebrew orientation dataset + frozen 180-sample real donated eval loader.

Label convention (matches ``orient_heb.model``):
  - ``label in {0, 1, 2, 3}`` corresponds to ``rot_cw_deg = label * 90`` in ``{0, 90, 180, 270}``:
    the **clockwise** rotation required to restore the input image to upright Hebrew.
  - Therefore, to corrupt an upright image into an example with ground-truth label ``rot_cw_deg``,
    we rotate the upright image clockwise by ``(360 - rot_cw_deg) % 360`` so that applying
    ``apply_cw_rotation_pil(corrupted, rot_cw_deg)`` restores the exact upright image.
  - NEVER applies horizontal or vertical flips (mirroring corrupts Hebrew glyphs and RTL layout).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset

from document_synth.synth import SynthConfig, generate_full_page
from orient_heb.model import (
    CW_DEGREES,
    apply_cw_rotation_pil,
    cw_deg_to_class,
    letterbox_square_pil,
    pil_to_rgb01_tensor,
)

DEFAULT_DONATED_MANIFEST = Path(__file__).resolve().parent / "donated_orientations_2026_12.json"


def corrupt_upright_for_label(im_upright: Image.Image, target_cw_deg: int) -> Image.Image:
    """Rotate an upright PIL image so that ``target_cw_deg`` CW restores it to upright."""
    corrupt_cw = (360 - (int(target_cw_deg) % 360)) % 360
    return apply_cw_rotation_pil(im_upright, corrupt_cw)


def _rotate_array_cw(arr: np.ndarray, cw_deg: int) -> np.ndarray:
    """Rotate a 2D or 3D (H, W[, C]) numpy array clockwise by ``cw_deg`` in {0, 90, 180, 270}."""
    k_cw = (int(cw_deg) % 360) // 90
    if k_cw == 0:
        return arr
    # np.rot90 k=+1 is CCW, so k=-k_cw is CW
    return np.ascontiguousarray(np.rot90(arr, k=-k_cw, axes=(0, 1)))


def _letterbox_mask_square(mask_2d: np.ndarray, side: int) -> torch.Tensor:
    """Letterbox a 2D float32 mask identically to ``letterbox_square_pil`` into ``[1, side, side]``."""
    h, w = mask_2d.shape[:2]
    s = int(side)
    scale = float(s) / float(max(w, h, 1))
    nw = max(1, min(s, int(round(w * scale))))
    nh = max(1, min(s, int(round(h * scale))))
    if s % 2 == 0:
        nw = max(2, min(s, (nw // 2) * 2))
        nh = max(2, min(s, (nh // 2) * 2))
    t = torch.from_numpy(np.ascontiguousarray(mask_2d, dtype=np.float32))[None, None, :, :]
    if (nh, nw) != (h, w):
        t = F.interpolate(t, size=(nh, nw), mode="area" if (nh < h or nw < w) else "bilinear")
    canvas = torch.zeros((1, 1, s, s), dtype=torch.float32)
    ox = (s - nw) // 2
    oy = (s - nh) // 2
    canvas[:, :, oy : oy + nh, ox : ox + nw] = t.clamp(0.0, 1.0)
    return canvas.squeeze(0)  # [1, s, s]


def _letterbox_char_map_square(
    cmap_chw: np.ndarray,
    rot_h: int,
    rot_w: int,
    side: int = 64,
) -> torch.Tensor:
    """Letterbox a ``[C, G, G]`` binary char presence map using ``(rot_h, rot_w)`` aspect ratio into ``[C, side, side]``."""
    C = int(cmap_chw.shape[0])
    s = int(side)
    scale = float(s) / float(max(rot_w, rot_h, 1))
    nw = max(1, min(s, int(round(rot_w * scale))))
    nh = max(1, min(s, int(round(rot_h * scale))))
    if s % 2 == 0:
        nw = max(2, min(s, (nw // 2) * 2))
        nh = max(2, min(s, (nh // 2) * 2))
    t = torch.from_numpy(np.ascontiguousarray(cmap_chw, dtype=np.float32)).unsqueeze(0)  # [1, C, G, G]
    if (nh, nw) != (int(cmap_chw.shape[1]), int(cmap_chw.shape[2])):
        t = F.adaptive_max_pool2d(t, (nh, nw))
    canvas = torch.zeros((C, s, s), dtype=torch.uint8)
    ox = (s - nw) // 2
    oy = (s - nh) // 2
    canvas[:, oy : oy + nh, ox : ox + nw] = (t[0] > 0.5).to(dtype=torch.uint8)
    return canvas


def sample_orient_synth_config(
    rng: np.random.Generator,
    *,
    hebrew_hand_ratio: float = 0.86,
    pure_neg_ratio: float = 0.02,
    heavy_bleed_ratio: float = 0.25,
    faint_ink_ratio: float = 0.14,
    texture_split: str = "train",
    exotic_split: str = "train",
) -> tuple[SynthConfig, int, int]:
    """Sample a strictly Hebrew-focused full-page SynthConfig + (page_w, page_h).

    Zero full-page LTR/non-Hebrew OOD scripts: focuses on Hebrew handwriting (``hebrew_hand``),
    with a small slice of ``hebrew_all`` (mixed print/hand), ``digital_notes``, and
    ``pure_negative`` (for the blank-page ink guard). Occasional interwoven digits/tokens
    (<=10%) occur naturally inside ``hebrew_hand``.
    """
    seed = int(rng.integers(0, 2**31 - 1))
    u = float(rng.random())
    if u < pure_neg_ratio:
        domain = "pure_negative"
    else:
        p_hand = float(np.clip(hebrew_hand_ratio, 0.50, 0.98))
        rem = max(0.0, 1.0 - p_hand)
        p_all = rem * 0.72
        p_dig = rem - p_all
        domain = str(rng.choice(["hebrew_hand", "hebrew_all", "digital_notes"], p=[p_hand, p_all, p_dig]))

    # Diverse compositions with strong weight on sparse_partial & page_on_surround (matching real notes/cards)
    comp = str(
        rng.choice(
            ["full_dense", "page_on_surround", "sparse_partial", "two_page_spread", "digital_screen"],
            p=[0.22, 0.32, 0.28, 0.12, 0.06],
        )
    )
    if domain == "digital_notes":
        comp = "digital_screen"

    # Mix structured layouts heavily, including native high-res close-up sticky notes (`note`, `note_list`)
    # where a small piece of paper fills the frame with large-to-normal vector-rendered cursive Hebrew
    # (zero pixel upscaling/extrapolation).
    layout = "off"
    if domain != "pure_negative" and comp not in ("two_page_spread", "digital_screen") and rng.random() < 0.56:
        layout = str(
            rng.choice(
                ["note", "note_list", "list", "prose_list", "a4", "a5", "alternating"],
                p=[0.26, 0.18, 0.16, 0.14, 0.10, 0.10, 0.06],
            )
        )

    is_closeup_note = layout in ("note", "note_list")
    if is_closeup_note and comp == "full_dense":
        comp = str(rng.choice(["page_on_surround", "sparse_partial"], p=[0.65, 0.35]))

    # Balanced portrait / landscape / square native page sizes so aspect ratio NEVER leaks rotation.
    # Close-up notes render natively at 960..1216px (so large cursive strokes are crisp, never upscaled!).
    if comp == "two_page_spread":
        sizes = [(960, 672), (896, 640), (1024, 704)]
    elif is_closeup_note:
        sizes = [
            (1024, 1024),
            (1024, 1216),
            (1216, 1024),
            (960, 1152),
            (1152, 960),
            (1152, 1152),
        ]
    else:
        sizes = [
            (704, 960),
            (768, 1024),
            (640, 896),
            (896, 640),
            (960, 704),
            (832, 832),
        ]
    page_w, page_h = sizes[int(rng.integers(0, len(sizes)))]

    bleed = "heavy" if float(rng.random()) < heavy_bleed_ratio else "auto"
    pen = (
        str(rng.choice(["faint_pencil", "graphite"], p=[0.65, 0.35]))
        if float(rng.random()) < faint_ink_ratio
        else "auto"
    )
    # Close-up sticky notes are mostly blank paper (unruled) with natural ballpoint/gel/marker pen scales
    ruling = "blank" if (is_closeup_note and float(rng.random()) < 0.72) else "auto"
    if is_closeup_note:
        stroke_scale = str(rng.choice(["fine", "medium", "thick"], p=[0.42, 0.40, 0.18]))
    else:
        stroke_scale = str(rng.choice(["auto", "micro", "fine", "medium", "thick"], p=[0.36, 0.14, 0.26, 0.16, 0.08]))

    cfg = SynthConfig(
        size=384,
        domain=domain,
        pen=pen,
        ruling=ruling,
        stroke_scale=stroke_scale,
        bleed=bleed,
        curl="auto",
        clutter="auto",
        annotations="auto",
        degrade="auto",
        composition=comp,
        layout=layout,
        allow_curl_rot90=False,
        return_char_map=True,
        texture_split=texture_split,
        exotic_split=exotic_split,
        hard_shadows=True,
        page_3d="auto",
        bg_depth="auto",
        seed=seed,
    )
    return cfg, page_w, page_h


def build_orient_sample_from_page(
    page: dict[str, Any],
    target_cw_deg: int,
    *,
    glance_size: int = 768,
    detail_size: int = 1024,
    fill_rgb: tuple[int, int, int] = (232, 230, 225),
) -> dict[str, Any]:
    """Convert one upright ``generate_full_page`` dict into a rotated Orient Heb sample."""
    corrupt_cw = (360 - (int(target_cw_deg) % 360)) % 360
    rgb_u8 = _rotate_array_cw(np.asarray(page["raster"], dtype=np.uint8), corrupt_cw)
    alpha_gt = _rotate_array_cw(np.asarray(page["alpha_gt"], dtype=np.float32), corrupt_cw)
    dist_gt = _rotate_array_cw(np.asarray(page["distractor_gt"], dtype=np.float32), corrupt_cw)

    im_rot = Image.fromarray(rgb_u8, mode="RGB")
    sq_detail, _ = letterbox_square_pil(im_rot, detail_size, fill_rgb=fill_rgb)
    detail_t = pil_to_rgb01_tensor(sq_detail)  # [3, detail_size, detail_size]
    if detail_size == glance_size:
        glance_t = detail_t
    else:
        glance_t = F.interpolate(
            detail_t.unsqueeze(0), size=(glance_size, glance_size), mode="area"
        ).squeeze(0)

    mask_side = glance_size // 2
    alpha_t = _letterbox_mask_square(alpha_gt, mask_side)
    dist_t = _letterbox_mask_square(dist_gt, mask_side)

    raw_cmap = page.get("char_map_gt")
    if raw_cmap is not None:
        k_cw = (int(corrupt_cw) % 360) // 90
        cmap_rot = np.ascontiguousarray(np.rot90(raw_cmap, k=-k_cw, axes=(1, 2))) if k_cw else raw_cmap
        char_map_t = _letterbox_char_map_square(cmap_rot, rgb_u8.shape[0], rgb_u8.shape[1], side=64)
    else:
        char_map_t = torch.zeros((37, 64, 64), dtype=torch.uint8)

    is_blank = float((alpha_gt > 0.25).mean()) < 0.001
    label = cw_deg_to_class(target_cw_deg)

    return {
        "glance_rgb": glance_t,
        "detail_rgb": detail_t,
        "alpha_gt": alpha_t,
        "distractor_gt": dist_t,
        "char_map_gt": char_map_t,
        "label": torch.tensor(label, dtype=torch.long),
        "is_blank": torch.tensor(is_blank, dtype=torch.bool),
        "rot_cw_deg": int(target_cw_deg) % 360,
    }


PAIRED_4ROT_ORDER = (0, 180, 90, 270)


class OrientHebSynthDataset(IterableDataset):
    """Infinite streaming synthetic dataset with paired-4 or uniform 4-way CW rotation labels.

    When ``paired_4rot=True`` (default), each generated synthetic page emits all 4 rotations
    in ``(0°, 180°, 90°, 270°)`` order consecutively from the same worker:
      - With on-device ``batch_size=4``: every microbatch has all 4 rotations of the same page.
      - With on-device ``batch_size=2, grad_accum=2``: microbatch 1 has opposite pair ``(0°, 180°)``
        and microbatch 2 has ``(90°, 270°)``, keeping on-device VRAM <=2 while giving every optimizer
        step exact paired 4-way balance and pure polarity gradients.
    """

    def __init__(
        self,
        *,
        glance_size: int = 768,
        detail_size: int = 1024,
        base_seed: int = 42,
        hebrew_hand_ratio: float = 0.86,
        pure_neg_ratio: float = 0.02,
        heavy_bleed_ratio: float = 0.25,
        faint_ink_ratio: float = 0.14,
        paired_4rot: bool = True,
        texture_split: str = "train",
        exotic_split: str = "train",
    ) -> None:
        super().__init__()
        self.glance_size = int(glance_size)
        self.detail_size = int(detail_size)
        self.base_seed = int(base_seed)
        self.hebrew_hand_ratio = float(hebrew_hand_ratio)
        self.pure_neg_ratio = float(pure_neg_ratio)
        self.heavy_bleed_ratio = float(heavy_bleed_ratio)
        self.faint_ink_ratio = float(faint_ink_ratio)
        self.paired_4rot = bool(paired_4rot)
        self.texture_split = str(texture_split)
        self.exotic_split = str(exotic_split)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.base_seed + wid * 100_003)
        while True:
            cfg, pw, ph = sample_orient_synth_config(
                rng,
                hebrew_hand_ratio=self.hebrew_hand_ratio,
                pure_neg_ratio=self.pure_neg_ratio,
                heavy_bleed_ratio=self.heavy_bleed_ratio,
                faint_ink_ratio=self.faint_ink_ratio,
                texture_split=self.texture_split,
                exotic_split=self.exotic_split,
            )
            page = generate_full_page(cfg, page_w=pw, page_h=ph)
            bg_v = int(rng.integers(212, 244))
            fill_rgb = (bg_v, bg_v - 2, bg_v - 5)
            if self.paired_4rot:
                for target_cw in PAIRED_4ROT_ORDER:
                    yield build_orient_sample_from_page(
                        page,
                        target_cw,
                        glance_size=self.glance_size,
                        detail_size=self.detail_size,
                        fill_rgb=fill_rgb,
                    )
            else:
                target_cw = int(CW_DEGREES[int(rng.integers(0, 4))])
                yield build_orient_sample_from_page(
                    page,
                    target_cw,
                    glance_size=self.glance_size,
                    detail_size=self.detail_size,
                    fill_rgb=fill_rgb,
                )


def build_fixed_synth_val_suite(
    n_pages: int = 32,
    *,
    glance_size: int = 768,
    detail_size: int = 1024,
    seed: int = 20261219,
) -> list[dict[str, Any]]:
    """Build a deterministic fixed synthetic validation suite covering all 4 rotations evenly.

    Uses ``texture_split="holdout"`` and ``exotic_split="holdout"``, heavily focused on
    handwritten Hebrew (92% ``hebrew_hand``) across hard regimes (full_dense prose, sparse notes,
    faint ink, heavy bleed, spreads). The first 6 visual debug probes are strictly ``hebrew_hand``.
    """
    rng = np.random.default_rng(int(seed))
    suite: list[dict[str, Any]] = []
    for i in range(int(n_pages)):
        cfg, pw, ph = sample_orient_synth_config(
            rng,
            hebrew_hand_ratio=0.92,
            pure_neg_ratio=0.0,
            heavy_bleed_ratio=0.30,
            faint_ink_ratio=0.18,
            texture_split="holdout",
            exotic_split="holdout",
        )
        if i < 6:
            cfg.domain = "hebrew_hand"
            if cfg.composition == "digital_screen":
                cfg.composition = "page_on_surround"
        page = generate_full_page(cfg, page_w=pw, page_h=ph)
        target_cw = CW_DEGREES[i % 4]
        sample = build_orient_sample_from_page(
            page,
            target_cw,
            glance_size=glance_size,
            detail_size=detail_size,
        )
        sample["name"] = f"val_{i:03d}_{cfg.domain}_{cfg.composition}_cw{target_cw}"
        sample["monitor_only"] = False
        suite.append(sample)
    return suite


def build_monitor_donated_probes(
    monitor_dir: str | Path,
    *,
    manifest_path: str | Path = DEFAULT_DONATED_MANIFEST,
    glance_size: int = 768,
    detail_size: int = 1024,
    probe_specs: tuple[tuple[str, int], ...] = (
        ("01f5b921-c5b2-45ae-9751-95fc213e7348", 180),
        ("7938aced-19f1-4a58-8c6d-f13905094e52", 90),
    ),
) -> list[dict[str, Any]]:
    """Build 1–2 visual-monitoring-only real donated probes (NEVER used in val metrics or ckpt selection)."""
    mdir = Path(monitor_dir)
    if not mdir.is_dir():
        return []
    gt_map: dict[str, int] = {}
    mp = Path(manifest_path)
    if mp.is_file():
        try:
            for item in json.loads(mp.read_text(encoding="utf-8")).get("samples", []):
                gt_map[str(item["uid"])] = int(item["cw_deg_to_upright"]) % 360
        except Exception:
            pass

    probes: list[dict[str, Any]] = []
    for uid, target_cw in probe_specs:
        img_p = mdir / f"{uid}.jpg"
        if not img_p.is_file():
            continue
        raw_im = Image.open(img_p).convert("RGB")
        upright_im = apply_cw_rotation_pil(raw_im, gt_map.get(uid, 0))
        test_im = corrupt_upright_for_label(upright_im, target_cw)
        sq_detail, _ = letterbox_square_pil(test_im, detail_size)
        detail_t = pil_to_rgb01_tensor(sq_detail)
        glance_t = (
            detail_t
            if detail_size == glance_size
            else F.interpolate(detail_t.unsqueeze(0), size=(glance_size, glance_size), mode="area").squeeze(0)
        )
        probes.append(
            {
                "name": f"donated_{uid[:8]}_cw{target_cw} [monitor-only]",
                "glance_rgb": glance_t,
                "detail_rgb": detail_t,
                "alpha_gt": None,
                "distractor_gt": None,
                "label": torch.tensor(cw_deg_to_class(target_cw), dtype=torch.long),
                "is_blank": torch.tensor(False, dtype=torch.bool),
                "rot_cw_deg": int(target_cw) % 360,
                "monitor_only": True,
            }
        )
    return probes


def load_verified_donated_manifest(manifest_path: str | Path = DEFAULT_DONATED_MANIFEST) -> dict[str, Any]:
    p = Path(manifest_path)
    return json.loads(p.read_text(encoding="utf-8"))


def iter_verified_donated_eval(
    manifest_path: str | Path = DEFAULT_DONATED_MANIFEST,
    *,
    donated_dir: str | Path | None = None,
    rotations: tuple[int, ...] = CW_DEGREES,
) -> list[dict[str, Any]]:
    """Load the frozen human-verified donated orientation suite (45 × 4 = 180 real test cases).

    Every image is first normalized to guaranteed upright using its human-verified
    ``cw_deg_to_upright``, then rotated into each ``target_cw_deg`` in ``rotations``
    so that applying ``target_cw_deg`` CW restores the upright page.
    """
    manifest = load_verified_donated_manifest(manifest_path)
    src_dir = Path(donated_dir) if donated_dir is not None else Path(manifest["source_dir"])
    cases: list[dict[str, Any]] = []
    for item in manifest["samples"]:
        uid = str(item["uid"])
        gt_raw_cw = int(item["cw_deg_to_upright"]) % 360
        img_path = src_dir / f"{uid}.jpg"
        if not img_path.is_file():
            raise FileNotFoundError(f"Verified donated image not found: {img_path}")
        raw_im = Image.open(img_path).convert("RGB")
        upright_im = apply_cw_rotation_pil(raw_im, gt_raw_cw)
        for target_cw in rotations:
            test_im = corrupt_upright_for_label(upright_im, target_cw)
            cases.append(
                {
                    "uid": uid,
                    "source_raw_cw": gt_raw_cw,
                    "target_cw_deg": int(target_cw) % 360,
                    "label": cw_deg_to_class(target_cw),
                    "image": test_im,
                }
            )
    return cases
