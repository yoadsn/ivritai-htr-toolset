"""Orient Heb: Dual-Stream 4-Way Hebrew Page Orientation Detector (Option B).

Standalone, pre-ORLI orientation classifier ({0°, 90°, 180°, 270°} clockwise
correction to upright) combining:
  - Stream 1 (Glance): Square letterboxed 9-ch R_lum ConvNeXtV2-Atto + aux α_ink
    FPN + noise-robust quantile margin/axis projections + ink-bbox CoordConv 8×8 grid.
  - Stream 2 (Detail): Vectorized GPU ink-guided native-res crop sampler (6 interior
    + 4 block edges + 2 full-page fallback crops) + shared ConvNeXtV2-Atto + gated
    Attention MIL (+ exact 4-way equivariant TTA).
"""

from orient_heb.model import (
    CW_DEGREES,
    OrientHebConfig,
    OrientHebModel,
    apply_cw_rotation_pil,
    apply_cw_rotation_tensor,
    compute_orient_heb_loss,
    cw_deg_to_class,
    cw_to_pil_ccw,
    letterbox_square_pil,
    pick_device,
)

__all__ = [
    "CW_DEGREES",
    "OrientHebConfig",
    "OrientHebModel",
    "apply_cw_rotation_pil",
    "apply_cw_rotation_tensor",
    "compute_orient_heb_loss",
    "cw_deg_to_class",
    "cw_to_pil_ccw",
    "letterbox_square_pil",
    "pick_device",
]
