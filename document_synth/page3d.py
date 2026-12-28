"""Lean 3D Page-in-a-Box renderer for realistic curved, folded, and rolled documents.

Renders a flat paper canvas (linear RGB, ink alpha, distractor mask) onto a true 3D
parametric page mesh P(s, t) = (X, Y, Z), places flat background plane(s) underneath
(near table at Z=0 and/or far defocused floor at Z=-D_far), illuminates the scene with
3D directional + hemisphere lighting and height-proportional drop shadows, and projects
all channels through the exact same pinhole 3D camera.

Pure NumPy + SciPy (~15-35 ms on CPU, zero OpenGL/Blender dependencies).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

PAGE_3D_MODES = (
    "auto",
    "off",
    "flat_tilted",
    "arch",
    "unfolded_fold",
    "rolled_corner",
    "crumpled_wave",
    "combo",
    "random",
)

BG_DEPTH_MODES = (
    "auto",
    "table",
    "far_floor",
    "table_and_floor",
)


@dataclass
class Page3DSpec:
    geometry_mode: str
    bg_depth: str
    framing: str
    # Page world dimensions (width = 1.0, height = aspect)
    aspect: float
    # Deformation parameters
    arch_enabled: bool = False
    arch_side: str = "left"  # left | right | top
    arch_amp: float = 0.0
    arch_spine_ao: float = 0.0
    wave_amp: float = 0.0
    wave_freq_x: float = 1.5
    wave_freq_y: float = 1.2
    wave_phase_x: float = 0.0
    wave_phase_y: float = 0.0
    # Unfolded creases: list of (axis_angle_rad, offset, dihedral_rad, sign, radius)
    folds: tuple[tuple[float, float, float, float, float], ...] = ()
    # Rolled / lifted corner or edge: (axis_angle_rad, line_offset, radius, max_phi_hint)
    roll: tuple[float, float, float] | None = None
    # Camera
    cam_tilt_deg: float = 12.0
    cam_az_deg: float = 0.0
    cam_roll_deg: float = 0.0
    cam_vfov_deg: float = 46.0
    # Lighting
    light_elev_deg: float = 54.0
    light_az_deg: float = -40.0
    ambient: float = 0.42
    diffuse: float = 0.62
    specular: float = 0.08
    # Background geometry
    far_floor_z: float = -0.85
    table_edge_angle: float = 0.0
    table_edge_offset: float = 0.35
    dof_strength: float = 1.0


def _sample_surface_deformation(
    rng: np.random.Generator,
    geometry_mode: str,
    bg_depth: str,
    framing: str,
    aspect: float,
) -> Page3DSpec:
    mode = geometry_mode
    if mode == "random":
        mode = str(
            rng.choice(
                ["arch", "unfolded_fold", "rolled_corner", "crumpled_wave", "flat_tilted", "combo"],
                p=[0.24, 0.24, 0.20, 0.12, 0.10, 0.10],
            )
        )

    bg = bg_depth
    if bg == "auto":
        bg = str(rng.choice(["table", "table_and_floor", "far_floor"], p=[0.62, 0.22, 0.16]))

    spec = Page3DSpec(
        geometry_mode=mode,
        bg_depth=bg,
        framing=framing,
        aspect=float(aspect),
    )

    # 1. Arch / open-book spine
    if mode in ("arch", "combo"):
        spec.arch_enabled = True
        spec.arch_side = str(rng.choice(["left", "right", "top"], p=[0.46, 0.46, 0.08]))
        spec.arch_amp = float(rng.uniform(0.08, 0.19))
        spec.arch_spine_ao = float(rng.uniform(0.18, 0.42))
        spec.wave_amp = float(rng.uniform(0.008, 0.024))
        spec.wave_freq_x = float(rng.uniform(1.0, 2.2))
        spec.wave_freq_y = float(rng.uniform(0.8, 1.8))
        spec.wave_phase_x = float(rng.uniform(0.0, 2.0 * math.pi))
        spec.wave_phase_y = float(rng.uniform(0.0, 2.0 * math.pi))

    # 2. Unfolded creases (half-fold, tri-fold, cross-fold)
    if mode == "unfolded_fold" or (mode == "combo" and rng.random() < 0.55):
        fold_kind = str(rng.choice(["half_h", "tri_h", "cross", "half_v"], p=[0.32, 0.30, 0.24, 0.14]))
        folds_list: list[tuple[float, float, float, float, float]] = []
        if fold_kind == "half_h":
            ang = math.pi * 0.5 + math.radians(float(rng.uniform(-4.0, 4.0)))
            off = float(rng.uniform(-0.06, 0.06)) * aspect
            dihed = math.radians(float(rng.uniform(16.0, 38.0)))
            sgn = float(rng.choice([-1.0, 1.0]))
            rad = float(rng.uniform(0.006, 0.014))
            folds_list.append((ang, off, dihed, sgn, rad))
        elif fold_kind == "half_v":
            ang = math.radians(float(rng.uniform(-4.0, 4.0)))
            off = float(rng.uniform(-0.06, 0.06))
            dihed = math.radians(float(rng.uniform(16.0, 36.0)))
            sgn = float(rng.choice([-1.0, 1.0]))
            rad = float(rng.uniform(0.006, 0.014))
            folds_list.append((ang, off, dihed, sgn, rad))
        elif fold_kind == "tri_h":
            base_skew = math.radians(float(rng.uniform(-3.0, 3.0)))
            z_fold = rng.random() < 0.55
            s1 = float(rng.choice([-1.0, 1.0]))
            s2 = -s1 if z_fold else s1
            for frac, sgn in [(-0.165, s1), (0.165, s2)]:
                ang = math.pi * 0.5 + base_skew + math.radians(float(rng.uniform(-1.5, 1.5)))
                off = (frac + float(rng.uniform(-0.025, 0.025))) * aspect
                dihed = math.radians(float(rng.uniform(14.0, 30.0)))
                rad = float(rng.uniform(0.005, 0.013))
                folds_list.append((ang, off, dihed, sgn, rad))
        else:  # cross fold (horizontal + vertical)
            for base_ang, span in [(math.pi * 0.5, aspect), (0.0, 1.0)]:
                ang = base_ang + math.radians(float(rng.uniform(-3.5, 3.5)))
                off = float(rng.uniform(-0.05, 0.05)) * span
                dihed = math.radians(float(rng.uniform(12.0, 28.0)))
                sgn = float(rng.choice([-1.0, 1.0]))
                rad = float(rng.uniform(0.006, 0.014))
                folds_list.append((ang, off, dihed, sgn, rad))
        spec.folds = tuple(folds_list)
        if spec.wave_amp == 0.0:
            spec.wave_amp = float(rng.uniform(0.004, 0.014))
            spec.wave_freq_x = float(rng.uniform(0.9, 1.8))
            spec.wave_freq_y = float(rng.uniform(0.9, 1.8))
            spec.wave_phase_x = float(rng.uniform(0.0, 2.0 * math.pi))
            spec.wave_phase_y = float(rng.uniform(0.0, 2.0 * math.pi))

    # 3. Rolled / lifted corner or edge
    if mode == "rolled_corner" or (mode == "combo" and not spec.folds):
        corner_idx = int(rng.integers(0, 4))
        # Corner directions in (x, y) where x in [-0.5, 0.5], y in [-0.5*aspect, 0.5*aspect]
        sx_c = 1.0 if corner_idx in (1, 3) else -1.0
        sy_c = 1.0 if corner_idx in (2, 3) else -1.0
        if rng.random() < 0.22:
            # Edge roll (mostly bottom or right edge)
            if rng.random() < 0.55:
                ang = math.pi * 0.5 + math.radians(float(rng.uniform(-12.0, 12.0)))
            else:
                ang = math.radians(float(rng.uniform(-12.0, 12.0)))
        else:
            ang = math.atan2(sy_c * float(rng.uniform(0.65, 1.35)), sx_c * float(rng.uniform(0.65, 1.35)))
        # Compute maximum projection of the 4 page corners along e = (cos(ang), sin(ang))
        ex, ey = math.cos(ang), math.sin(ang)
        c_max = 0.5 * abs(ex) + 0.5 * aspect * abs(ey)
        # Curl strip depth from the outermost corner inward
        if mode == "rolled_corner" and rng.random() < 0.52:
            # Strong >90 deg rolled-back corner showing the paper's reverse side!
            strip_depth = float(rng.uniform(0.24, 0.42))
            radius = float(rng.uniform(0.075, 0.135))
            # Ensure max phi reaches ~115..195 deg
            radius = min(radius, strip_depth / float(rng.uniform(2.05, 3.10)))
        else:
            # Lifted corner / gently curled edge (<85 deg)
            strip_depth = float(rng.uniform(0.18, 0.40))
            radius = strip_depth / float(rng.uniform(0.55, 1.30))
        line_offset = c_max - strip_depth
        spec.roll = (ang, line_offset, radius)

    # 4. Crumpled / loose wave sheet
    if mode == "crumpled_wave":
        spec.wave_amp = float(rng.uniform(0.035, 0.085))
        spec.wave_freq_x = float(rng.uniform(1.4, 2.8))
        spec.wave_freq_y = float(rng.uniform(1.2, 2.6))
        spec.wave_phase_x = float(rng.uniform(0.0, 2.0 * math.pi))
        spec.wave_phase_y = float(rng.uniform(0.0, 2.0 * math.pi))
        # Subtle edge lift
        if rng.random() < 0.60:
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            ex, ey = math.cos(ang), math.sin(ang)
            c_max = 0.5 * abs(ex) + 0.5 * aspect * abs(ey)
            strip_depth = float(rng.uniform(0.20, 0.38))
            radius = strip_depth / float(rng.uniform(0.35, 0.85))
            spec.roll = (ang, c_max - strip_depth, radius)

    # 5. Camera pose (realistic handheld smartphone tilt + roll)
    if mode == "flat_tilted":
        spec.cam_tilt_deg = float(rng.uniform(12.0, 34.0))
    else:
        spec.cam_tilt_deg = float(rng.uniform(5.0, 28.0))
    spec.cam_az_deg = float(rng.uniform(0.0, 360.0))
    spec.cam_roll_deg = float(rng.uniform(-14.0, 14.0))
    spec.cam_vfov_deg = float(rng.uniform(38.0, 56.0))

    # 6. Lighting (overhead/raking lamp so creases & curls read clearly!)
    if spec.folds:
        # Bias light slightly raking across creases so fold facets show realistic shading
        spec.light_elev_deg = float(rng.uniform(28.0, 58.0))
    else:
        spec.light_elev_deg = float(rng.uniform(34.0, 68.0))
    spec.light_az_deg = float(rng.uniform(0.0, 360.0))
    spec.ambient = float(rng.uniform(0.34, 0.52))
    spec.diffuse = float(rng.uniform(0.54, 0.72))
    spec.specular = float(rng.uniform(0.04, 0.14))

    # 7. Background plane geometry
    spec.far_floor_z = -float(rng.uniform(0.45, 1.55))
    spec.table_edge_angle = float(rng.uniform(0.0, 2.0 * math.pi))
    # Table edge passes near one side/corner of the page so both table & far floor are visible
    spec.table_edge_offset = float(rng.uniform(0.20, 0.48))
    spec.dof_strength = float(rng.uniform(0.75, 1.35))
    return spec


def _eval_surface_raw(
    s: np.ndarray,
    t: np.ndarray,
    spec: Page3DSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D coordinates (X, Y, Z) and local ambient occlusion AO(s, t) before Z-flooring."""
    x = (s - 0.5).astype(np.float32)
    y = ((t - 0.5) * spec.aspect).astype(np.float32)
    z = np.zeros_like(x, dtype=np.float32)
    ao = np.ones_like(x, dtype=np.float32)

    # 1. Open-book spine arch with 1D isometric arc-length foreshortening
    if spec.arch_enabled and spec.arch_amp > 1e-5:
        if spec.arch_side == "left":
            xi = s
            span = 1.0
        elif spec.arch_side == "right":
            xi = 1.0 - s
            span = 1.0
        else:  # top notepad binding
            xi = t
            span = spec.aspect

        # Build 1D arch profile on 256 samples for exact isometric foreshortening
        u_tab = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        z_tab = (
            spec.arch_amp
            * np.power(np.clip(u_tab, 0.0, 1.0), 0.62)
            * (1.0 - 0.52 * u_tab)
            * (1.0 - np.exp(-u_tab / 0.13))
        ).astype(np.float32)
        dz_du = np.gradient(z_tab, u_tab * span)
        dx_du = np.sqrt(np.clip(1.0 - dz_du * dz_du, 0.18, 1.0))
        arc_x = np.cumsum(dx_du) * (span / (len(u_tab) - 1))
        arc_x -= arc_x[0]
        # Center around original midpoint so page doesn't drift off-center
        arc_x = arc_x - 0.5 * arc_x[-1]

        z_arch = np.interp(xi, u_tab, z_tab).astype(np.float32)
        coord_new = np.interp(xi, u_tab, arc_x).astype(np.float32)
        if spec.arch_side == "left":
            x = coord_new
        elif spec.arch_side == "right":
            x = -coord_new
        else:
            y = coord_new
        z = z + z_arch
        ao = ao * (1.0 - spec.arch_spine_ao * np.exp(-np.clip(xi, 0.0, 1.0) / 0.11)).astype(np.float32)

    # 2. Gentle 2D paper buckle / wave
    if spec.wave_amp > 1e-5:
        w1 = np.sin(x * math.pi * spec.wave_freq_x + spec.wave_phase_x)
        w2 = np.cos(y * math.pi * spec.wave_freq_y / max(spec.aspect, 0.5) + spec.wave_phase_y)
        w3 = np.sin((x + y * 0.7) * math.pi * 1.4 + spec.wave_phase_x * 0.5)
        z = z + (spec.wave_amp * (0.55 * w1 * w2 + 0.45 * w3)).astype(np.float32)

    # 3. Unfolded dihedral creases (sharp normal flip + slight lateral contraction + crease AO)
    for ang, off, dihed, sgn, rad in spec.folds:
        ca, sa = math.cos(ang), math.sin(ang)
        d = x * ca + y * sa - off
        r_dist = np.sqrt(d * d + rad * rad)
        # Valley/ridge height: sharp V with small crease hinge radius
        slope = math.tan(0.5 * dihed)
        z = z + (sgn * slope * (r_dist - rad)).astype(np.float32)
        # Isometric horizontal foreshortening across the sloped facets
        shrink = (1.0 - math.cos(0.5 * dihed)) * (d - np.sign(d) * rad * np.tanh(np.abs(d) / max(rad, 1e-4)))
        x = x - (shrink * ca).astype(np.float32)
        y = y - (shrink * sa).astype(np.float32)
        # Subtle crease trough darkening / fiber stress mark right along the crease line
        crease_band = np.exp(-0.5 * (d / max(rad * 1.15, 1e-4)) ** 2)
        if sgn > 0:
            # Valley trough catches subtle shadow
            ao = ao * (1.0 - 0.14 * crease_band).astype(np.float32)
        else:
            # Mountain ridge catches subtle bright fiber wear
            ao = ao * (1.0 + 0.06 * crease_band).astype(np.float32)

    # 4. Exact cylindrical roll (zero-stretch developable corner/edge roll!)
    if spec.roll is not None:
        ang, line_off, radius = spec.roll
        ca, sa = math.cos(ang), math.sin(ang)
        proj = x * ca + y * sa
        d = np.maximum(0.0, proj - line_off)
        active = d > 0.0
        if np.any(active):
            phi = d / max(radius, 1e-3)
            # Clamp max roll angle to ~215 deg so the curl doesn't spin multiple turns
            phi_eff = np.minimum(phi, 3.75)
            excess = np.maximum(0.0, d - 3.75 * radius)
            delta_e = radius * np.sin(phi_eff) + excess * np.cos(3.75) - d
            delta_z = radius * (1.0 - np.cos(phi_eff)) + excess * np.sin(3.75)
            x = x + (delta_e * ca).astype(np.float32)
            y = y + (delta_e * sa).astype(np.float32)
            z = z + delta_z.astype(np.float32)

    return x, y, z, np.clip(ao, 0.45, 1.12).astype(np.float32)


def _eval_surface(
    s: np.ndarray,
    t: np.ndarray,
    spec: Page3DSpec,
    z_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, y, z, ao = _eval_surface_raw(s, t, spec)
    return x, y, (z - z_floor).astype(np.float32), ao


def _eval_surface_with_normals(
    s: np.ndarray,
    t: np.ndarray,
    spec: Page3DSpec,
    z_floor: float,
    eps: float = 1.5e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact 3D position, unit normal N(s, t), and AO at arbitrary (s, t) coordinates."""
    x, y, z, ao = _eval_surface(s, t, spec, z_floor)
    s_p = np.clip(s + eps, 0.0, 1.0)
    s_m = np.clip(s - eps, 0.0, 1.0)
    t_p = np.clip(t + eps, 0.0, 1.0)
    t_m = np.clip(t - eps, 0.0, 1.0)
    ds = np.maximum(s_p - s_m, 1e-5)
    dt = np.maximum(t_p - t_m, 1e-5)

    xp, yp, zp, _ = _eval_surface(s_p, t, spec, z_floor)
    xm, ym, zm, _ = _eval_surface(s_m, t, spec, z_floor)
    ts_x = (xp - xm) / ds
    ts_y = (yp - ym) / ds
    ts_z = (zp - zm) / ds

    xq, yq, zq, _ = _eval_surface(s, t_p, spec, z_floor)
    xr, yr, zr, _ = _eval_surface(s, t_m, spec, z_floor)
    tt_x = (xq - xr) / dt
    tt_y = (yq - yr) / dt
    tt_z = (zq - zr) / dt

    # N = T_s x T_t points along +Z (toward overhead camera) for flat sheet
    nx = ts_y * tt_z - ts_z * tt_y
    ny = ts_z * tt_x - ts_x * tt_z
    nz = ts_x * tt_y - ts_y * tt_x
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    N = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1).astype(np.float32)
    return x, y, z, N, ao


def _build_camera_basis(
    spec: Page3DSpec,
    target: np.ndarray,
    dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (cam_pos (3,), R_world_to_cam (3, 3)) where camera looks along +Z_cam."""
    tilt = math.radians(spec.cam_tilt_deg)
    az = math.radians(spec.cam_az_deg)
    cam_dir_from_target = np.array(
        [
            math.sin(tilt) * math.cos(az),
            math.sin(tilt) * math.sin(az),
            math.cos(tilt),
        ],
        dtype=np.float32,
    )
    cam_pos = target + dist * cam_dir_from_target

    forward = target - cam_pos
    forward = forward / (np.linalg.norm(forward) + 1e-8)

    # Nominal camera "down" aligns with +Y_world, rotated by cam_roll_deg
    roll = math.radians(spec.cam_roll_deg)
    down_ref = np.array([-math.sin(roll), math.cos(roll), 0.0], dtype=np.float32)
    # In image space (+X right, +Y down, +Z forward = -Z_world):
    # forward=(0,0,-1), down=(0,1,0) => right = forward x down = (+1,0,0), down = right x forward = (0,+1,0)
    right = np.cross(forward, down_ref)
    if np.linalg.norm(right) < 1e-4:
        down_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, down_ref)
    right = right / (np.linalg.norm(right) + 1e-8)
    down = np.cross(right, forward)
    down = down / (np.linalg.norm(down) + 1e-8)

    # Rows are [right, down, forward] so p_cam = R @ (p_world - cam_pos)
    R = np.stack([right, down, forward], axis=0).astype(np.float32)
    return cam_pos.astype(np.float32), R


def _project_points(
    pts_world: np.ndarray,
    cam_pos: np.ndarray,
    R: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points -> (scr (N, 2), z_cam (N,))."""
    rel = pts_world - cam_pos[None, :]
    cam = rel @ R.T
    zc = np.maximum(cam[:, 2], 1e-3)
    sx = fx * (cam[:, 0] / zc) + cx
    sy = fy * (cam[:, 1] / zc) + cy
    return np.stack([sx, sy], axis=-1).astype(np.float32), zc.astype(np.float32)


def _rasterize_mesh_uvz(
    verts_scr: np.ndarray,
    verts_z: np.ndarray,
    verts_uv: np.ndarray,
    tris: np.ndarray,
    H: int,
    W: int,
    allow_self_occlusion: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy perspective-correct z-buffered triangle rasterizer.

    Returns:
        u_buf: (H, W) float32 in [0, 1] (-1 where empty)
        v_buf: (H, W) float32 in [0, 1] (-1 where empty)
        z_buf: (H, W) float32 camera depth (inf where empty)
        front_buf: (H, W) int8 (+1 front face, -1 back face, 0 background)
    """
    p0 = verts_scr[tris[:, 0]]
    p1 = verts_scr[tris[:, 1]]
    p2 = verts_scr[tris[:, 2]]

    x_min = np.maximum(0, np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32))
    x_max = np.minimum(W - 1, np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32))
    y_min = np.maximum(0, np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32))
    y_max = np.minimum(H - 1, np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32))

    # Signed 2x area: positive for front-facing CW/CCW under (+X right, +Y down)
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    valid = (x_max >= x_min) & (y_max >= y_min) & (np.abs(area) > 1e-4)
    idx = np.nonzero(valid)[0]

    u_buf = np.full(H * W, -1.0, dtype=np.float32)
    v_buf = np.full(H * W, -1.0, dtype=np.float32)
    z_buf = np.full(H * W, np.inf, dtype=np.float32)
    front_buf = np.zeros(H * W, dtype=np.int8)
    if idx.size == 0:
        return u_buf.reshape(H, W), v_buf.reshape(H, W), z_buf.reshape(H, W), front_buf.reshape(H, W)

    dx = x_max[idx] - x_min[idx] + 1
    dy = y_max[idx] - y_min[idx] + 1
    counts = dx * dy
    total = int(counts.sum())
    if total == 0:
        return u_buf.reshape(H, W), v_buf.reshape(H, W), z_buf.reshape(H, W), front_buf.reshape(H, W)

    tri_rep = np.repeat(idx, counts)
    offsets = np.cumsum(counts) - counts
    local = np.arange(total, dtype=np.int32) - np.repeat(offsets, counts)
    dx_rep = np.repeat(dx, counts)
    px = np.repeat(x_min[idx], counts) + (local % dx_rep) + 0.5
    py = np.repeat(y_min[idx], counts) + (local // dx_rep) + 0.5

    t0 = tris[tri_rep, 0]
    t1 = tris[tri_rep, 1]
    t2 = tris[tri_rep, 2]
    x0, y0 = verts_scr[t0, 0], verts_scr[t0, 1]
    x1, y1 = verts_scr[t1, 0], verts_scr[t1, 1]
    x2, y2 = verts_scr[t2, 0], verts_scr[t2, 1]
    inv_a = 1.0 / area[tri_rep]

    w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_a
    w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_a
    w2 = 1.0 - w0 - w1

    # Tiny negative tolerance prevents 1-pixel pinhole cracks along shared triangle edges
    inside = (w0 >= -2e-3) & (w1 >= -2e-3) & (w2 >= -2e-3)
    if not np.any(inside):
        return u_buf.reshape(H, W), v_buf.reshape(H, W), z_buf.reshape(H, W), front_buf.reshape(H, W)

    px_i = px[inside].astype(np.int32)
    py_i = py[inside].astype(np.int32)
    w0 = np.clip(w0[inside], 0.0, 1.0)
    w1 = np.clip(w1[inside], 0.0, 1.0)
    w2 = np.clip(w2[inside], 0.0, 1.0)
    t0, t1, t2 = t0[inside], t1[inside], t2[inside]
    tri_in = tri_rep[inside]

    # Perspective-correct interpolation via 1/z
    iz0 = 1.0 / verts_z[t0]
    iz1 = 1.0 / verts_z[t1]
    iz2 = 1.0 / verts_z[t2]
    inv_z = w0 * iz0 + w1 * iz1 + w2 * iz2
    z_pix = 1.0 / np.maximum(inv_z, 1e-6)
    u_pix = (w0 * verts_uv[t0, 0] * iz0 + w1 * verts_uv[t1, 0] * iz1 + w2 * verts_uv[t2, 0] * iz2) * z_pix
    v_pix = (w0 * verts_uv[t0, 1] * iz0 + w1 * verts_uv[t1, 1] * iz1 + w2 * verts_uv[t2, 1] * iz2) * z_pix
    front_pix = np.where(area[tri_in] > 0.0, 1, -1).astype(np.int8)
    pix = py_i * W + px_i

    # Only run pixel-level z-sort if any back-facing triangles exist (self-occlusion!)
    has_back = bool(np.any(area[idx] < 0.0))
    if allow_self_occlusion and has_back:
        order = np.argsort(-z_pix)
        pix = pix[order]
        z_pix = z_pix[order]
        u_pix = u_pix[order]
        v_pix = v_pix[order]
        front_pix = front_pix[order]

    z_buf[pix] = z_pix
    u_buf[pix] = np.clip(u_pix, 0.0, 1.0)
    v_buf[pix] = np.clip(v_pix, 0.0, 1.0)
    front_buf[pix] = front_pix
    return u_buf.reshape(H, W), v_buf.reshape(H, W), z_buf.reshape(H, W), front_buf.reshape(H, W)


def _rasterize_shadow_halfres(
    verts_scr: np.ndarray,
    verts_height: np.ndarray,
    tris: np.ndarray,
    H: int,
    W: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize projected shadow footprint + height-above-receiver at half resolution."""
    sh_h = max(64, H // 2)
    sh_w = max(64, W // 2)
    scr_half = verts_scr * np.array([sh_w / float(W), sh_h / float(H)], dtype=np.float32)

    p0 = scr_half[tris[:, 0]]
    p1 = scr_half[tris[:, 1]]
    p2 = scr_half[tris[:, 2]]
    x_min = np.maximum(0, np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32))
    x_max = np.minimum(sh_w - 1, np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32))
    y_min = np.maximum(0, np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32))
    y_max = np.minimum(sh_h - 1, np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32))
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    valid = (x_max >= x_min) & (y_max >= y_min) & (np.abs(area) > 1e-4)
    idx = np.nonzero(valid)[0]

    mask = np.zeros(sh_h * sh_w, dtype=np.float32)
    h_buf = np.zeros(sh_h * sh_w, dtype=np.float32)
    if idx.size == 0:
        return mask.reshape(sh_h, sh_w), h_buf.reshape(sh_h, sh_w)

    dx = x_max[idx] - x_min[idx] + 1
    dy = y_max[idx] - y_min[idx] + 1
    counts = dx * dy
    total = int(counts.sum())
    if total == 0:
        return mask.reshape(sh_h, sh_w), h_buf.reshape(sh_h, sh_w)

    tri_rep = np.repeat(idx, counts)
    offsets = np.cumsum(counts) - counts
    local = np.arange(total, dtype=np.int32) - np.repeat(offsets, counts)
    dx_rep = np.repeat(dx, counts)
    px = np.repeat(x_min[idx], counts) + (local % dx_rep) + 0.5
    py = np.repeat(y_min[idx], counts) + (local // dx_rep) + 0.5

    t0, t1, t2 = tris[tri_rep, 0], tris[tri_rep, 1], tris[tri_rep, 2]
    x0, y0 = scr_half[t0, 0], scr_half[t0, 1]
    x1, y1 = scr_half[t1, 0], scr_half[t1, 1]
    x2, y2 = scr_half[t2, 0], scr_half[t2, 1]
    inv_a = 1.0 / area[tri_rep]
    w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_a
    w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_a
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -2e-3) & (w1 >= -2e-3) & (w2 >= -2e-3)
    if not np.any(inside):
        return mask.reshape(sh_h, sh_w), h_buf.reshape(sh_h, sh_w)

    px_i = px[inside].astype(np.int32)
    py_i = py[inside].astype(np.int32)
    w0, w1, w2 = np.clip(w0[inside], 0.0, 1.0), np.clip(w1[inside], 0.0, 1.0), np.clip(w2[inside], 0.0, 1.0)
    h_pix = np.maximum(0.0, w0 * verts_height[t0[inside]] + w1 * verts_height[t1[inside]] + w2 * verts_height[t2[inside]])
    pix = py_i * sh_w + px_i
    mask[pix] = 1.0
    h_buf[pix] = h_pix
    return mask.reshape(sh_h, sh_w), h_buf.reshape(sh_h, sh_w)


def _upsample_2d(arr: np.ndarray, H: int, W: int) -> np.ndarray:
    sh_h, sh_w = arr.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sy = yy * ((sh_h - 1) / max(H - 1, 1))
    sx = xx * ((sh_w - 1) / max(W - 1, 1))
    if arr.ndim == 2:
        return map_coordinates(arr, [sy, sx], order=1, mode="nearest").astype(np.float32)
    return np.stack([map_coordinates(arr[:, :, c], [sy, sx], order=1, mode="nearest") for c in range(arr.shape[2])], axis=-1).astype(np.float32)


def _sample_plane_texture(
    tex_lin: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    world_scale: float,
    off_x: float = 0.0,
    off_y: float = 0.0,
) -> np.ndarray:
    """Sample a flat RGB linear texture across world coordinates (wx, wy) with mirror tiling."""
    th, tw, _ = tex_lin.shape
    u = ((wx + off_x) / max(world_scale, 0.1) + 0.5) * (tw - 1)
    v = ((wy + off_y) / max(world_scale * (th / max(tw, 1)), 0.1) + 0.5) * (th - 1)
    return np.stack(
        [map_coordinates(tex_lin[:, :, c], [v, u], order=1, mode="mirror") for c in range(3)],
        axis=-1,
    ).astype(np.float32)


def render_page_3d(
    rng: np.random.Generator,
    R_page: np.ndarray,
    alpha_ink: np.ndarray,
    distractor: np.ndarray,
    bg_near_lin: np.ndarray,
    bg_far_lin: np.ndarray | None,
    out_h: int,
    out_w: int,
    geometry_mode: str = "random",
    bg_depth: str = "auto",
    framing: str = "full_page",
    polylines_px: list[dict[str, Any]] | None = None,
    char_pts_px: np.ndarray | None = None,
    preserve_text_detail: bool = False,
) -> dict[str, Any]:
    """Render a flat page into a 3D scene and project all targets through a single 3D camera.

    Returns dict with keys:
        R_lin: (out_h, out_w, 3) float32 shaded linear RGB (ready for camera noise/blur/JPEG)
        alpha_gt: (out_h, out_w) float32 pixel-aligned foreground ink alpha
        distractor_gt: (out_h, out_w) float32 pixel-aligned distractor mask (includes surround + curled back)
        page_mask: (out_h, out_w) float32 visible front-of-page mask
        meta: dict of resolved 3D geometry/camera/background parameters
    """
    H_p, W_p = alpha_ink.shape
    aspect = float(H_p) / max(float(W_p), 1.0)
    spec = _sample_surface_deformation(rng, geometry_mode, bg_depth, framing, aspect)
    if preserve_text_detail:
        spec.cam_tilt_deg = min(spec.cam_tilt_deg, 22.0)

    # 1. Build parametric mesh grid (fine enough for smooth silhouette & rolled corners)
    Nx = 36
    Ny = max(32, min(48, int(round(36 * aspect))))
    s_1d = np.linspace(0.0, 1.0, Nx, dtype=np.float32)
    t_1d = np.linspace(0.0, 1.0, Ny, dtype=np.float32)
    ss, tt = np.meshgrid(s_1d, t_1d)
    uv = np.stack([ss.ravel(), tt.ravel()], axis=-1).astype(np.float32)

    # Evaluate raw surface and shift so minimum Z sits exactly on the table Z = 0
    x_raw, y_raw, z_raw, _ = _eval_surface_raw(uv[:, 0], uv[:, 1], spec)
    z_floor = float(z_raw.min())
    vx = x_raw
    vy = y_raw
    vz = (z_raw - z_floor).astype(np.float32)
    verts_world = np.stack([vx, vy, vz], axis=-1).astype(np.float32)

    # Triangles (winding chosen so front-facing has positive screen area under +X right, +Y down)
    jj, ii = np.meshgrid(np.arange(Ny - 1, dtype=np.int32), np.arange(Nx - 1, dtype=np.int32), indexing="ij")
    v00 = (jj * Nx + ii).ravel()
    v10 = v00 + 1
    v01 = v00 + Nx
    v11 = v01 + 1
    tris = np.concatenate(
        [
            np.stack([v00, v10, v11], axis=-1),
            np.stack([v00, v11, v01], axis=-1),
        ],
        axis=0,
    )

    # 2. Choose camera target & distance cleanly from deformed 3D bounding box
    if framing == "patch_crop":
        # Aim near an interesting 3D region (fold crease, rolled corner, spine edge, or random crop)
        if spec.roll is not None and rng.random() < 0.70:
            # Find highest-Z vertex near the rolled corner
            hi_idx = int(np.argmax(vz))
            tx = float(vx[hi_idx]) * 0.55
            ty = float(vy[hi_idx]) * 0.55
        elif spec.folds and rng.random() < 0.70:
            tx = float(rng.uniform(-0.18, 0.18))
            ty = float(rng.uniform(-0.18, 0.18)) * aspect
        elif spec.arch_enabled and rng.random() < 0.60:
            tx = -0.22 if spec.arch_side == "left" else (0.22 if spec.arch_side == "right" else 0.0)
            ty = float(rng.uniform(-0.20, 0.20)) * aspect
        else:
            tx = float(rng.uniform(-0.26, 0.26))
            ty = float(rng.uniform(-0.26, 0.26)) * aspect
        tz = float(np.median(vz))
    else:
        tx = float(rng.uniform(-0.04, 0.04))
        ty = float(rng.uniform(-0.04, 0.04)) * aspect
        tz = float(np.median(vz))
    target = np.array([tx, ty, tz], dtype=np.float32)

    fy = 0.5 * out_h / math.tan(0.5 * math.radians(spec.cam_vfov_deg))
    fx = fy
    cx = out_w * 0.5
    cy = out_h * 0.5

    # Two-pass auto-framing so the 3D page fits nicely in full_page mode or fills patch_crop nicely
    cam_pos, R_cam = _build_camera_basis(spec, target, dist=2.2)
    scr_probe, _ = _project_points(verts_world, cam_pos, R_cam, fx, fy, cx, cy)
    span_x = max(10.0, float(scr_probe[:, 0].max() - scr_probe[:, 0].min()))
    span_y = max(10.0, float(scr_probe[:, 1].max() - scr_probe[:, 1].min()))

    if framing == "full_page":
        # Desired page fill fraction of the output frame
        desired_fill = float(rng.uniform(0.83, 0.91) if preserve_text_detail else rng.uniform(0.74, 0.90))
        ratio = max(span_x / (out_w * desired_fill), span_y / (out_h * desired_fill))
        dist = float(np.clip(2.2 * ratio, 1.05, 5.0))
    else:
        # Patch crop: zoom in so strokes stay realistic (~1.25-1.95x closer than full page)
        desired_fill = float(rng.uniform(1.18, 1.75))
        ratio = max(span_x / (out_w * desired_fill), span_y / (out_h * desired_fill))
        dist = float(np.clip(2.2 * ratio, 0.65, 3.2))

    cam_pos, R_cam = _build_camera_basis(spec, target, dist=dist)
    # Re-center slightly for full_page so the whole curved/tilted page sits cleanly inside frame
    if framing == "full_page":
        scr_check, _ = _project_points(verts_world, cam_pos, R_cam, fx, fy, cx, cy)
        dx_px = 0.5 * (float(scr_check[:, 0].min()) + float(scr_check[:, 0].max())) - cx
        dy_px = 0.5 * (float(scr_check[:, 1].min()) + float(scr_check[:, 1].max())) - cy
        shift_cam = np.array([dx_px * dist / fx, dy_px * dist / fy, 0.0], dtype=np.float32)
        target = target + (R_cam.T @ shift_cam)
        cam_pos, R_cam = _build_camera_basis(spec, target, dist=dist)

    verts_scr, verts_z = _project_points(verts_world, cam_pos, R_cam, fx, fy, cx, cy)

    # 3. Rasterize 3D page mesh into pixel-exact perspective-correct (u, v, z_cam, front)
    u_buf, v_buf, z_buf, front_buf = _rasterize_mesh_uvz(
        verts_scr, verts_z, uv, tris, out_h, out_w, allow_self_occlusion=True
    )
    hit_any = front_buf != 0
    hit_front = front_buf == 1
    hit_back = front_buf == -1

    # 4. Compute exact camera rays in world space for every pixel (used for flat background plane(s)!)
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    ray_cam = np.stack([(xx + 0.5 - cx) / fx, (yy + 0.5 - cy) / fy, np.ones_like(xx)], axis=-1)
    ray_world = ray_cam @ R_cam  # (H, W, 3) since R_cam rows are [right, down, forward]
    ray_norm = np.linalg.norm(ray_world, axis=-1, keepdims=True) + 1e-8
    ray_dir = ray_world / ray_norm

    # Light direction (unit vector pointing FROM surface TOWARD light, L_z > 0)
    el = math.radians(spec.light_elev_deg)
    az = math.radians(spec.light_az_deg)
    L_dir = np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float32,
    )
    L_dir = L_dir / (np.linalg.norm(L_dir) + 1e-8)

    # 5. Render flat 3D background plane(s): near table (Z=0) and/or far defocused floor (Z=far_floor_z)
    # Only evaluate background textures outside the solid page interior for ~2.5x speedup!
    page_cov = hit_any.astype(np.float32)
    page_cov_aa = np.clip(gaussian_filter(page_cov, sigma=0.55), 0.0, 1.0)
    interior = gaussian_filter(page_cov, sigma=1.0) > 0.99
    need_bg = ~interior

    dz = np.where(np.abs(ray_dir[:, :, 2]) < 1e-4, -1e-4, ray_dir[:, :, 2])
    t_near = np.maximum(0.05, (0.0 - cam_pos[2]) / dz)
    wx_near = cam_pos[0] + t_near * ray_dir[:, :, 0]
    wy_near = cam_pos[1] + t_near * ray_dir[:, :, 1]

    bg_scale_near = float(rng.uniform(1.35, 2.35))
    bg_off_x = float(rng.uniform(-0.35, 0.35))
    bg_off_y = float(rng.uniform(-0.35, 0.35))
    table_shade = float(spec.ambient + spec.diffuse * max(0.0, float(L_dir[2])))

    near_rgb = np.zeros((out_h, out_w, 3), dtype=np.float32)
    if np.any(need_bg):
        wx_b = wx_near[need_bg]
        wy_b = wy_near[need_bg]
        near_s = _sample_plane_texture(bg_near_lin, wx_b, wy_b, bg_scale_near, bg_off_x, bg_off_y)
        lamp_fall = np.clip(1.0 - 0.08 * (wx_b * wx_b + wy_b * wy_b), 0.72, 1.04).astype(np.float32)
        near_rgb[need_bg] = np.clip(near_s * table_shade * lamp_fall[:, None], 0.0, 1.0)

    # Far floor plane (rendered & defocused at half-res since DoF sigma >= 2.2 removes high freqs!)
    use_far = spec.bg_depth in ("far_floor", "table_and_floor")
    if use_far and np.any(need_bg):
        z_far = spec.far_floor_z
        fh = max(64, out_h // 2)
        fw = max(64, out_w // 2)
        yy_f, xx_f = np.mgrid[0:fh, 0:fw].astype(np.float32)
        sc_x = out_w / float(fw)
        sc_y = out_h / float(fh)
        ray_cam_f = np.stack([((xx_f + 0.5) * sc_x - cx) / fx, ((yy_f + 0.5) * sc_y - cy) / fy, np.ones_like(xx_f)], axis=-1)
        ray_w_f = ray_cam_f @ R_cam
        ray_d_f = ray_w_f / (np.linalg.norm(ray_w_f, axis=-1, keepdims=True) + 1e-8)
        dz_f = np.where(np.abs(ray_d_f[:, :, 2]) < 1e-4, -1e-4, ray_d_f[:, :, 2])
        t_far = np.maximum(0.10, (z_far - cam_pos[2]) / dz_f)
        wx_far = cam_pos[0] + t_far * ray_d_f[:, :, 0]
        wy_far = cam_pos[1] + t_far * ray_d_f[:, :, 1]
        far_src = bg_far_lin if bg_far_lin is not None else bg_near_lin
        far_scale = float(rng.uniform(2.0, 3.6))
        far_half = _sample_plane_texture(far_src, wx_far, wy_far, far_scale, -bg_off_y, bg_off_x)
        far_atten = float(np.clip(0.58 + 0.25 / (1.0 + abs(z_far)), 0.45, 0.85))
        far_half = np.clip(far_half * (table_shade * far_atten), 0.0, 1.0)
        dof_sigma_half = float(np.clip(abs(z_far) * 2.6 * spec.dof_strength, 1.1, 5.5))
        far_half = np.stack([gaussian_filter(far_half[:, :, c], sigma=dof_sigma_half) for c in range(3)], axis=-1)
        far_rgb = _upsample_2d(far_half, out_h, out_w)

        if spec.bg_depth == "far_floor":
            bg_rgb = far_rgb
            on_table_mask = np.zeros((out_h, out_w), dtype=np.float32)
        else:
            ea = spec.table_edge_angle
            edge_dist = wx_near * math.cos(ea) + wy_near * math.sin(ea) - spec.table_edge_offset
            table_mask = np.clip(0.5 - edge_dist / 0.012, 0.0, 1.0).astype(np.float32)
            under_table_shadow = 1.0 - 0.42 * np.exp(-np.maximum(0.0, edge_dist) / 0.14)
            far_rgb_sh = far_rgb * under_table_shadow[:, :, None]
            rim = np.exp(-0.5 * (edge_dist / 0.008) ** 2) * 0.14
            near_rgb_rim = np.clip(near_rgb * (1.0 - rim[:, :, None]), 0.0, 1.0)
            bg_rgb = near_rgb_rim * table_mask[:, :, None] + far_rgb_sh * (1.0 - table_mask[:, :, None])
            on_table_mask = table_mask
    else:
        bg_rgb = near_rgb
        on_table_mask = np.ones((out_h, out_w), dtype=np.float32)

    # 6. Height-proportional 3D drop shadow cast by the page onto the table (Z=0) and far floor!
    if np.any(need_bg):
        lz_safe = max(float(L_dir[2]), 0.25)
        sh_wx = vx - (vz / lz_safe) * float(L_dir[0])
        sh_wy = vy - (vz / lz_safe) * float(L_dir[1])
        sh_pts = np.stack([sh_wx, sh_wy, np.zeros_like(vz)], axis=-1).astype(np.float32)
        sh_scr, _ = _project_points(sh_pts, cam_pos, R_cam, fx, fy, cx, cy)
        sh_mask_h, sh_ht_h = _rasterize_shadow_halfres(sh_scr, vz, tris, out_h, out_w)

        # Multi-scale PCSS-like penumbra directly at half-res (4x faster, visually identical!)
        sh_tight = gaussian_filter(sh_mask_h, sigma=0.85)
        sh_med = gaussian_filter(sh_mask_h, sigma=3.0)
        sh_wide = gaussian_filter(sh_mask_h, sigma=8.0)
        h_smooth = gaussian_filter(sh_ht_h, sigma=2.0)
        w_tight = np.clip(1.0 - h_smooth / 0.045, 0.0, 1.0)
        w_wide = np.clip((h_smooth - 0.04) / 0.18, 0.0, 1.0)
        w_med = np.clip(1.0 - w_tight - w_wide, 0.0, 1.0)
        sh_table_half = np.clip(w_tight * sh_tight + w_med * sh_med + w_wide * sh_wide, 0.0, 1.0)
        sh_str_half = float(rng.uniform(0.38, 0.60)) * (1.0 - 0.35 * w_wide)
        sh_table_dark = _upsample_2d(sh_table_half * sh_str_half, out_h, out_w)
        bg_shadow_factor = 1.0 - np.clip(sh_table_dark, 0.0, 0.72) * on_table_mask

        if use_far:
            h_far = vz - spec.far_floor_z
            sh_f_wx = vx - (h_far / lz_safe) * float(L_dir[0])
            sh_f_wy = vy - (h_far / lz_safe) * float(L_dir[1])
            sh_f_pts = np.stack([sh_f_wx, sh_f_wy, np.full_like(vz, spec.far_floor_z)], axis=-1).astype(np.float32)
            sh_f_scr, _ = _project_points(sh_f_pts, cam_pos, R_cam, fx, fy, cx, cy)
            sh_f_half, _ = _rasterize_shadow_halfres(sh_f_scr, h_far, tris, out_h, out_w)
            sh_f_soft = _upsample_2d(
                gaussian_filter(sh_f_half, sigma=float(np.clip(abs(spec.far_floor_z) * 7.0, 4.0, 13.0))),
                out_h,
                out_w,
            )
            bg_shadow_factor = bg_shadow_factor * (1.0 - 0.24 * np.clip(sh_f_soft, 0.0, 1.0) * (1.0 - on_table_mask))

        bg_rgb = np.clip(bg_rgb * bg_shadow_factor[:, :, None], 0.0, 1.0)

    # 7. Shade the 3D page at FULL PIXEL RESOLUTION using exact analytic normals N(u_buf, v_buf)!
    page_rgb = np.zeros((out_h, out_w, 3), dtype=np.float32)
    alpha_out = np.zeros((out_h, out_w), dtype=np.float32)
    dist_out = np.ones((out_h, out_w), dtype=np.float32)  # background pixels are distractors = 1.0

    if np.any(hit_any):
        u_hit = u_buf[hit_any]
        v_hit = v_buf[hit_any]
        px_w, py_w, pz_w, N_hit, ao_hit = _eval_surface_with_normals(u_hit, v_hit, spec, z_floor)

        # Flip normal for back-facing rolled-over paper!
        is_back_hit = hit_back[hit_any]
        N_oriented = np.where(is_back_hit[:, None], -N_hit, N_hit)

        # View vector from surface point to camera
        P_hit = np.stack([px_w, py_w, pz_w], axis=-1)
        V_hit = cam_pos[None, :] - P_hit
        V_hit = V_hit / (np.linalg.norm(V_hit, axis=-1, keepdims=True) + 1e-8)

        # Lambertian + hemisphere fill + Blinn-Phong grazing sheen
        ndotl = np.maximum(0.0, np.sum(N_oriented * L_dir[None, :], axis=-1))
        # Subtle hemisphere sky factor (surfaces tilting down get slightly less sky fill)
        hemi = 0.85 + 0.15 * np.clip(N_oriented[:, 2], -1.0, 1.0)
        H_vec = L_dir[None, :] + V_hit
        H_vec = H_vec / (np.linalg.norm(H_vec, axis=-1, keepdims=True) + 1e-8)
        ndoth = np.maximum(0.0, np.sum(N_oriented * H_vec, axis=-1))
        spec_term = spec.specular * np.power(ndoth, 22.0)

        shade_hit = (spec.ambient * hemi * ao_hit + spec.diffuse * ndotl)
        # Normalize slightly so mean well-lit page exposure stays realistic (~0.88-1.08)
        norm_gain = 1.0 / max(spec.ambient + spec.diffuse * max(0.35, float(L_dir[2])), 0.55)
        shade_hit = np.clip(shade_hit * norm_gain, 0.18, 1.28).astype(np.float32)
        spec_hit = (spec_term * norm_gain).astype(np.float32)

        # Sample flat page textures at exact perspective-correct (u_hit, v_hit)
        sy_tex = v_hit * (H_p - 1)
        sx_tex = u_hit * (W_p - 1)
        rgb_sampled = np.stack(
            [map_coordinates(R_page[:, :, c], [sy_tex, sx_tex], order=1, mode="nearest") for c in range(3)],
            axis=-1,
        ).astype(np.float32)
        a_sampled = np.clip(map_coordinates(alpha_ink, [sy_tex, sx_tex], order=1, mode="constant", cval=0.0), 0.0, 1.0)
        d_sampled = np.clip(map_coordinates(distractor, [sy_tex, sx_tex], order=1, mode="nearest"), 0.0, 1.0)

        # Back-facing rolled corner shows the blank reverse side of the paper (+ subtle 5-10% bleed-through)
        if np.any(is_back_hit):
            # Estimate base paper color from upper percentile of R_page
            paper_col = np.percentile(R_page.reshape(-1, 3), 85, axis=0).astype(np.float32)
            bleed_k = float(rng.uniform(0.04, 0.10))
            back_rgb = paper_col[None, :] * (1.0 - bleed_k) + rgb_sampled * bleed_k
            rgb_sampled = np.where(is_back_hit[:, None], back_rgb, rgb_sampled)
            # Curled-over paper back occludes ink underneath -> alpha_gt = 0, distractor = 1!
            a_sampled = np.where(is_back_hit, 0.0, a_sampled)
            d_sampled = np.where(is_back_hit, 1.0, d_sampled)

        shaded_rgb = np.clip(rgb_sampled * shade_hit[:, None] + spec_hit[:, None], 0.0, 1.0)
        page_rgb[hit_any] = shaded_rgb
        alpha_out[hit_any] = a_sampled
        dist_out[hit_any] = d_sampled

        # 8. Self-shadow cast by >90° rolled-over back-face onto the front of the page!
        if np.any(hit_back):
            back_mask_f = hit_back.astype(np.float32)
            # Shift shadow slightly along -L_dir in screen space and blur softly
            L_cam = R_cam @ L_dir
            sh_dx = -float(L_cam[0]) * 18.0
            sh_dy = -float(L_cam[1]) * 18.0
            self_sh = map_coordinates(
                back_mask_f,
                [yy - sh_dy, xx - sh_dx],
                order=1,
                mode="constant",
                cval=0.0,
            )
            self_sh = gaussian_filter(self_sh, sigma=7.5)
            # Darken front page right beside/under the rolled flap!
            front_shadow = 1.0 - float(rng.uniform(0.32, 0.52)) * np.clip(self_sh, 0.0, 1.0) * hit_front.astype(np.float32)
            page_rgb = page_rgb * front_shadow[:, :, None]

    # 9. Smooth 1-px anti-aliasing along the outer 3D page silhouette
    cov_blend = np.maximum(interior.astype(np.float32), page_cov_aa)
    # Fill tiny edge halo of page_rgb via 1-px dilation-like smooth fallback where cov_blend > 0 & ~hit_any
    if np.any(hit_any):
        edge_outside = (cov_blend > 1e-3) & (~hit_any)
        if np.any(edge_outside):
            num = np.stack([gaussian_filter(page_rgb[:, :, c] * page_cov, sigma=1.1) for c in range(3)], axis=-1)
            den = np.maximum(gaussian_filter(page_cov, sigma=1.1), 1e-4)
            page_rgb[edge_outside] = (num / den[:, :, None])[edge_outside]

    comp_rgb = page_rgb * cov_blend[:, :, None] + bg_rgb * (1.0 - cov_blend[:, :, None])

    # 10. Optional mild camera depth-of-field tilt blur on strongly tilted pages
    if spec.cam_tilt_deg > 16.0 and np.any(hit_any):
        z_focus = float(np.median(z_buf[hit_any]))
        z_rel = np.where(hit_any, np.abs(z_buf - z_focus) / max(z_focus, 0.5), 0.0)
        blur_limit = 0.24 if preserve_text_detail else 0.65
        blur_w = np.clip((z_rel - 0.06) * 2.4 * spec.dof_strength, 0.0, blur_limit).astype(np.float32)
        if float(blur_w.max()) > 0.08:
            soft_comp = np.stack([gaussian_filter(comp_rgb[:, :, c], sigma=1.35) for c in range(3)], axis=-1)
            comp_rgb = comp_rgb * (1.0 - blur_w[:, :, None]) + soft_comp * blur_w[:, :, None]

    # Normalize alpha_gt peak if bilinear warp slightly attenuated thin strokes
    pos_a = alpha_out[alpha_out > 0.12]
    if pos_a.size > 0:
        p92 = float(np.percentile(pos_a, 92))
        if p92 < 0.86:
            alpha_out = np.clip(alpha_out / max(p92, 0.45), 0.0, 1.0)
    dist_out = dist_out * (alpha_out < 0.08).astype(np.float32)

    projected_polylines: list[dict[str, Any]] | None = None
    if polylines_px is not None:
        projected_polylines = []
        denom_x = float(max(W_p - 1, 1))
        denom_y = float(max(H_p - 1, 1))
        for item in polylines_px:
            pts = np.asarray(item["pts"], dtype=np.float32).reshape(-1, 2)
            if pts.shape[0] < 2:
                continue
            # Densify polyline along flat canvas so curved 3D surfaces project smoothly
            segs = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
            total_len = float(segs.sum())
            if total_len < 1e-3:
                continue
            n_samp = max(24, min(64, int(round(total_len / 6.0)) + 1))
            cum = np.concatenate([[0.0], np.cumsum(segs)])
            t_q = np.linspace(0.0, total_len, n_samp, dtype=np.float32)
            xs = np.interp(t_q, cum, pts[:, 0])
            ys = np.interp(t_q, cum, pts[:, 1])

            s_q = np.clip(xs / denom_x, 0.0, 1.0).astype(np.float32)
            t_v = np.clip(ys / denom_y, 0.0, 1.0).astype(np.float32)
            px_w, py_w, pz_raw, _ = _eval_surface_raw(s_q, t_v, spec)
            pts_w = np.stack([px_w, py_w, (pz_raw - z_floor).astype(np.float32)], axis=-1)
            scr, z_cam = _project_points(pts_w, cam_pos, R_cam, fx, fy, cx, cy)

            # Visibility test against rasterized front_buf and z_buf
            ix = np.round(scr[:, 0]).astype(np.int32)
            iy = np.round(scr[:, 1]).astype(np.int32)
            in_b = (ix >= 0) & (ix < out_w) & (iy >= 0) & (iy < out_h) & (z_cam > 0.05)
            vis = np.zeros(n_samp, dtype=bool)
            if np.any(in_b):
                ib_idx = np.nonzero(in_b)[0]
                is_front = front_buf[iy[ib_idx], ix[ib_idx]] == 1
                not_occl = z_cam[ib_idx] <= (z_buf[iy[ib_idx], ix[ib_idx]] + 0.08)
                vis[ib_idx] = is_front & not_occl

            # Split into contiguous visible runs (bridge 1-point raster gaps)
            if n_samp >= 3:
                for k in range(1, n_samp - 1):
                    if not vis[k] and vis[k - 1] and vis[k + 1] and in_b[k]:
                        vis[k] = True
            k = 0
            while k < n_samp:
                if not vis[k]:
                    k += 1
                    continue
                j = k
                while j < n_samp and vis[j]:
                    j += 1
                if j - k >= 2:
                    sub_pts = scr[k:j].astype(np.float32)
                    entry = dict(item)
                    entry["pts"] = sub_pts
                    projected_polylines.append(entry)
                k = j

    out_dict: dict[str, Any] = {
        "R_lin": np.clip(comp_rgb, 0.0, 1.0).astype(np.float32),
        "alpha_gt": np.clip(alpha_out, 0.0, 1.0).astype(np.float32),
        "distractor_gt": np.clip(dist_out, 0.0, 1.0).astype(np.float32),
        "page_mask": hit_front.astype(np.float32),
        "meta": {
            "page_3d": spec.geometry_mode,
            "bg_depth": spec.bg_depth,
            "framing": framing,
            "cam_tilt_deg": round(spec.cam_tilt_deg, 1),
            "cam_roll_deg": round(spec.cam_roll_deg, 1),
            "light_elev_deg": round(spec.light_elev_deg, 1),
            "has_rolled_backface": bool(np.any(hit_back)),
            "num_folds": len(spec.folds),
        },
    }
    if projected_polylines is not None:
        out_dict["polylines_px"] = projected_polylines
    if char_pts_px is not None:
        cpts = np.asarray(char_pts_px, dtype=np.float32).reshape(-1, 2)
        if cpts.shape[0] > 0:
            denom_x = float(max(W_p - 1, 1))
            denom_y = float(max(H_p - 1, 1))
            s_c = np.clip(cpts[:, 0] / denom_x, 0.0, 1.0).astype(np.float32)
            t_c = np.clip(cpts[:, 1] / denom_y, 0.0, 1.0).astype(np.float32)
            px_w, py_w, pz_raw, _ = _eval_surface_raw(s_c, t_c, spec)
            pts_w = np.stack([px_w, py_w, (pz_raw - z_floor).astype(np.float32)], axis=-1)
            scr, z_cam = _project_points(pts_w, cam_pos, R_cam, fx, fy, cx, cy)
            ix = np.round(scr[:, 0]).astype(np.int32)
            iy = np.round(scr[:, 1]).astype(np.int32)
            in_b = (ix >= 0) & (ix < out_w) & (iy >= 0) & (iy < out_h) & (z_cam > 0.05)
            vis = np.zeros(cpts.shape[0], dtype=bool)
            if np.any(in_b):
                ib_idx = np.nonzero(in_b)[0]
                is_front = front_buf[iy[ib_idx], ix[ib_idx]] == 1
                not_occl = z_cam[ib_idx] <= (z_buf[iy[ib_idx], ix[ib_idx]] + 0.08)
                vis[ib_idx] = is_front & not_occl
            out_dict["char_pts_px"] = scr.astype(np.float32)
            out_dict["char_pts_vis"] = vis
        else:
            out_dict["char_pts_px"] = np.zeros((0, 2), dtype=np.float32)
            out_dict["char_pts_vis"] = np.zeros((0,), dtype=bool)
    return out_dict
