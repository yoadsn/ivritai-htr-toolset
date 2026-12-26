"""Frozen v3 JEPA descriptors for aligning independently cropped RTL strips.

``solve`` returns the *rectangular* cosine cost and source seam coordinates.
The current matching.align requires square input; callers must resample the
cost axes to a common length before passing it to that function.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from alignheb import jepa_v3 as v3
from alignheb import jepa_v3_data


@lru_cache(maxsize=8)
def _model(seed, step, device, random):
    # Initialization must not perturb a caller's training RNG.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = v3.build_model()
    if not random:
        path = Path(__file__).parent / '.jepa' / 'long' / f'jepa-{seed}-{step}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
    return model.to(device).eval().requires_grad_(False)


def _normalize(image, cap=False):
    image = image.convert('L')
    bbox = ImageOps.invert(image).getbbox()
    if bbox is None:
        raise ValueError('Empty ink image')
    crop = image.crop(bbox)
    width = max(1, round(crop.width * 84 / crop.height))
    crop = crop.resize((width, 84), Image.Resampling.BILINEAR)
    if cap:
        # visual.cap_spaces uses 18 pixels at 24px height.
        pixels = np.asarray(crop)
        blank = pixels.min(axis=0) > 223
        keep = np.ones(width, dtype=bool)
        for a, b in np.flatnonzero(np.diff(np.r_[False, blank, False])).reshape(-1, 2):
            keep[a + 63:b] = False
        crop = Image.fromarray(pixels[:, keep])
    return crop


def normalize96(image, cap=False):
    """Return the historical 96-pixel-high normalized grayscale ink array."""
    image = image.convert('L')
    bbox = ImageOps.invert(image).getbbox()
    if bbox is None:
        raise ValueError('Empty ink image')
    ink = 1. - np.asarray(image.crop(bbox), dtype=np.float32) / 255.
    ink, _ = jepa_v3_data.normalize(ink)
    if cap:
        blank = ink.max(axis=0) < 32. / 255.
        keep = np.ones(ink.shape[1], dtype=bool)
        for a, b in np.flatnonzero(np.diff(np.r_[False, blank, False])).reshape(-1, 2):
            keep[a + 63:b] = False
        ink = ink[:, keep]
    return ink


def describe_rows(image, model, *, height=84, stride=14, cap=False):
    """Return contextual, unpooled patch rows in RTL frame order."""
    if height not in (84, 96):
        raise ValueError('height must be 84 or 96')
    if height == 84:
        image = _normalize(image, cap)
        ink = 1. - np.asarray(image, dtype=np.float32) / 255.
    else:
        ink = normalize96(image, cap)
    return describe_ink_rows(ink, model, stride=stride)


def describe_ink_rows(ink, model, *, stride=14):
    """Describe already normalized 84- or 96-high ink without renormalizing."""
    if stride != 14:
        raise ValueError('stride must be 14 for the two 28px patch phases')
    ink = np.asarray(ink, dtype=np.float32)
    if ink.ndim != 2 or ink.shape[0] not in (84, 96) or ink.shape[1] < 1:
        raise ValueError('ink must be a nonempty 84- or 96-high array')
    height = ink.shape[0]
    width = ink.shape[1]
    rows = 3 if height == 84 else v3.ROWS
    count = max(1, (width + stride - 1) // stride)
    # Centers are uniformly spaced and symmetric about the image midpoint.
    centers = (width - 1) / 2 + (np.arange(count) - (count - 1) / 2) * stride
    device = next(model.parameters()).device
    x = torch.as_tensor(ink, device=device)[None, None]
    offsets = torch.arange(28, device=device, dtype=torch.float32) - 13.5
    cx = torch.as_tensor(centers, device=device, dtype=torch.float32)
    gx = (cx[:, None] + offsets[None, :] + .5) * (2. / width) - 1
    gy = (torch.arange(height, device=device, dtype=torch.float32) + .5) * (2. / height) - 1
    grid = torch.stack((gx[:, None, :].expand(-1, height, -1),
                        gy[None, :, None].expand(count, -1, 28)), dim=-1)
    with torch.inference_mode():
        patches = F.grid_sample(x.expand(count, -1, -1, -1), grid,
                                align_corners=False, padding_mode='zeros')
        tokens = F.conv2d(patches, model.patch.weight, model.patch.bias, stride=28,
                          padding=(v3.PAD_Y if height == 96 else 0, 0))
        tokens = tokens[:, :, :, 0].permute(0, 2, 1)  # sample, row, channel
        output = torch.empty_like(tokens)
        # A 14-column training window, overlapping by seven columns. At each
        # sample retain the window in which it is furthest from a window edge.
        jobs = []
        for phase in (0, 1):
            ids = list(range(phase, count, 2))
            if not ids:
                continue
            starts = list(range(0, max(1, len(ids) - 14 + 1), 7))
            last = max(0, len(ids) - 14)
            if starts[-1] != last:
                starts.append(last)
            best = {}
            for start in starts:
                window = ids[start:start + 14]
                for j, index in enumerate(window):
                    score = min(j, len(window) - 1 - j)
                    if index not in best or score > best[index][0]:
                        best[index] = (score, start)
            for start in starts:
                window = ids[start:start + 14]
                retained = [(j, i) for j, i in enumerate(window) if best[i][1] == start]
                if retained:
                    jobs.append((window, retained))
        # Group equal-length windows for dense batched attention.
        for length in sorted({len(w) for w, _ in jobs}):
            group = [(w, r) for w, r in jobs if len(w) == length]
            for start in range(0, len(group), 32):
                batch = group[start:start + 32]
                windows = torch.stack([tokens[w].transpose(0, 1).reshape(rows * length, -1)
                                       for w, _ in batch])
                cols = torch.arange(length, device=device)
                indices = (torch.arange(rows, device=device)[:, None] * v3.COLS
                           + cols).reshape(1, -1).expand(len(batch), -1)
                # 84px is centered at y=6; 96px uses the trained padding.
                y_offset = 6 if height == 84 else -v3.PAD_Y
                ys = (torch.arange(rows, device=device, dtype=windows.dtype) * 28
                      + 13.5 + y_offset - v3.BASELINE) / v3.HEIGHT
                pos = model.vertical(ys[:, None])[:, None, :].expand(-1, length, -1)
                windows = windows + pos.reshape(1, rows * length, -1)
                for block in model.encoder:
                    windows = block(windows, indices)
                windows = model.norm(windows).reshape(len(batch), rows, length, -1)
                for k, (_, retained) in enumerate(batch):
                    for j, i in retained:
                        output[i] = windows[k, :, j]
        return output.flip(0).cpu().numpy()


def pool_rows(rows, pooling):
    """Pool contextual rows and L2-normalize each frame."""
    values = torch.as_tensor(np.ascontiguousarray(rows))
    if pooling == 'concat':
        values = values.reshape(values.shape[0], -1)
    elif pooling == 'mean':
        values = values.mean(dim=1)
    else:
        raise ValueError("pooling must be 'mean' or 'concat'")
    return F.normalize(values, dim=1).numpy()


def describe(image, model, *, height=84, pooling='concat', stride=14, cap=False):
    """Return unit RTL descriptors, with no context from other images."""
    return pool_rows(describe_rows(image, model, height=height, stride=stride, cap=cap),
                     pooling)


def solve(images, reference, edges, *, seed=731, step=25000, device='cpu',
          random=False, stride=14, cap=False, height=84, pooling='concat'):
    """Return (raw rectangular cosine cost, source cuts), in reading order.

    ``edges`` is accepted for compatibility with alignment callers; word-edge
    projection belongs to matching.align, not descriptor extraction.
    """
    if not images:
        raise ValueError('at least one source image is required')
    model = _model(seed, step, str(device), random)
    parts = [describe(image, model, stride=stride, cap=cap, height=height,
                      pooling=pooling) for image in images]
    source = np.concatenate(parts)
    target = describe(reference, model, stride=stride, height=height, pooling=pooling)
    cuts = (np.cumsum([len(p) for p in parts])[:-1] / len(source)).tolist()
    cost = np.clip(1. - source @ target.T, 0., 2.)
    return cost, cuts
