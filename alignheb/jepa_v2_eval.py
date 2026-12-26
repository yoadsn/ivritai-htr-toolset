"""Frozen, page-aware v2 canaries. No optimization of the encoder happens here."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

PATCH = 16
ROWS, COLS = 12, 24
H, W = 192, 384


def sample_windows(windows, count, rng):
    """Sample lines once, retaining page identity for clustered uncertainty."""
    if len(windows.pages) == 0:
        raise ValueError("empty split")
    indices = rng.choice(len(windows.pages), size=min(count, len(windows.pages)), replace=False)
    samples = [windows.window(int(i), rng) for i in indices]
    images, body, widths = zip(*samples)
    return np.stack(images).astype(np.float32), np.asarray(body), np.asarray(widths), [
        str(windows.pages[int(i)]) for i in indices
    ]


def add_ruling(images, widths, rng, return_affected=False):
    """Add a rule crossing ink, returning ink-bearing affected patches if requested."""
    out = images.copy()
    affected = np.zeros((len(images), ROWS * COLS), dtype=bool)
    for i, width in enumerate(widths):
        width = min(int(width), W)
        ink = images[i, 0, :, :width] > .2
        eligible = np.flatnonzero(ink.any(axis=1))
        if not len(eligible):
            continue
        y = int(rng.choice(eligible))
        strength = float(rng.uniform(.25, .5))
        out[i, 0, y, :width] = np.maximum(out[i, 0, y, :width], strength)
        for col in range(width // PATCH):
            patch = images[i, 0, (y // PATCH)*PATCH:(y // PATCH+1)*PATCH, col*PATCH:(col+1)*PATCH]
            if (patch > .2).any() and np.any(out[i, 0, y, col*PATCH:(col+1)*PATCH] != images[i, 0, y, col*PATCH:(col+1)*PATCH]):
                affected[i, (y // PATCH) * COLS + col] = True
    return (out, affected) if return_affected else out


def capture_change(images, rng):
    # Mild exposure/contrast change, no spatial shift of patch correspondence.
    gain = rng.uniform(.85, 1.15, size=(len(images), 1, 1, 1))
    offset = rng.uniform(-.03, .03, size=(len(images), 1, 1, 1))
    return np.clip(images * gain + offset, 0, 1).astype(np.float32)


def encode(model, images, device, batch_size):
    result = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            x = torch.as_tensor(images[start:start + batch_size], device=device)
            result.append(model.encode(x).detach().cpu().numpy())
    return np.concatenate(result)


def patch_pixels(images):
    return images[:, 0].reshape(-1, ROWS, PATCH, COLS, PATCH).transpose(0, 1, 3, 2, 4).reshape(-1, ROWS * COLS, PATCH * PATCH)


def geometry(images):
    """Local density, gradient orientation tensor and endpoint-like occupancy."""
    if len(images) > 16:
        return np.concatenate([geometry(images[i:i+16]) for i in range(0, len(images), 16)])
    p = patch_pixels(images).reshape(-1, ROWS * COLS, PATCH, PATCH)
    gx = np.diff(p, axis=-1, append=p[..., -1:])
    gy = np.diff(p, axis=-2, append=p[..., -1:, :])
    # A differentiable occupancy proxy, not annotated stroke endpoints.
    ink = p > .2
    neighbors = np.zeros_like(p, dtype=np.float32)
    neighbors[..., 1:, :] += ink[..., :-1, :]
    neighbors[..., :-1, :] += ink[..., 1:, :]
    neighbors[..., :, 1:] += ink[..., :, :-1]
    neighbors[..., :, :-1] += ink[..., :, 1:]
    endpoint = (ink & (neighbors <= 1)).mean(axis=(-2, -1))
    return np.stack([p.mean((-2, -1)), (gx * gx).mean((-2, -1)),
                     (gy * gy).mean((-2, -1)), (gx * gy).mean((-2, -1)), endpoint], axis=-1)


def valid_positions(widths):
    return np.tile(np.arange(COLS), ROWS)[None, :] * PATCH + PATCH <= widths[:, None]


def page_summary(values, pages, rng, bootstrap=500):
    values = np.asarray(values, dtype=float)
    pages = np.asarray(pages)
    mask = np.isfinite(values)
    values, pages = values[mask], pages[mask]
    unique = np.unique(pages)
    if not len(unique):
        return {"mean": None, "ci95": None, "pages": 0, "n": 0}
    means = np.array([values[pages == p].mean() for p in unique])
    draws = rng.choice(means, (bootstrap, len(means)), replace=True).mean(axis=1)
    return {"mean": float(means.mean()), "ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "pages": int(len(unique)), "n": int(len(values))}


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def retrieval(query, candidates, pages, rng, descriptors=None):
    """Same-position distractors matched on width and coarse ink geometry."""
    if len(query) < 2:
        return page_summary([], [], rng)
    q, c = normalized(query.reshape(len(query), -1)), normalized(candidates.reshape(len(candidates), -1))
    sim = q @ c.T
    if descriptors is not None and len(query) > 4:
        d = np.asarray(descriptors, dtype=float)
        d = (d - d.mean(axis=0)) / np.maximum(d.std(axis=0), 1e-6)
        dist = ((d[:, None] - d[None, :]) ** 2).sum(axis=-1)
        np.fill_diagonal(dist, np.inf)
        nearest = np.argsort(dist, axis=1)[:, :3]
        keep = np.zeros(sim.shape, dtype=bool)
        keep[np.arange(len(sim))[:, None], nearest] = True
        np.fill_diagonal(keep, True)
        sim = np.where(keep, sim, -np.inf)
    correct = np.diag(sim)
    scores = np.where((sim > correct[:, None] + 1e-7).any(axis=1), 0.,
                      1. / (np.abs(sim - correct[:, None]) <= 1e-7).sum(axis=1))
    return page_summary(scores, pages, rng)


def effective_rank(features, widths):
    ranks = []
    valid = valid_positions(widths)
    for pos in range(features.shape[1]):
        x = features[valid[:, pos], pos]
        if len(x) < 3:
            continue
        s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False) ** 2
        if s.sum() <= 1e-12:
            ranks.append(0.)
        else:
            p = s[s > 0] / s.sum()
            ranks.append(float(np.exp(-(p * np.log(p)).sum())))
    return {"mean": float(np.mean(ranks)) if ranks else None, "positions": len(ranks),
            "definition": "entropy effective rank of centered covariance across images at each position"}


def fit_probe(features, images, widths, ridge=1.0):
    valid = valid_positions(widths).ravel()
    x, y = features.reshape(-1, features.shape[-1])[valid], geometry(images).reshape(-1, 5)[valid]
    x = np.concatenate([x, np.ones((len(x), 1))], axis=1).astype(np.float64)
    penalty = np.eye(x.shape[1]) * ridge
    penalty[-1, -1] = 0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def score_probe(weights, features, images, widths, pages, rng):
    x = np.concatenate([features, np.ones((*features.shape[:2], 1))], axis=-1)
    y = geometry(images)
    pred = x @ weights
    valid = valid_positions(widths)
    errors = (pred - y) ** 2
    per_image = np.array([errors[i, valid[i]].mean(axis=0) if valid[i].any() else np.full(5, np.nan)
                          for i in range(len(images))])
    names = ("density", "gradient_x_squared", "gradient_y_squared", "gradient_xy", "endpoint_proxy")
    return {"overall": page_summary(per_image.mean(axis=1), pages, rng),
            "components": {name: page_summary(per_image[:, i], pages, rng) for i, name in enumerate(names)}}


def ruling_displacement(original, ruled, affected, widths, pages, rng):
    """Per-image displacement relative to unrelated windows at identical positions."""
    valid = valid_positions(widths)
    ratios = []
    for i in range(len(original)):
        positions = np.flatnonzero(affected[i] & valid[i])
        numerator = denominator = 0.
        count = 0
        for pos in positions:
            # Prefer another page, so the denominator is not another line of the same page.
            others = [j for j in range(len(original)) if pages[j] != pages[i] and valid[j, pos]]
            if not others:
                continue
            # Use the same unrelated comparison for features and pixels.
            j = others[(i + int(pos)) % len(others)]
            numerator += float(np.square(ruled[i, pos] - original[i, pos]).sum())
            denominator += float(np.square(original[j, pos] - original[i, pos]).sum())
            count += 1
        ratios.append(numerator / denominator if count and denominator > 1e-12 else np.nan)
    return page_summary(ratios, pages, rng)


def continuation(model, images, widths, pages, device, batch_size, rng):
    """Hide a 3x3 patch guard; score only its center, with isolated targets.

    Distractors are selected by similar visible seam pixels. No candidate encoder
    input includes query or candidate flanks; each has an identical paper surround.
    """
    usable = np.flatnonzero(widths >= 13 * PATCH)
    # Fixed position avoids position-code differences and padding.
    row, col = 6, 6
    usable = np.array([i for i in usable if images[i, 0, row*PATCH:(row+1)*PATCH,
                                                    col*PATCH:(col+1)*PATCH].mean() > .02], dtype=int)
    if len(usable) < 2:
        return {"n": int(len(usable)), "reason": "fewer than two nonblank interior targets"}
    x = images[usable]
    seam = np.concatenate([x[:, 0, row*PATCH:(row+1)*PATCH, (col-1)*PATCH-1],
                           x[:, 0, row*PATCH:(row+1)*PATCH, (col+2)*PATCH]], axis=1)
    distances = ((seam[:, None] - seam[None, :]) ** 2).mean(axis=-1)
    np.fill_diagonal(distances, np.inf)
    # Up to three nearest seam-matched negatives.
    k = min(3, len(x) - 1)
    choices = np.concatenate([np.arange(len(x))[:, None], np.argsort(distances, axis=1)[:, :k]], axis=1)
    targets = x[:, :, row*PATCH:(row+1)*PATCH, col*PATCH:(col+1)*PATCH]
    isolated = np.zeros_like(x)
    isolated[:, :, row*PATCH:(row+1)*PATCH, col*PATCH:(col+1)*PATCH] = targets
    candidate_features = encode(model, isolated, device, batch_size)[:, row * COLS + col]
    hidden_idx = np.array([r * COLS + c for r in (row-1, row, row+1)
                           for c in (col-1, col, col+1)], dtype=np.int64)

    def predictions(context):
        out = []
        with torch.no_grad():
            for start in range(0, len(context), batch_size):
                t = torch.as_tensor(context[start:start+batch_size], device=device)
                h = torch.as_tensor(np.tile(hidden_idx, (len(t), 1)), device=device)
                out.append(model.predict(t, h)[:, 4].detach().cpu().numpy())
        return np.concatenate(out)

    prediction = predictions(x)
    # A derangement ensures every shuffled query gets a different visible context.
    shuffled = predictions(x[np.roll(np.arange(len(x)), 1)])
    cand = normalized(candidate_features[choices])
    def accuracy(sim):
        true = sim[:, :1]
        return np.where((sim > true + 1e-7).any(axis=1), 0.,
                        1. / (np.abs(sim - true) <= 1e-7).sum(axis=1))
    model_score = accuracy((normalized(prediction)[:, None] * cand).sum(-1))
    shuffle_score = accuracy((normalized(shuffled)[:, None] * cand).sum(-1))
    # Interpolate the two visible seams across the full 48px guarded hole.
    left, right = seam[:, :PATCH], seam[:, PATCH:]
    frac = (np.arange(PATCH) + PATCH + 1) / (3 * PATCH + 1)
    interp = left[:, :, None] * (1-frac) + right[:, :, None] * frac
    pixels = targets[:, 0]
    pixel_sim = -((interp[:, None] - pixels[choices]) ** 2).mean(axis=(-1, -2))
    subset_pages = np.asarray(pages)[usable]
    return {"n": int(len(x)), "candidates": k+1, "chance": 1/(k+1),
            "model": page_summary(model_score, subset_pages, rng),
            "shuffled_context": page_summary(shuffle_score, subset_pages, rng),
            "pixel_interpolation": page_summary(accuracy(pixel_sim), subset_pages, rng),
            "note": "nonblank central patch; 3x3 guard; nearest visible-seam negatives; isolated candidate encoding"}


def evaluate(model, train, cohorts, device, batch_size, seed):
    model.eval().to(device)
    train_x, _, train_w, _ = train
    train_features = encode(model, train_x, device, batch_size)
    weights = fit_probe(train_features, train_x, train_w)
    # A separately fitted linear pixel probe controls access to raw local geometry.
    pixel_weights = fit_probe(patch_pixels(train_x), train_x, train_w)
    results = {}
    for name, (images, _, widths, pages) in cohorts.items():
        rng = np.random.default_rng(seed)
        features = encode(model, images, device, batch_size)
        results[name] = {
            "effective_rank": effective_rank(features, widths),
            "geometry_mse": score_probe(weights, features, images, widths, pages, rng),
            "pixel_geometry_mse": score_probe(pixel_weights, patch_pixels(images), images, widths, pages, rng),
            "continuation": continuation(model, images, widths, pages, device, batch_size, rng),
        }
        descriptors = np.stack([widths / W, images.mean(axis=(1, 2, 3))], axis=1)
        ruled, affected = add_ruling(images, widths, rng, return_affected=True)
        for label, changed in (("capture", capture_change(images, rng)),
                               ("added_ruling", ruled)):
            transformed = encode(model, changed, device, batch_size)
            # Mask padding identically for feature and pixel retrieval.
            mask = valid_positions(widths)[..., None]
            results[name][label] = {
                "features": retrieval(features * mask, transformed * mask, pages, rng, descriptors),
                "pixels": retrieval(patch_pixels(images) * mask, patch_pixels(changed) * mask, pages, rng, descriptors),
                "chance": 1 / min(4, len(images)),
            }
            if label == "added_ruling":
                results[name][label]["affected_patches"] = int(affected.sum())
                results[name][label]["relative_feature_displacement"] = ruling_displacement(
                    features, transformed, affected, widths, pages, rng)
                results[name][label]["relative_pixel_displacement"] = ruling_displacement(
                    patch_pixels(images), patch_pixels(changed), affected, widths, pages, rng)
                results[name][label]["displacement_definition"] = (
                    "per-window sum squared change / sum squared distance to an unrelated other-page "
                    "window at same affected ink-bearing positions; page-averaged")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=64, help="maximum windows per split")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--output", default="alignheb/jepa-v2-eval.json")
    args = parser.parse_args(argv)
    if args.count < 2 or args.batch_size < 1:
        parser.error("--count must be >= 2 and --batch-size >= 1")
    from alignheb.jepa_v2 import build_model
    from alignheb.jepa_v2_cache import Windows
    rng = np.random.default_rng(args.seed)
    train = sample_windows(Windows("train"), args.count, rng)
    cohorts = {name: sample_windows(Windows(name), args.count, rng) for name in ("later", "other")}
    output = {"seed": args.seed, "count": args.count, "device": args.device,
              "method": "Frozen probes; page bootstrap over per-page means. Splits are page-held-out, not necessarily writer-held-out.",
              "models": {}}
    for name in ("random", "ema", "sphere", "sphere_ema"):
        torch.manual_seed(args.seed)
        model = build_model()
        if name != "random":
            checkpoint = torch.load(Path("alignheb/.jepa/v2") / f"{name}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model"])
        output["models"][name] = evaluate(model, train, cohorts, args.device, args.batch_size, args.seed)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
