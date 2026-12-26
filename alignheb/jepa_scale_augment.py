"""Baseline-anchored, independently sampled anisotropic window scaling."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def scale_windows(images, sigma, rng, baseline=71):
    """Scale each ink window around its horizontal center and v3 baseline.

    Scale factors are independent truncated normal draws, not clipped draws.
    Out-of-window samples are zero (white background). A Gaussian low-pass
    filter is applied along shrinking axes before bilinear resampling.
    """
    if not np.isfinite(sigma) or not 0 <= sigma <= 1:
        raise ValueError('scale sigma must be finite and in [0,1]')
    if sigma == 0:
        return images
    result = np.empty_like(images)
    height, width = images.shape[-2:]
    yy, xx = np.indices((height, width), dtype=np.float64)
    center = (width - 1) / 2
    for i, image in enumerate(images):
        factors = []
        for _ in range(2):
            value = rng.normal(1., sigma)
            while not .75 <= value <= 1.25:
                value = rng.normal(1., sigma)
            factors.append(value)
        sx, sy = factors
        # Match the conventional Gaussian anti-aliasing width for downsampling.
        blur = (max((1 / sy - 1) / 2, 0), max((1 / sx - 1) / 2, 0))
        source = gaussian_filter(image[0], blur, mode='constant', cval=0) if any(blur) else image[0]
        coords = np.array([baseline + (yy - baseline) / sy,
                           center + (xx - center) / sx])
        result[i, 0] = map_coordinates(source, coords, order=1, mode='constant', cval=0,
                                       prefilter=False)
    return result
