"""Gap-aware alignment and word-boundary projection for paired descriptors.

The cost rows are source frames and columns are reference frames, as returned
by visual.descriptor_dtw.  Coordinates in the returned path are (reference,
source), at frame *boundaries*, including both ends of the input.
"""

import numpy as np


def _alignment(cost, *, dtw_steps=False):
    """Global three-state affine-gap DP, evaluated one anti-diagonal at a time."""
    n = len(cost)
    # Costs from different encoders need not have the same absolute scale.
    # In a featureless matrix the small floor also makes gaps unattractive.
    scale = max(float(np.median(cost)), 1e-8)
    # Skipping both sides must cost more than a median diagonal match.
    # Otherwise a difficult font can make abandoning most of the page cheaper.
    gap_open, gap_extend, warp = 1.25 * scale, .55 * scale, .08 * scale
    # Only the three preceding wavefronts are reachable. Index by source
    # frame + 1 so invalid (i-2) transitions land in an infinite guard cell.
    scores = np.full((4, 3, n + 2), np.inf)
    parents = np.zeros((3, n + 1, n + 1), np.uint8)
    scores[0, 0, 1] = 0.
    # A gap of length k costs open + k * extension, including at either end.
    scores[1, 1, 2] = scores[1, 2, 1] = gap_open + gap_extend
    parents[1, 1:, 0] = 1
    parents[1, 1, 0] = 0
    parents[2, 0, 1:] = 2
    parents[2, 0, 1] = 0

    for diagonal in range(2, 2 * n + 1):
        lo, hi = max(1, diagonal - n), min(n, diagonal - 1) + 1
        i = np.arange(lo, hi)
        j = diagonal - i
        c = cost[i - 1, j - 1]
        current = scores[diagonal % 4]
        current.fill(np.inf)
        if diagonal <= n:
            current[1, diagonal+1] = current[2, 1] = gap_open + diagonal * gap_extend
        prev, prev2, prev3 = (scores[(diagonal-k) % 4] for k in (1, 2, 3))

        # Match transitions include slope 1/2 and 2, with the skipped
        # frame's local cost included rather than obtaining a free shortcut.
        vertical = horizontal = c + .02
        if not dtw_steps:
            vertical = .5 * (3*c + cost[np.maximum(i-2, 0), j-1]) + warp
            horizontal = .5 * (3*c + cost[i-1, np.maximum(j-2, 0)]) + warp
        choices = np.concatenate([prev2[:, lo:hi]+c, prev3[:, lo-1:hi-1]+vertical,
                                  prev3[:, lo:hi]+horizontal])
        choice = np.argmin(choices, axis=0)
        current[0, lo+1:hi+1] = choices[choice, np.arange(len(i))]
        parents[0, i, j] = choice

        for state, prior in ((1, prev[:, lo:hi]), (2, prev[:, lo+1:hi+1])):
            options = prior + gap_open + gap_extend
            options[state] = prior[state] + gap_extend
            choice = np.argmin(options, axis=0)
            current[state, lo+1:hi+1] = options[choice, np.arange(len(i))]
            parents[state, i, j] = choice

    i = j = n
    state = int(np.argmin(current[:, n+1]))
    path = [(1., 1.)]
    while i or j:
        previous = int(parents[state, i, j])
        if state == 0:
            if previous < 3:
                i, j, state = i - 1, j - 1, previous
            elif previous < 6:
                i, j, state = i - 2, j - 1, previous - 3
            else:
                i, j, state = i - 1, j - 2, previous - 6
        elif state == 1:
            i, state = i - 1, previous
        else:
            j, state = j - 1, previous
        path.append((j / n, i / n))
    return path[::-1]


def _project(path, seams, edges):
    """Allow a repeated word edge only for a predominantly skipped cutout."""
    p = np.asarray(path)
    # A reference-only gap has several reference positions at one source
    # coordinate.  Its midpoint is the neutral projection at that seam.
    source, first, counts = np.unique(p[:, 1], return_index=True, return_counts=True)
    reference = np.add.reduceat(p[:, 0], first) / counts
    targets = np.interp(seams, source, reference)
    # Integrate vertical path length inside each actual line, including
    # fractional frame overlap when the cost matrix was resampled.
    bounds = np.r_[0., seams, 1.]
    vertical = np.where(np.diff(p[:, 0]) == 0, np.diff(p[:, 1]), 0.)
    skipped = np.interp(bounds, source, np.r_[0., vertical.cumsum()][first])
    optional = np.diff(skipped) >= .8 * np.diff(bounds)
    n = len(edges) - 1
    m = len(optional)
    dp = np.full(n + 1, np.inf)
    dp[0] = 0.
    parents = np.full((m, n + 1), -1, int)
    for k, target in enumerate(np.r_[targets, 1.]):
        new = np.full(n + 1, np.inf)
        best = 0
        minimum = 0 if optional[k] else 1
        for j in range(minimum, n + 1):
            if dp[j - minimum] < dp[best]:
                best = j - minimum
            new[j] = dp[best] + (edges[j] - target) ** 2
            parents[k, j] = best
        dp = new
    end = n
    boundaries = [n]
    for k in range(m - 1, 0, -1):
        end = int(parents[k, end])
        boundaries.append(end)
    boundaries.append(0)
    boundaries.reverse()
    return [list(pair) for pair in zip(boundaries, boundaries[1:])]


def align(cost, seams, edges, *, dtw_steps=False):
    """Return (word spans, normalized path) for a square descriptor MSE matrix.

    Seams and edges are ordered normalized coordinates in reading order;
    edges include 0 and 1. Predominantly skipped segments may receive no words.
    Gap penalties are estimated from the matrix, not learned from ground truth.
    """
    cost = np.asarray(cost, dtype=float)
    seams = np.asarray(seams, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if (cost.ndim != 2 or cost.shape[0] == 0 or cost.shape[0] != cost.shape[1]
            or not np.all(np.isfinite(cost)) or np.any(cost < 0)):
        raise ValueError("cost must be a nonempty square finite nonnegative matrix")
    if (seams.ndim != 1 or not np.all(np.isfinite(seams))
            or np.any(seams <= 0) or np.any(seams >= 1)
            or np.any(np.diff(seams) <= 0)):
        raise ValueError("seams must be strictly increasing inside (0, 1)")
    if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges))
            or edges[0] != 0 or edges[-1] != 1
            or np.any(np.diff(edges) < 0)):
        raise ValueError("edges must be ordered, start at 0, and end at 1")
    if len(edges) - 1 < len(seams) + 1:
        raise ValueError("Need at least one word per line")
    path = _alignment(cost, dtw_steps=dtw_steps)
    return _project(path, seams, edges), path
