"""Body-line geometry inspired by donate-htr allocations, independent of text."""

import numpy as np


PITCH = {"a4": 12.325 / 297, "a5": 9.425 / 210, "note": 7.975 / 76, "note_list": 7.975 / 76, "alternating": 0.029}
PITCH.update({"list": 0.036, "prose_list": 0.036})


def plan_list(rng, layout, n):
    """Keep the same marker convention and indentation throughout a region."""
    if layout == "note_list":
        # Close-up sticky-note numbered/bulleted list (3–6 items, optional 1-line title)
        prose = int(rng.random() < 0.55) if n >= 4 else 0
        max_items = max(2, min(6, n - prose))
        count = int(rng.integers(min(3, max_items), max_items + 1))
        gap = 0
        start = int(rng.integers(max(1, n - count - prose + 1)))
        left, right = rng.choice([[0.05, 0.95], [0.04, 0.72], [0.28, 0.96]])
        rows = {start + i: (left, right, float(rng.uniform(0.35, 0.78))) for i in range(prose)}
        markers = {}
        style = str(rng.choice(["{}.", "{})", "({})", "-", "*", "•"]))
        for i in range(count):
            row = start + prose + i
            rows[row] = (left, right, float(rng.uniform(0.42, 0.92)))
            markers[row] = style.format(i + 1)
        return rows, markers

    prose = int(rng.integers(2, 5)) if layout == "prose_list" else 0
    count = min(n - prose, int(rng.integers(3, 9)))
    gap = int(prose > 0 and n > prose + count and rng.random() < 0.45)
    start = int(rng.integers(max(1, n - count - gap - prose + 1)))
    left, right = rng.choice([[0.05, 0.95], [0.04, 0.68], [0.32, 0.96]])
    rows = {start + i: (0.05, 0.95, 0.45 if i == prose - 1 else 0.94) for i in range(prose)}
    markers = {}
    style = str(rng.choice(["{}.", "{})", "({})", "-", "*", "•"]))
    for i in range(count):
        row = start + prose + gap + i
        rows[row] = (left, right, float(rng.uniform(0.5, 1.0)))
        markers[row] = style.format(i + 1)
    return rows, markers


def plan_rows(rng: np.random.Generator, layout: str, n: int) -> dict[int, tuple[float, float, float]]:
    """Grid row -> (left, right, desired fill), fractions of writable width and block."""
    rows = {}

    def passage(start, stop, left, right, count):
        count = min(count, stop - start)
        for i in range(count):
            tail = count > 1 and i == count - 1
            fill = rng.uniform(0.25, 0.53) if tail else rng.uniform(0.76, 1.0)
            rows[start + i] = (left, right, float(fill))

    if layout == "alternating":
        # Stress case: long prose, offset verse, then a two-row continuation
        # sharing the first line's leading edge. Leave the lower page blank.
        split = rng.uniform(0.43, 0.58)
        mirror = rng.random() < 0.5
        start = int(rng.integers(0, 3)) if n >= 17 else 0
        for i, count in enumerate([1, int(rng.integers(2, 5)), 2, 3, 1]):
            if i % 2:
                left, right = (split, 0.95) if mirror else (0.05, split)
            else:
                left, right = (0.05, 0.72) if mirror else (0.28, 0.95)
            passage(start, n, left, right, count)
            start += count + 1
    elif layout == "a4":
        # Two columns by three bands. Merge full rows and contiguous same-side cells.
        if rng.random() < 0.3:
            side = int(rng.integers(2))
            cells = {side, 3 - side, 4 + side}
        else:
            cells = set(rng.choice(6, size=int(rng.integers(3, 7)), replace=False))
        bands = []
        for i in range(3):
            sides = tuple(k for k in (0, 1) if 2 * i + k in cells)
            if not sides:
                continue
            if len(sides) == 1 and bands and bands[-1][2] == sides and bands[-1][1] == i:
                bands[-1] = (bands[-1][0], i + 1, sides)
            else:
                bands.append((i, i + 1, sides))
        edges = np.linspace(2, n - 2, 4).round().astype(int)
        for a, b, sides in bands:
            left = 0.53 if sides == (1,) else 0.03
            right = 0.47 if sides == (0,) else 0.97
            passage(edges[a], edges[b], left, right, int(rng.integers(2, 6)))
        for i in (0, n - 1):
            if rng.random() < 0.65:
                x = float(rng.choice([0.03, 0.47]))
                passage(i, i + 1, x, x + 0.5, 1)
    else:
        start, stop, left, right = [
            (0, n // 2, 0, 1), (n // 2, n, 0, 1), (0, n, 0, 0.48),
            (0, n, 0.52, 1), (0, n, 0, 1),
        ][int(rng.integers(5))]
        count = int(rng.integers(2, 5) if layout == "note" else rng.integers(5, 12))
        start += int(rng.integers(max(1, stop - start - count + 1)))
        passage(start, stop, left, right, count)
    return rows
