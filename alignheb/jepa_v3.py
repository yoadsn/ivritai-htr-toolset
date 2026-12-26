"""Strip JEPA with relative horizontal attention.

Inputs are ink intensities (background 0), already aligned to a common
baseline at pixel y=71. Internally padded patch centres are measured against
that baseline on the original 96px handwriting scale;
the model does not estimate a baseline from masked pixels. Horizontal
translation equivariance holds when the same set of tokens is translated
without clipping, not when additional context enters at a strip boundary.

Masking aims for 85% ink where geometrically possible. It detects even one
pixel above .2 per patch. In sparse or tightly clustered ink, the separation
constraint takes priority over the ink quota.
"""
import numpy as np
import torch
from torch import nn
from alignheb.jepa_v2 import gather, objective, susreg, update_ema

HEIGHT, WIDTH, PATCH = 96, 384, 28
PAD_Y, PAD_X = 8, 4
ROWS, COLS = (HEIGHT + 2 * PAD_Y) // PATCH, (WIDTH + 2 * PAD_X) // PATCH
TOKENS = ROWS * COLS
BASELINE = 71.
TARGETS = 3


class RelativeAttention(nn.Module):
    """Multihead attention with learned relative-column biases, never absolute x."""
    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.heads, self.head_dim = heads, dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.bias = nn.Embedding(2 * COLS - 1, heads)
        nn.init.zeros_(self.bias.weight)

    def forward(self, query, context, q_indices, k_indices):
        b, nq, dim = query.shape
        nk = context.shape[1]
        def split(t, n):
            return t.reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        q = split(self.q(query), nq)
        k = split(self.k(context), nk)
        v = split(self.v(context), nk)
        delta = (q_indices % COLS).unsqueeze(-1) - (k_indices % COLS).unsqueeze(1)
        bias = self.bias(delta + COLS - 1).permute(0, 3, 1, 2)
        weights = (q @ k.transpose(-2, -1)) * self.head_dim ** -.5 + bias
        output = weights.softmax(dim=-1) @ v
        return self.out(output.transpose(1, 2).reshape(b, nq, dim))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = RelativeAttention(dim, heads)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(),
                                nn.Linear(2 * dim, dim))

    def forward(self, x, indices):
        z = self.norm1(x)
        x = x + self.attn(z, z, indices, indices)
        return x + self.ff(self.norm2(x))


class ContextJEPA(nn.Module):
    def __init__(self, dim=272, depth=2, heads=8):
        super().__init__()
        self.dim = dim
        self.patch = nn.Conv2d(1, dim, PATCH, stride=PATCH, padding=(PAD_Y, PAD_X))
        self.vertical = nn.Linear(1, dim)
        self.encoder = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        self.query_block = Block(dim, heads)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross = RelativeAttention(dim, heads)
        self.predictor = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2),
                                       nn.GELU(), nn.Linear(dim * 2, dim))

    def _position(self, indices):
        y = ((indices // COLS).to(self.vertical.weight.dtype) * PATCH
             + (PATCH - 1) / 2 - PAD_Y - BASELINE) / HEIGHT
        return self.vertical(y.unsqueeze(-1))

    def _embed(self, x):
        if x.ndim != 4 or x.shape[1:] != (1, HEIGHT, WIDTH):
            raise ValueError(f'expected Bx1x{HEIGHT}x{WIDTH} strips')
        return self.patch(x).flatten(2).transpose(1, 2)

    def _encode(self, tokens, indices):
        tokens = tokens + self._position(indices)
        for block in self.encoder:
            tokens = block(tokens, indices)
        return self.norm(tokens)

    def encode(self, x):
        tokens = self._embed(x)
        indices = torch.arange(TOKENS, device=x.device).expand(x.shape[0], -1)
        return self._encode(tokens, indices)

    def _visible_indices(self, x, hidden):
        if (hidden.ndim != 2 or hidden.shape[0] != x.shape[0]
                or hidden.dtype != torch.long or hidden.device != x.device):
            raise ValueError('hidden must be BxK long indices on the input device')
        if hidden.shape[1] == 0 or hidden.shape[1] >= TOKENS:
            raise ValueError('hidden must leave at least one visible patch')
        if (hidden < 0).any() or (hidden >= TOKENS).any():
            raise ValueError('hidden index out of range')
        mask = torch.ones(x.shape[0], TOKENS, dtype=torch.bool, device=x.device)
        mask.scatter_(1, hidden, False)
        if not torch.all(mask.sum(1) == TOKENS - hidden.shape[1]):
            raise ValueError('duplicate hidden indices')
        return torch.arange(TOKENS, device=x.device).expand(x.shape[0], -1)[mask].reshape(x.shape[0], -1)

    def visible(self, x, hidden):
        indices = self._visible_indices(x, hidden)
        return self._encode(gather(self._embed(x), indices), indices)

    def predict_with_features(self, x, hidden):
        indices = self._visible_indices(x, hidden)
        visible = self._encode(gather(self._embed(x), indices), indices)
        q = self.query.expand(x.shape[0], hidden.shape[1], -1) + self._position(hidden)
        q = q + self.cross(self.cross_norm(q), visible, hidden, indices)
        q = self.query_block(q, hidden)
        return self.predictor(q), visible

    def predict(self, x, hidden):
        return self.predict_with_features(x, hidden)[0]


def build_model():
    return ContextJEPA()


def sample_masks(images, rng, k=TARGETS, patch=PATCH):
    """Sample separated singles/dominoes; quota is best-effort, not guaranteed.

    A group may only touch itself, even diagonally. Boundary-white patches
    (8-neighbours of ink) are preferred over other white patches.
    """
    images = np.asarray(images)
    if patch not in (24, PATCH):
        raise ValueError('patch must be 24 or 28')
    height, width = HEIGHT, WIDTH
    pad_y, pad_x = (0, 0) if patch == 24 else (PAD_Y, PAD_X)
    rows, cols = (height + 2 * pad_y) // patch, (width + 2 * pad_x) // patch
    if images.ndim != 4 or images.shape[1:] != (1, height, width):
        raise ValueError(f'expected Bx1x{height}x{width} strips')
    if not isinstance(k, (int, np.integer)) or k < 1 or k >= rows * cols:
        raise ValueError('k must be positive and leave a visible patch')
    padded_images = np.pad(images[:, 0], ((0, 0), (pad_y, pad_y), (pad_x, pad_x)))
    ink = padded_images.reshape(-1, rows, patch, cols, patch).max(axis=(2, 4)) > .2
    eligible = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            y, x = r * patch - pad_y, c * patch - pad_x
            eligible[r, c] = y >= 0 and x >= 0 and y + patch <= height and x + patch <= width
    results = []
    for grid in ink:
        expected = .85 * k
        quota = int(np.floor(expected)) + int(rng.random() < expected % 1)
        padded = np.pad(grid, 1)
        boundary = np.zeros_like(grid)
        for dy in range(3):
            for dx in range(3):
                boundary |= padded[dy:dy + rows, dx:dx + cols]
        boundary &= ~grid
        best = None
        best_score = None
        # Restarts allow the sampler to recover from unlucky early choices.
        for _ in range(8):
            blocked = ~eligible.copy()
            chosen = []
            ink_count = 0
            while len(chosen) < k:
                remaining = k - len(chosen)
                want_ink = ink_count < quota
                available = np.argwhere(~blocked)
                if not len(available):
                    break
                rng.shuffle(available)
                # Prefer ink while approaching the quota, then boundary whites.
                ranked = sorted(available, key=lambda rc:
                                (bool(grid[tuple(rc)]) if want_ink else
                                 bool(boundary[tuple(rc)])), reverse=True)
                r, c = map(int, ranked[0])
                group = [(r, c)]
                if remaining > 1 and rng.random() < .15:
                    neighbours = [(r + dr, c + dc) for dr, dc in
                                  ((0, 1), (0, -1), (1, 0), (-1, 0))
                                  if 0 <= r + dr < rows and 0 <= c + dc < cols
                                  and not blocked[r + dr, c + dc]]
                    if want_ink and grid[r, c]:
                        neighbours = [p for p in neighbours
                                      if grid[p] and ink_count + 2 <= quota]
                    elif not want_ink:
                        neighbours = [p for p in neighbours if not grid[p]]
                    if neighbours:
                        rng.shuffle(neighbours)
                        neighbours.sort(key=lambda rc: bool(grid[rc]) if want_ink
                                        else bool(boundary[rc]), reverse=True)
                        group.append(neighbours[0])
                for rr, cc in group:
                    chosen.append(rr * cols + cc)
                    ink_count += int(grid[rr, cc])
                for rr, cc in group:
                    blocked[max(0, rr - 1):rr + 2, max(0, cc - 1):cc + 2] = True
            score = abs(ink_count - quota)
            if len(chosen) == k and (best_score is None or score < best_score):
                best, best_score = chosen, score
            if best is not None and best_score == 0:
                break
        if best is None:
            raise ValueError('could not place k separated masked patches')
        results.append(rng.permutation(best))
    return np.asarray(results, dtype=np.int64).reshape(len(images), k)
