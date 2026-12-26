"""Contextual masked-patch JEPA on native v2 ink windows.

SUSReg adaptation of SPHERE-JEPA (https://arxiv.org/abs/2605.26900,
Eq. 2-4): normalize online visible patch features, project onto random unit
directions, and compare empirical characteristic functions with the spherical
projection law. D=272 permits the paper's D>256 Gaussian approximation.
We multiply projections by sqrt(D), use a standard Gaussian reference, and
integrate against a standard Gaussian frequency weight by fixed quadrature;
this changes the frequency bandwidth relative to unscaled projections. As in
Eq. 2 the discrepancy is multiplied by the sample count. Patches across windows
and positions form one view, not the paper's multi-view image objective. The
prediction loss is cosine on masked patches, not their multi-view invariance.
"""
import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HEIGHT, WIDTH, PATCH = 192, 384, 16
ROWS, COLS = HEIGHT // PATCH, WIDTH // PATCH
TOKENS = ROWS * COLS
OUTPUT = Path(__file__).with_name('.jepa') / 'v2'


def gather(x, indices):
    return x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


class ContextJEPA(nn.Module):
    def __init__(self, dim=272, depth=2, heads=8):
        super().__init__()
        self.dim = dim
        self.patch = nn.Conv2d(1, dim, PATCH, stride=PATCH)
        self.position = nn.Parameter(torch.randn(1, TOKENS, dim) * .02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        self.cross = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.predictor = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2),
                                       nn.GELU(), nn.Linear(dim * 2, dim))

    def _embed(self, x):
        if x.shape[1:] != (1, HEIGHT, WIDTH):
            raise ValueError('expected Bx1x192x384 windows')
        return self.patch(x).flatten(2).transpose(1, 2)

    def encode(self, x):
        return self.norm(self.encoder(self._embed(x) + self.position))

    def visible(self, x, hidden):
        b = x.shape[0]
        if hidden.ndim != 2 or hidden.shape[0] != b or hidden.dtype != torch.long:
            raise ValueError('hidden must be BxK long indices')
        if hidden.shape[1] == 0 or hidden.shape[1] >= TOKENS:
            raise ValueError('hidden must leave at least one visible patch')
        if (hidden < 0).any() or (hidden >= TOKENS).any():
            raise ValueError('hidden index out of range')
        mask = torch.ones(b, TOKENS, dtype=torch.bool, device=x.device)
        mask.scatter_(1, hidden, False)
        if not torch.all(mask.sum(1) == TOKENS - hidden.shape[1]):
            raise ValueError('duplicate hidden indices')
        indices = torch.arange(TOKENS, device=x.device).expand(b, -1)[mask].reshape(b, -1)
        # Convolution kernel equals stride: no hidden pixel reaches a visible token.
        tokens = gather(self._embed(x), indices) + gather(self.position.expand(b, -1, -1), indices)
        return self.norm(self.encoder(tokens))

    def predict_with_features(self, x, hidden):
        visible = self.visible(x, hidden)
        q = gather(self.position.expand(x.shape[0], -1, -1), hidden) + self.query
        attended, _ = self.cross(q, visible, visible, need_weights=False)
        return self.predictor(q + attended), visible

    def predict(self, x, hidden):
        return self.predict_with_features(x, hidden)[0]


def build_model():
    return ContextJEPA()


def sample_masks(body, widths, rng):
    """Rectangular contiguous patches, shared shape per batch, varying location.

    Body is an approximate ink-mass height, not a character width. Randomly
    sample 0.5-2 body heights horizontally, full height or a partial-height
    rectangle. Start positions include whitespace, including transitions. Only
    columns with at least one valid pixel may be hidden; no ink filtering.
    """
    body = np.asarray(body, dtype=float).reshape(-1)
    widths = np.asarray(widths, dtype=int).reshape(-1)
    if not len(body) or len(body) != len(widths) or np.any(widths < 1):
        raise ValueError('invalid body/width batch')
    valid = np.minimum(COLS, (widths + PATCH - 1) // PATCH)
    # A common count keeps batched attention dense even for short windows.
    gap = max(1, min(int(valid.min()), COLS - 1,
                     round(float(np.median(np.maximum(body, 1))) * rng.uniform(.5, 2.) / PATCH)))
    full = bool(rng.integers(2))
    height = ROWS if full else int(rng.integers(2, ROWS))
    masks = []
    for cols in valid:
        x = int(rng.integers(int(cols) - gap + 1))
        y = 0 if full else int(rng.integers(ROWS - height + 1))
        masks.append([r * COLS + c for r in range(y, y + height) for c in range(x, x + gap)])
    return np.asarray(masks, dtype=np.int64)


def susreg(features, generator, directions=64, frequencies=17):
    """Sketched Epps-Pulley discrepancy on online visible patch features."""
    z = F.normalize(features.reshape(-1, features.shape[-1]), dim=-1)
    n, d = z.shape
    if d <= 256:
        raise ValueError('Gaussian sphere approximation requires dimension > 256')
    # CPU generator keeps the regularizer's random stream independent of data.
    a = torch.randn(d, directions, generator=generator, dtype=torch.float32).to(z.device)
    a = F.normalize(a, dim=0)
    projected = (z @ a) * math.sqrt(d)
    t = torch.linspace(-3., 3., frequencies, device=z.device, dtype=z.dtype)
    weight = torch.exp(-.5 * t.square())
    weight = weight / weight.sum()
    phase = projected.unsqueeze(-1) * t
    real = phase.cos().mean(0)
    imag = phase.sin().mean(0)
    target = torch.exp(-.5 * t.square())
    return n * (((real - target).square() + imag.square()) * weight).sum(-1).mean()


def update_ema(teacher, online, decay):
    with torch.no_grad():
        for target, source in zip(teacher.parameters(), online.parameters()):
            target.lerp_(source, 1 - decay)


def objective(model, teacher, x, hidden, mode, generator, reg_weight=.01):
    if mode not in ('ema', 'sphere', 'sphere_ema'):
        raise ValueError('unknown mode')
    pred, features = model.predict_with_features(x, hidden)
    with torch.no_grad():
        targets = gather((model if mode == 'sphere' else teacher).encode(x), hidden)
    prediction = (1 - F.cosine_similarity(pred, targets, dim=-1)).mean()
    reg = susreg(features, generator) if mode != 'ema' else prediction.new_zeros(())
    return prediction + reg_weight * reg, prediction.detach(), reg.detach()


def train(windows, mode, steps, batch_size, device, seed=731, lr=.0003,
          decay=.99, reg_weight=.01):
    if steps < 1 or batch_size < 1:
        raise ValueError('steps and batch size must be positive')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mask_rng = np.random.default_rng(seed + 1)
    reg_rng = torch.Generator(device='cpu').manual_seed(seed + 2)
    model = build_model().to(device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval() if mode != 'sphere' else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    start = time.monotonic()
    history = []
    model.train()
    for step in range(1, steps + 1):
        images, body, widths = windows.batch(batch_size, rng)
        x = torch.as_tensor(images, dtype=torch.float32, device=device)
        hidden = torch.as_tensor(sample_masks(body, widths, mask_rng), device=device)
        loss, prediction, reg = objective(model, teacher, x, hidden, mode, reg_rng, reg_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if teacher is not None:
            update_ema(teacher, model, decay)
        if step == 1 or step % 100 == 0 or step == steps:
            entry = dict(step=step, loss=loss.item(), prediction=prediction.item(),
                         regularizer=reg.item(), seconds=time.monotonic() - start)
            history.append(entry)
            print(entry, flush=True)
    return dict(model=model.cpu().state_dict(), mode=mode, steps=steps, seed=seed,
                batch_size=batch_size, lr=lr, decay=decay, reg_weight=reg_weight,
                history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('ema', 'sphere', 'sphere_ema'), required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--decay', type=float, default=.99)
    parser.add_argument('--reg-weight', type=float, default=.01)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    from alignheb.jepa_v2_cache import Windows
    torch.set_num_threads(2)
    result = train(Windows('train'), args.mode, args.steps, args.batch, args.device,
                   args.seed, args.lr, args.decay, args.reg_weight)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / (args.mode + '.pt')
    torch.save(result, path)
    print('Saved', path, flush=True)


if __name__ == '__main__':
    main()
