"""Local stroke JEPA. Inputs are polygon-masked ink, never transcriptions."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CACHE = Path(__file__).with_name(".jepa")
PATCH = 8
FLANK = 4
WIDTHS = (1, 2, 3, 4)


def split(page):
    # Keep multi-page letter series intact. No claim of writer-disjointness.
    n = int(page.split("_", 1)[0])
    if 81 <= n <= 96:
        return "later"
    if 98 <= n <= 103 or 119 <= n <= 121 or 128 <= n <= 139:
        return "other"
    return "train"


def load_lines(path):
    groups = {key: [] for key in ("train", "later", "other")}
    with np.load(path, allow_pickle=False) as data:
        ink, offsets = data["ink"], data["offsets"]
        for page, line_id, start, stop in zip(data["pages"], data["ids"], offsets[:-1], offsets[1:]):
            image = ink[start:stop].reshape(32, -1)
            if image.shape[1] >= PATCH*(2*FLANK+max(WIDTHS)):
                groups[split(page)].append((str(page), str(line_id), image))
    return groups


class StrokeEncoder(nn.Module):
    """A descriptor sees one 32×8 patch only, no neighbors or batch statistics."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, 2, 1), nn.GELU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.GELU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.GELU(),
            nn.Flatten(), nn.Linear(256, 48), nn.LayerNorm(48))

    def forward(self, patches):
        b, n, h, w = patches.shape
        return self.net(patches.reshape(b*n, 1, h, w)).reshape(b, n, -1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2*FLANK*48+4, 384), nn.LayerNorm(384),
                                 nn.GELU(), nn.Linear(384, 256), nn.GELU(), nn.Linear(256, 4*48))

    def forward(self, context, width):
        # The only conditioning variable is the size of the hole.
        z = context.new_zeros(len(context), 4)
        z[:, width-1] = 1
        pred = self.net(torch.cat((context.flatten(1), z), dim=1))
        return pred.reshape(-1, 4, 48)[:, :width]


def parts(windows, width, device):
    tiles = torch.from_numpy(windows).float().reshape(len(windows), 32, -1, PATCH).transpose(1, 2)/255
    visible = torch.cat((tiles[:, :FLANK], tiles[:, FLANK+width:]), dim=1)
    return visible.contiguous().to(device), tiles[:, FLANK:FLANK+width].contiguous().to(device)


def batch(lines, rng, size, width):
    length = PATCH*(2*FLANK+width)
    windows = []
    for i in rng.integers(len(lines), size=size):
        image = lines[i][2]
        x = rng.integers(image.shape[1]-length+1)
        windows.append(image[:, x:x+length])
    return np.stack(windows)


def regularize(features):
    # VICReg-style spread and redundancy penalties on student features.
    x = features.flatten(0, 1)
    x = x - x.mean(0)
    cov = x.T @ x / (len(x)-1)
    var = cov.diagonal()
    spread = F.relu(.8 - (var+1e-4).sqrt()).mean()
    redundancy = (cov.square().sum() - var.square().sum()) / len(var)
    return spread + .025*redundancy


def train(lines, steps, device, seed, size, frozen=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    student = StrokeEncoder().to(device)
    student.requires_grad_(not frozen)
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    predictor = Predictor().to(device)
    optimizer = torch.optim.AdamW([*student.parameters(), *predictor.parameters()], lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00005)
    history = []
    start = time.monotonic()
    for step in range(1, steps+1):
        width = int(rng.choice(WIDTHS))
        visible, hidden = parts(batch(lines, rng, size, width), width, device)
        # Same photometry on either side, no resampling across the mask.
        visible = visible.pow(.8+.4*rng.random()) * (.8+.3*rng.random())
        features = student(visible)
        prediction = predictor(features, width)
        with torch.no_grad():
            target = teacher(hidden)
        similarity = F.cosine_similarity(prediction, target, dim=-1).mean()
        reg = similarity.new_zeros(()) if frozen else regularize(features)
        loss = 1 - similarity + reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 2.)
        optimizer.step()
        scheduler.step()
        if not frozen:
            with torch.no_grad():
                for t, s in zip(teacher.parameters(), student.parameters()):
                    t.lerp_(s, .01)
        if step == 1 or step % 250 == 0 or step == steps:
            entry = dict(step=step, width=width*PATCH, cosine=round(similarity.item(), 4),
                         regularizer=round(reg.item(), 4), seconds=round(time.monotonic()-start, 2))
            print(entry, flush=True)
            history.append(entry)
    return dict(student=student.cpu().state_dict(), teacher=teacher.cpu().state_dict(),
                predictor=predictor.cpu().state_dict(), history=history, steps=steps, seed=seed,
                batch_size=size, device=device, frozen=frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", default=2000, type=int)
    parser.add_argument("--seed", default=731, type=int)
    parser.add_argument("--batch", default=128, type=int)
    parser.add_argument("--frozen", action="store_true", help="Train predictor only on random features")
    args = parser.parse_args()
    torch.set_num_threads(2)
    groups = load_lines(CACHE/"sinai.npz")
    manifest = {key: dict(pages=sorted(set(x[0] for x in lines)), lines=len(lines))
                for key, lines in groups.items()}
    print({k: (len(v["pages"]), v["lines"]) for k,v in manifest.items()}, flush=True)
    result = train(groups["train"], args.steps, args.device, args.seed, args.batch, args.frozen)
    path = CACHE/("random.pt" if args.frozen else "canary.pt")
    torch.save(dict(result, manifest=manifest), path)
    print("Saved", path)


if __name__ == "__main__":
    main()
