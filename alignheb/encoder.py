"""Paired local descriptors for unmarked Hebrew. Run with python -m alignheb.encoder."""
import argparse
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch import nn
from torch.nn import functional as F

from alignheb import control

CHECKPOINT = Path(__file__).with_name("paired.pt")
ALPHABET = "".join(sorted(control.LETTERS))
STRIDE = 4


def split_fonts():
    fonts = sorted(control.eligible_fonts(), key=lambda f: f["path"])
    random.Random(731).shuffle(fonts)
    return fonts[20:], fonts[:20]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for out, stride in [(24, 2), (32, 2), (48, (2, 1)), (64, (2, 1)), (80, 1), (96, 1)]:
            layers.extend([nn.Conv2d(channels, out, 3, stride, 1, bias=False),
                           nn.BatchNorm2d(out), nn.ReLU()])
            channels = out
        self.net = nn.Sequential(*layers, nn.Conv2d(96, 64, (2, 1)))
        self.letters = nn.Linear(64, len(ALPHABET))

    def forward(self, x):
        return self.net(x).squeeze(2).transpose(1, 2)


@lru_cache(maxsize=1)
def trained():
    model = Encoder()
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if [f["path"] for f in split_fonts()[1]] != weights["held"]:
        raise ValueError("Writer split changed since training; regenerate the checkpoint")
    model.load_state_dict(weights["state"])
    return model.eval()


@torch.inference_mode()
def describe(image):
    """Tight 24px ink in a 32px field. Reverse frame order, never pixels."""
    ink = 1 - torch.from_numpy(np.array(image)).float()/255
    strip = F.pad(ink[None, None], (0, 0, 4, 4))
    return F.normalize(trained()(strip)[0], dim=-1).flip(0).numpy()


@lru_cache(None)
def glyph(font_id, char):
    font = control.load_font(font_id, 40)
    image = Image.new("L", (100, 120))
    ImageDraw.Draw(image).text((10, 24), char, font=font, fill=255)
    box = image.getbbox()
    return np.asarray(image.crop(box)), box[0]-10, box[1], font.getlength(char)


def view(rng, font_id, text):
    """Lay out left to right in visual order; track each logical glyph center."""
    canvas = np.zeros((128, 1024), np.uint8)
    x, centers = 20, []
    for char in text[::-1]:
        if char == " ":
            x += rng.randint(7, 22)
            continue
        pixels, dx, y, advance = glyph(font_id, char)
        h, w = pixels.shape
        y += 4 + rng.randint(-2, 2)
        region = canvas[y:y+h, x+dx:x+dx+w]
        np.maximum(region, pixels, out=region)
        centers.append(x+dx+w/2)
        x += max(2, round(advance)+rng.randint(-2, 2))
    image = Image.fromarray(canvas)
    box = image.getbbox()
    h = rng.randint(21, 31)
    w = min(156, round((box[2]-box[0])*h/(box[3]-box[1])*rng.uniform(.82, 1.2)))
    image = image.crop(box).resize((w, h), Image.Resampling.BILINEAR)
    strip = Image.new("L", (160, 32))
    left = rng.randint(1, 159-w)
    strip.paste(image, (left, rng.randint(0, 32-h)))
    shear = rng.uniform(-.21, .21)
    strip = strip.transform(strip.size, Image.Transform.AFFINE, (1, shear, -16*shear, 0, 1, 0),
                            Image.Resampling.BILINEAR)
    if rng.random() < .25:
        strip = strip.filter(ImageFilter.GaussianBlur(rng.uniform(.3, .85)))
    pos = [left+(c-box[0])*w/(box[2]-box[0]) for c in reversed(centers)]
    return np.asarray(strip), pos


def batch(rng, fonts, size, device):
    views, positions, labels = [], [], []
    for _ in range(size):
        chars = rng.choices(ALPHABET, k=8)
        split = rng.randint(2, 6)
        text = "".join(chars[:split])+" "+"".join(chars[split:])
        labels.extend(map(ALPHABET.index, chars))
        for font in rng.sample(fonts, 2):
            im, pos = view(rng, font["id"], text)
            views.append(im)
            positions.append(pos)
    x = torch.from_numpy(np.stack(views)).float()[:, None]/255
    x = x.pow(torch.rand(len(x), 1, 1, 1)*1.1+.55)
    x *= torch.rand(len(x), 1, 1, 1)*.45+.62
    # Soft sampling across nearby frames accounts for uncertain glyph centers.
    centers = torch.tensor(positions)[:, :, None]
    weights = torch.softmax(-.5*((centers-.5-torch.arange(40)*STRIDE)/2.4)**2, dim=-1)
    return x.to(device), weights.to(device), torch.tensor(labels, device=device)


def objective(model, x, weights, labels):
    pooled = weights @ model(x)
    a, b = [z.flatten(0, 1) for z in (pooled[::2], pooled[1::2])]
    logits = F.normalize(a) @ F.normalize(b).T / .09
    target = torch.arange(len(a), device=x.device)
    repeats = (labels[:, None] == labels[None, :]) & (target[:, None] != target[None, :])
    logits = logits.masked_fill(repeats, -1e4)
    contrast = (F.cross_entropy(logits, target)+F.cross_entropy(logits.T, target))/2
    letters = model.letters(torch.cat([a, b]))
    truth = labels.repeat(2)
    return contrast + F.cross_entropy(letters, truth), (letters.argmax(1) == truth).float().mean()


def train(steps, device, output):
    torch.manual_seed(731)
    torch.set_num_threads(2)
    rng = random.Random(731)
    train_fonts, held = split_fonts()
    model = Encoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00015)
    print(device, sum(p.numel() for p in model.parameters()), len(train_fonts), len(held))
    start = time.monotonic()
    for step in range(1, steps+1):
        optimizer.zero_grad(set_to_none=True)
        loss, acc = objective(model, *batch(rng, train_fonts, 32, device))
        loss.backward()
        optimizer.step()
        schedule.step()
        if step in (1, steps) or step % 250 == 0:
            model.eval()
            with torch.no_grad():
                val, vacc = objective(model, *batch(random.Random(991), held, 64, device))
            print(step, "loss %.3f train %.3f held loss %.3f held %.3f time %.1fs" %
                  (loss.item(), acc.item(), val.item(), vacc.item(), time.monotonic()-start), flush=True)
            model.train()
    torch.save(dict(state=model.cpu().state_dict(), steps=steps,
                    train=[f["path"] for f in train_fonts], held=[f["path"] for f in held]), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    train(args.steps, args.device, args.output)
