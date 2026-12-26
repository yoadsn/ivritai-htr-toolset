"""Label-free, same-line continuation probes for the stroke canary."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from alignheb.jepa import CACHE, FLANK, PATCH, WIDTHS, Predictor, StrokeEncoder, batch, load_lines, parts


def quartets(lines, width, rng):
    """No candidate target is visible in another candidate's context."""
    margin, gap = FLANK*PATCH, width*PATCH
    length = 2*margin + gap
    windows = []
    for _, _, image in lines:
        slack = image.shape[1] - length - 3*(margin+gap)
        if slack < 0:
            continue
        starts = np.arange(4)*(margin+gap) + np.sort(rng.integers(slack+1, size=4))
        windows.extend(image[:, x:x+length] for x in starts)
    return np.stack(windows)


def rank(prediction, target):
    p, t = (F.normalize(x.reshape(-1, 4, x.shape[1]*x.shape[2]), dim=-1)
            for x in (prediction, target))
    scores = p @ t.transpose(1, 2)
    diagonal = scores.diagonal(dim1=1, dim2=2)
    # Fractional credit for ties, including all-white targets.
    best = scores.amax(-1)
    hits = (diagonal == best).float() / (scores == best.unsqueeze(-1)).sum(-1)
    return hits.flatten()


def average(x):
    return round(x.float().mean().item(), 4) if x.numel() else None


def probe(lines, width, student, teacher, predictor, mean, gallery=None):
    windows = quartets(lines, width, np.random.default_rng(832+width))
    context, hidden = parts(windows, width, "cpu")
    features = student(context)
    target = F.normalize(teacher(hidden), dim=-1) - mean
    pred = F.normalize(predictor(features, width), dim=-1) - mean
    hits = rank(pred, target)
    if gallery is not None:
        collect_examples(gallery, windows, width, pred, target)
    # Independently shuffle contexts per line, including fixed points (25% null).
    order = np.random.default_rng(75).random((len(features)//4, 4)).argsort(1)
    swapped = features[torch.from_numpy((order+4*np.arange(len(order))[:, None]).flatten())]
    shuffled = rank(F.normalize(predictor(swapped, width), dim=-1)-mean, target)
    # A simple feature-free continuation: nearest two columns on both sides.
    left = context[:, FLANK-1, :, -2:].mean(-1)
    right = context[:, FLANK, :, :2].mean(-1)
    alpha = torch.linspace(0, 1, width*PATCH)
    interp = left[:, :, None]*(1-alpha) + right[:, :, None]*alpha
    raw = rank(interp, hidden.transpose(1, 2).flatten(2))
    # Strong low-level control: only compare the two pixels on either side
    # of each seam. Interior-only retrieval omits an entire tile at both ends.
    boundary = torch.stack([left, right], 1)
    ends = torch.stack([hidden[:, 0, :, :2].mean(-1), hidden[:, -1, :, -2:].mean(-1)], 1)
    seam = rank(boundary, ends)
    interior = {}
    if width >= 3:
        interior_hits = rank(pred[:, 1:-1], target[:, 1:-1])
        inner_pixels = hidden[:, 1:-1].transpose(1, 2).flatten(2)
        interior_raw = rank(interp[:, :, PATCH:-PATCH], inner_pixels)
        interior = dict(interior=average(interior_hits), interior_interpolation=average(interior_raw))
    # Geometry-only proxy: a run of >=4 quiet columns adjoining ink.
    columns = hidden.transpose(1, 2).flatten(2).amax(1)
    quiet = columns < .25
    transition = quiet.unfold(1, 4, 1).all(-1).any(-1) & (columns > .55).any(-1)
    ink = (columns > .55).any(-1)
    dense = ink.view(-1, 4).all(1).repeat_interleave(4)
    return dict(queries=len(hits), top1=average(hits), shuffled=average(shuffled),
                interpolation=average(raw), seam_only=average(seam), **interior, ink_space_count=int(transition.sum()),
                ink_space=average(hits[transition]), all_ink_candidates=int(dense.sum()),
                all_ink_top1=average(hits[dense]), all_ink_interpolation=average(raw[dense]))


def collect_examples(gallery, windows, width, pred, target):
    """Sample without filtering on correctness; reorder candidates for inspection."""
    rng = np.random.default_rng(414+width)
    def png(ink):
        buf = io.BytesIO()
        Image.fromarray(255-ink).save(buf, format="PNG")
        return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
    for i in rng.choice(len(windows)//4, 12, replace=False):
        idx = 4*i + int(rng.integers(4))
        order = 4*i + rng.permutation(4)
        scores = F.cosine_similarity(pred[idx].flatten()[None], target[order].flatten(1))
        margin = FLANK*PATCH
        gallery.append(dict(width=width*PATCH, left=png(windows[idx, :, :margin]),
                            right=png(windows[idx, :, -margin:]),
                            choices=[png(windows[j, :, margin:-margin]) for j in order],
                            actual=int(np.flatnonzero(order == idx)[0]), guess=int(scores.argmax())))


@torch.inference_mode()
def evaluate(frozen=False):
    torch.set_num_threads(2)
    groups = load_lines(CACHE/"sinai.npz")
    checkpoint = torch.load(CACHE/("random.pt" if frozen else "canary.pt"), map_location="cpu", weights_only=True)
    student, teacher, predictor = StrokeEncoder(), StrokeEncoder(), Predictor()
    for name, model in (("student", student), ("teacher", teacher), ("predictor", predictor)):
        model.load_state_dict(checkpoint[name])
        model.eval()
    for key, lines in groups.items():
        assert sorted(set(x[0] for x in lines)) == checkpoint["manifest"][key]["pages"]
    train = batch(groups["train"], np.random.default_rng(910), 1024, 1)
    z = teacher(parts(train, 1, "cpu")[0]).flatten(0, 1)
    mean = F.normalize(z, dim=-1).mean(0)
    eig = torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(0)
    report = {key: checkpoint[key] for key in ("steps", "batch_size", "seed", "device", "history")}
    report["teacher_effective_rank"] = round(torch.distributions.Categorical(probs=eig).entropy().exp().item(), 2)
    report["encoder_params"] = sum(p.numel() for p in student.parameters())
    report["splits"] = {k: dict(pages=len(v["pages"]), lines=v["lines"]) for k,v in checkpoint["manifest"].items()}
    gallery = []
    report["retrieval"] = {key: {str(w*PATCH): probe(groups[key], w, student, teacher, predictor, mean,
                                                    gallery if not frozen and key == "other" else None)
                                 for w in WIDTHS} for key in ("later", "other")}
    if gallery:
        template = Path(__file__).with_name("jepa_gallery.html").read_text()
        (CACHE/"gallery.html").write_text(template.replace("/*examples*/[]", json.dumps(gallery)))
    report["frozen"] = frozen
    path = Path(__file__).with_name("jepa-random.json" if frozen else "jepa-results.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["splits"], report["encoder_params"], report["teacher_effective_rank"])
    for key, values in report["retrieval"].items():
        for width, result in values.items():
            print(key, width, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", action="store_true")
    evaluate(parser.parse_args().frozen)
