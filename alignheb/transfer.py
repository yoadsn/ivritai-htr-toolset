"""Evaluate paired descriptors and unwarped nearest-frame localization."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from alignheb import encoder, sinai, visual


@torch.inference_mode()
def style_probe(held):
    """Same text, different writer vs one changed letter, same writer."""
    rng = random.Random(413)
    scores = []
    for i, font in enumerate(held):
        other = held[(i+1) % len(held)]
        views, centers = [], []
        for _ in range(64):
            text = "".join(rng.choices(encoder.ALPHABET, k=8))
            j = rng.randrange(8)
            replacement = rng.choice(encoder.ALPHABET.replace(text[j], ""))
            edited = text[:j]+replacement+text[j+1:]
            for f, s in ((font, text), (other, text), (font, edited)):
                image, pos = encoder.view(rng, f["id"], s)
                views.append(image)
                centers.append(pos[j])
        strips = torch.from_numpy(np.stack(views)).float()[:, None]/255
        frames = encoder.trained()(strips)
        index = ((torch.tensor(centers)-.5)/encoder.STRIDE).round().long().clamp(0, frames.size(1)-1)
        z = torch.nn.functional.normalize(frames[torch.arange(len(index)), index])
        a, b, c = z[::3], z[1::3], z[2::3]
        scores.extend(zip((a*b).sum(1).tolist(), (a*c).sum(1).tolist()))
    positive, negative = np.asarray(scores).T
    return dict(pairs=len(scores), wins=int((positive > negative).sum()),
                cross_font=float(positive.mean()), changed_letter=float(negative.mean()))


def localization(result, truth):
    """Does each row's unconstrained best column land in the correct line?"""
    best = np.asarray(result["nearest"])
    rows = (np.arange(len(best))+.5)/len(best)
    lines = np.searchsorted(result["seams"], rows)
    cols = (best+.5)/len(best)
    edges = result["word_edges"]
    hits = count = 0
    for i, span in enumerate(truth):
        if span is None:
            continue
        x = cols[lines == i]
        hits += int(((x >= edges[span[0]]) & (x < edges[span[1]])).sum())
        count += len(x)
    return {"hits": hits, "rows": count}


def run(sweep=False):
    torch.set_num_threads(2)
    weights = torch.load(encoder.CHECKPOINT, map_location="cpu", weights_only=True)
    train, held = encoder.split_fonts()
    for key, fonts in (("train", train), ("held", held)):
        if [f["path"] for f in fonts] != weights[key]:
            raise ValueError("Writer split changed since training")
    totals = defaultdict(lambda: defaultdict(Counter))
    records = []

    def add(group, page):
        record = {"group": group, "sample": page.get("sample", page.get("page_index")),
                  "source": page["source_font"], "reference": page["reference_font"]}
        for key in ("projection_dtw", "paired_dtw"):
            result = page["results"][key]
            counts = dict(result["counts"], **localization(result, page["gt_spans"]))
            record[key] = counts
            totals[group][key].update(counts)
        records.append(record)

    if sweep:
        for font in held:
            for sample in sinai.catalog():
                add(font["label"], sinai.experiment(sample, "orli", font["id"]))
        Path(__file__).with_name("reference-sweep.json").write_text(json.dumps(
            dict(steps=weights["steps"], totals=totals, pages=records), indent=2)+"\n")
        for key in ("projection_dtw", "paired_dtw"):
            scores = [t[key]["exact_spans"] for t in totals.values()]
            print(key, min(scores), np.median(scores), max(scores), sum(scores))
        return
    for sample in sinai.catalog():
        add("sinai", sinai.experiment(sample, "orli"))
    print("sinai", dict(totals["sinai"]), flush=True)
    for rate in (0, .2):
        for pairing in ("same", "held"):
            group = f"{pairing}/{rate}"
            for index in range(len(held)):
                add(group, visual.experiment_page(42, index, 2.5, rate, pairing))
            print(group, dict(totals[group]), flush=True)
    Path(__file__).with_name("transfer.json").write_text(json.dumps(
        dict(steps=weights["steps"], totals=totals, pages=records), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="Repeat Sinai with every held-out reference")
    parser.add_argument("--probe", action="store_true", help="Test content preference over writer style")
    args = parser.parse_args()
    if args.probe:
        print(style_probe(encoder.split_fonts()[1]))
    else:
        run(args.sweep)
