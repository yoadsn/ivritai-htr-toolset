"""Paired matching comparison; one frozen checkpoint, same costs for both paths."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from alignheb import encoder, sinai, visual


METHODS = ("paired_dtw", "paired_gap", "paired_hybrid")


def run(sweep=False, short=False):
    torch.set_num_threads(2)
    totals = defaultdict(lambda: defaultdict(Counter))
    pages = []

    def add(group, page):
        entry = {"group": group, "page": page.get("sample", page.get("page_index"))}
        for name in METHODS:
            result = page["results"][name]
            totals[group][name].update(result["counts"])
            entry[name] = result["counts"]["exact_spans"]
            if "sample" in page:
                entry[name+"_errors"] = [i+1 for i, (pred, gt) in
                                         enumerate(zip(result["spans"], page["gt_spans"])) if gt and pred != gt]
        pages.append(entry)

    if sweep:
        for font in encoder.split_fonts()[1]:
            for sample in sinai.catalog():
                add(font["label"], sinai.experiment(sample, "orli", font["id"]))
        for name in METHODS:
            scores = sorted(t[name]["exact_spans"] for t in totals.values())
            print(name, scores, sum(scores))
        Path(__file__).with_name("matching-fonts.json").write_text(json.dumps(pages, indent=2)+"\n")
        return
    for cap in (() if short else (False, True)):
        group = "sinai_cap" if cap else "sinai"
        for sample in sinai.catalog():
            add(group, sinai.experiment(sample, "orli", cap=cap))
        print(group, dict(totals[group]), flush=True)
    factor, start = (1., 20) if short else (2.5, 0)
    for group in ("clean", "substitute", "edges", "insert", "delete", "mixed"):
        for i in range(start, start+20):
            add(group, visual._page(42, i, factor, .2 if group == "substitute" else 0, False,
                                    "held", "substitute" if group == "clean" else group))
        print(group, dict(totals[group]), flush=True)
    report = {"checkpoint_sha256": hashlib.sha256(encoder.CHECKPOINT.read_bytes()).hexdigest(),
              "seed": 42, "line_width_factor": factor, "pairing": "held", "totals": totals, "pages": pages}
    name = "matching-short.json" if short else "matching-guarded.json"
    Path(__file__).with_name(name).write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sweep", action="store_true", help="Repeat Sinai with each held-out reference font")
    modes.add_argument("--short", action="store_true", help="Fresh synthetic pages 21–40, short wrapping")
    args = parser.parse_args()
    run(args.sweep, args.short)
