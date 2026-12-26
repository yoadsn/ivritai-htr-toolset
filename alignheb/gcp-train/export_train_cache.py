"""Export only v3 training strips without modifying the source cache."""
import argparse
import json
from pathlib import Path


def export(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError("source and destination must be separate directories")
    metadata = json.loads((source / "cache.json").read_text())
    ink = source / "ink.f32"
    if (metadata["version"] != 3 or metadata["height"] != 96
            or metadata["dtype"] != "float32"
            or ink.stat().st_size != metadata["size"] * 4):
        raise ValueError("incompatible or incomplete v3 cache")
    destination.mkdir(parents=True, exist_ok=False)
    records, offset = [], 0
    with ink.open("rb") as src, (destination / "ink.f32").open("xb") as dst:
        for record in metadata["lines"]:
            if record["split"] != "train":
                continue
            start, size = int(record["offset"]), 96 * int(record["width"])
            if start < 0 or size <= 0 or start + size > metadata["size"]:
                raise ValueError("invalid record bounds")
            src.seek(start * 4)
            remaining = size * 4
            while remaining:
                chunk = src.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("truncated input")
                dst.write(chunk)
                remaining -= len(chunk)
            records.append(dict(record, offset=offset))
            offset += size
    if not records:
        raise ValueError("no training records")
    metadata.update(size=offset, lines=records)
    (destination / "cache.json").write_text(json.dumps(metadata) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination", help="New directory; must not exist")
    args = parser.parse_args()
    export(args.source, args.destination)
