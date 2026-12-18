"""Build the synthetic Hebrew word pool from local transcripts.

Usage: python scripts/build_hebrew_words.py NEWS_GLOB PLENUM_GLOB
Only individual Hebrew words are exported, not transcript text or metadata.
"""
import glob
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path


def counts(pattern, news):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise ValueError(f"No files match {pattern!r}")
    result = Counter()
    for name in paths:
        with open(name, encoding="utf-8") as f:
            text = json.load(f)["text"] if news else f.read()
        if not isinstance(text, str):
            raise ValueError(f"Expected text string in {name}")
        result.update(re.findall(r"[\u05d0-\u05ea]{2,12}", text))
    return result


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    # Preserve the existing vocabulary and sample both sources equally.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # The pre-existing hand-curated list is independent of generated additions.
    from document_synth.synth import _BASE_HEBREW_WORDS
    chosen = set(_BASE_HEBREW_WORDS)
    rng = random.Random(20261216)
    pools = [counts(sys.argv[1], True), counts(sys.argv[2], False)]
    candidates = []
    for pool in pools:
        # Require repetition to suppress transcription errors and one-off names.
        eligible = sorted(w for w, n in pool.items() if n >= 3 and w not in chosen)
        rng.shuffle(eligible)
        candidates.append(eligible)
    for i in range(max(map(len, candidates))):
        for pool in candidates:
            if i < len(pool):
                chosen.add(pool[i])
                if len(chosen) == 2000:
                    break
        if len(chosen) == 2000:
            break
    if len(chosen) != 2000:
        raise ValueError(f"Only {len(chosen)} distinct eligible words")
    additions = sorted(chosen - set(_BASE_HEBREW_WORDS))
    output = Path(__file__).resolve().parents[1] / "document_synth" / "hebrew_words.txt"
    output.write_text("\n".join(additions) + "\n", encoding="utf-8")
    print(f"Wrote {len(additions)} additions; {len(chosen)} unique words total to {output}")


if __name__ == "__main__":
    main()
