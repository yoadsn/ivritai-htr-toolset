"""Create the fixed English pool from a UTF-8 text file.

Usage: python scripts/build_english_words.py /path/to/sample_en.txt
Only distinct lowercase words are exported, not passages.
"""
import ast
import re
import sys
from collections import Counter
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "document_synth" / "synth.py").read_text(encoding="utf-8"))
    original = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "_BASE_LATIN_WORDS" for t in node.targets))
    text = Path(sys.argv[1]).read_text(encoding="utf-8").lower()
    counts = Counter(re.findall(r"(?<![a-z'])[a-z]{2,12}(?![a-z'])", text))
    eligible = sorted((word for word, count in counts.items() if count >= 3 and word not in original),
                      key=lambda word: (-counts[word], word))
    needed = 400 - len(set(original))
    if len(eligible) < needed:
        raise ValueError("Not enough distinct repeated words")
    words = sorted(eligible[:needed])
    dest = root / "document_synth" / "english_words.txt"
    dest.write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"Wrote {len(words)} additions; {len(set(original) | set(words))} distinct words total")


if __name__ == "__main__":
    main()
