"""Fail closed if the index or reachable history contains local artifacts.

Run before committing and pushing; also usable as a Git pre-push hook.
This checks Git objects, not the working tree, so ignored local assets are safe.
"""

import subprocess
import sys

MAX_SOURCE_BYTES = 1_000_000
ARTIFACT_SUFFIXES = {
    ".wptt", ".dgrl", ".gnt", ".pot", ".pt", ".pth", ".ckpt", ".onnx",
    ".safetensors", ".h5", ".hdf5", ".npy", ".npz", ".bin", ".gguf",
    ".tflite", ".zip", ".tar", ".gz", ".7z", ".pdf", ".jpg", ".jpeg",
    ".png", ".webp", ".gif", ".tif", ".tiff", ".bmp", ".ttf", ".otf",
    ".woff", ".woff2", ".mp4", ".mov", ".sqlite", ".db",
}
PRIVATE_ROOTS = (
    "data/", "dist/", "ink_sep/runs/", "orli_ft/runs/",
    "ink_sep/in_the_wild/", "ink_sep/feedback/", "orli_ft/feedback/",
    "orli_ft/donated_cache/", "archive/orli-comparison/outputs/",
    "ink_sep/web_demo/models/", "ink_sep/web_demo/vendor/",
)
PRIVATE_NAMES = {"hebrew-fonts.zip", "0_p1.jpg"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def forbidden(path: str, size: int) -> bool:
    lower = path.lower()
    return (
        path in PRIVATE_NAMES
        or lower.startswith(PRIVATE_ROOTS)
        or lower.endswith(tuple(ARTIFACT_SUFFIXES))
        or size > MAX_SOURCE_BYTES
    )


def inspect(rows: list[tuple[str, str]], label: str) -> list[str]:
    if not rows:
        return []
    # One Git process for all object sizes, including staged changes.
    payload = b"".join((oid + "\n").encode("ascii") for oid, _ in rows)
    sizes = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize)"],
        input=payload,
    ).splitlines()
    issues = []
    for (oid, path), info in zip(rows, sizes, strict=True):
        kind, raw_size = info.split()
        if kind != b"blob":
            continue
        size = int(raw_size)
        if forbidden(path, size):
            issues.append(f"{label}: {path} ({size} bytes, {oid[:12]})")
    return issues


def main() -> int:
    rows = []
    for record in git("ls-files", "--stage", "-z").split(b"\0"):
        if record:
            metadata, path = record.split(b"\t", 1)
            oid = metadata.split()[1].decode("ascii")
            rows.append((oid, path.decode("utf-8", "surrogateescape")))
    issues = inspect(rows, "index")

    history = []
    for line in git("rev-list", "--objects", "--all", "--reflog").splitlines():
        oid, _, path = line.partition(b" ")
        if path:
            history.append(
                (oid.decode("ascii"), path.decode("utf-8", "surrogateescape"))
            )
    issues.extend(inspect(history, "history"))
    if issues:
        print("Blocked: local artifact(s) in Git index/history:", file=sys.stderr)
        for issue in sorted(set(issues)):
            print("  " + issue, file=sys.stderr)
        print("Remove staged artifacts or remediate history before pushing.", file=sys.stderr)
        return 1
    print(f"Artifact check passed: {len(rows)} indexed paths, {len(history)} historical paths.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
