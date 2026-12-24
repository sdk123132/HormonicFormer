"""Make three contiguous disjoint pieces from train only, never from evaluation data."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def separate(root):
    train = np.memmap(root / "train.u16", mode="r", dtype="<u2")
    counts = {"fit": 1048577, "dev": 196609}
    memory_size = len(train) - sum(counts.values())
    if memory_size < 1:
        raise ValueError("need the full WikiText-103 training set")
    start = 0
    pieces = {}
    for key, n in {"memory": memory_size, **counts}.items():
        block = train[start : start + n]
        pieces[key] = {
            "start": start,
            "end": start + n,
            "tokens": n,
            "sha256": hashlib.sha256(block).hexdigest(),
        }
        block.tofile(root / (key + ".u16"))
        start += n
    assert start == len(train)
    (root / "pieces.json").write_text(json.dumps(pieces, indent=2) + "\n")
    print({k: p["tokens"] for k, p in pieces.items()})


if __name__ == "__main__":
    separate(Path(sys.argv[1]))
