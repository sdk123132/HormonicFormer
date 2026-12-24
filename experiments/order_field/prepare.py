"""Convert the official WikiText-103 raw splits, independently, to GPT-2 BPE.

No synthetic or fallback corpus. Pin inputs and perform reversible checks.
"""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from tiktoken_ext.openai_public import r50k_pat_str
from tokenizers import Tokenizer

ASSETS = json.loads(Path(__file__).with_name("assets.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def assets(root, download):
    root.mkdir(exist_ok=True, parents=True)
    for url, expected in ASSETS:
        dst = root / url.rsplit("/", 1)[-1]
        if download and not dst.exists():
            tmp = dst.with_suffix(".partial")
            with (
                urllib.request.urlopen(url + "?download=true", timeout=180) as src,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(src, out)
            if digest(tmp) != expected:
                raise ValueError(f"wrong checksum for {tmp}")
            tmp.replace(dst)
        if digest(dst) != expected:
            raise ValueError(f"wrong checksum for {dst}")


def get_codecs(path):
    # GPT-2's reversible single-byte alphabet. Recover BPE ranks from the
    # published vocabulary rather than downloading a second copy implicitly.
    byte_ids = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    printable = {chr(i): i for i in byte_ids}
    other = sorted(set(range(256)).difference(byte_ids))
    alphabet = printable | {chr(256 + i): b for i, b in enumerate(other)}
    vocab = json.loads(path.read_text(encoding="utf-8"))["model"]["vocab"]
    end = "<|endoftext|>"
    if vocab.pop(end) != 50256 or len(vocab) != 50256:
        raise ValueError("expected GPT-2 tokenizer")
    ranks = {bytes(alphabet[c] for c in piece): idx for piece, idx in vocab.items()}
    fast = tiktoken.Encoding(
        "gpt2-public", pat_str=r50k_pat_str, mergeable_ranks=ranks, special_tokens={end: 50256}
    )
    return fast, Tokenizer.from_file(str(path))


def chunks(paths):
    buf, size = [], 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(1024, columns=["text"], use_threads=False):
            for row in batch.column(0).to_pylist():
                if not row:
                    continue
                # Splitting before a single space then a non-space preserves the
                # preceding whitespace run and the next lexical token.
                if (
                    size >= 262144
                    and buf[-1].endswith("\n")
                    and row.startswith(" ")
                    and len(row) > 1
                    and not row[1].isspace()
                ):
                    yield "".join(buf)
                    buf, size = [], 0
                buf.append(row)
                size += len(row)
    if buf:
        yield "".join(buf)


def split(root, part, fast, reference, all_checks=False):
    files = [
        root / url.rsplit("/", 1)[-1]
        for url, _ in ASSETS
        if url.rsplit("/", 1)[-1].startswith(part + "-")
    ]
    out = root / (part + ".u16")
    raw = hashlib.sha256()
    previous = ""
    n = 0
    checked = 0
    boundaries = 0
    with out.with_suffix(".tmp").open("wb") as dst:
        for i, block in enumerate(chunks(files)):
            ids = fast.encode_ordinary(block)
            payload = block.encode("utf-8")
            if fast.decode_bytes(ids) != payload:
                raise ValueError("BPE round trip failed")
            if (i % 96 == 0) or all_checks or part != "train":
                alt = reference.encode(block, add_special_tokens=False).ids
                if ids != alt:
                    raise ValueError(f"independent BPE mismatch in {part} chunk {i}")
                checked += len(ids)
            if previous:
                start = block[:256]
                if fast.encode_ordinary(previous + start) != (
                    fast.encode_ordinary(previous) + fast.encode_ordinary(start)
                ):
                    raise ValueError(f"boundary mismatch in {part} chunk {i}")
                boundaries += 1
            previous = block[-256:]
            raw.update(payload)
            np.asarray(ids, dtype="<u2").tofile(dst)
            n += len(ids)
            if i % 256 == 0:
                print(part, "tokens so far", n, flush=True)
    out.with_suffix(".tmp").replace(out)
    r = {
        "tokens": n,
        "samples": n - 1,
        "raw_sha256": raw.hexdigest(),
        "u16_sha256": digest(out),
        "seams": boundaries,
        "reference_checked": checked,
    }
    print(part, r, flush=True)
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    args = parser.parse_args()
    assets(args.root, args.download)
    enc, ref = get_codecs(args.root / "tokenizer.json")
    stats = {
        part: split(args.root, part, enc, ref, args.verify_all)
        for part in ("train", "validation", "test")
    }
    (args.root / "tokens.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
