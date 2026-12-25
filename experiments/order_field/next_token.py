"""Materialize predictions from the prefix alone or check them against the fast scorer."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from replay import F, H, P, V, columns, probability, read_weights, weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--bin", type=Path, default=Path("./predict"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--prompt")
    a = parser.parse_args()
    model = read_weights(a.run)
    if a.check:
        q = np.fromfile(a.root / "dev.u16", dtype="<u2")
        fast = np.memmap(a.root / "dev.f32", dtype="<f4", mode="r").reshape(len(q) - 1, H, F + P)
        inputs = {
            i: q[max(i - 1024, 0) : i]
            for i in [1, 2, 7, 9, 99, 1023, 1024, 1025, 20001, len(q) - 1]
        }
    else:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(a.root / "tokenizer.json"))
        tokens = tokenizer.encode(a.prompt, add_special_tokens=False).ids
        if not tokens:
            parser.error("please specify a nonempty prompt")
        inputs = {0: np.array(tokens[-1024:], dtype="<u2")}
    with tempfile.TemporaryDirectory() as d:
        args = [a.bin.resolve(), a.root / "memory.u16", a.root / "memory.idx"]
        for i, prefix in inputs.items():
            src = Path(d) / f"{i}.u16"
            prefix.tofile(src)
            args += [src, src.with_suffix(".f32")]
        subprocess.run(args, check=True)
        for i in inputs:
            x, p, dist = columns(Path(d) / f"{i}.f32", model)
            if a.check:
                np.testing.assert_array_equal(x, fast[i - 1, :, :F])
                np.testing.assert_array_equal(p[:, :, q[i]], fast[i - 1, :, F:])
                ref = probability((weights(x[None], model)[0] * fast[i - 1, :, F:]).sum())
                np.testing.assert_allclose(dist[q[i]], ref, atol=1e-12, rtol=0)
            else:
                for t in np.argsort(-dist)[:10]:
                    print(f"{int(t):5d}  {dist[t]:.7f}", repr(tokenizer.decode([int(t)])))
        if a.check:
            print(
                len(inputs),
                "prefix-only distributions with",
                V,
                "columns agree with target scoring",
            )


if __name__ == "__main__":
    main()
