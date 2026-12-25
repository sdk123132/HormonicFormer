"""Independent, slow oracle for prefix information, likelihoods and normalization."""

import math
import random
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

K, F, W = 7, 18, 1024


def discount(n):
    return [0, 0.7, 1, 1.25][min(n, 3)]


def check_cell(train, q, i, k):
    out = np.zeros(24)
    if k > i:
        return out
    key, y = q[i - k : i], q[i]
    followers, prior = Counter(), defaultdict(set)
    for t in range(k, len(train)):
        if train[t - k : t] != key:
            continue
        w = train[t]
        followers[w] += 1
        prior[w].add(train[t - k - 1] if t > k else -1)
    pairs = Counter({w: len(s) for w, s in prior.items()})
    for j, c in enumerate([followers, pairs]):
        if not c:
            continue
        n = sum(c.values())
        w = np.array(list(c.values())) / n
        removed = sum(discount(v) for v in c.values())
        out[j * 6 : j * 6 + 6] = [
            math.log(1 + n),
            math.log(1 + len(c)),
            max(w),
            sum(v == 1 for v in c.values()) / len(c),
            -np.dot(w, np.log(w)),
            removed / n,
        ]
        out[F + j * 2 : F + j * 2 + 2] = [c[y] / n, (c[y] - discount(c[y])) / (n - removed)]
    local = [(q[t], i - t) for t in range(max(k, i - W + k), i) if q[t - k : t] == key]
    if local:
        c = Counter(w for w, _ in local)
        mass = sum(2 ** (-a / 64) for _, a in local)
        out[12:18] = [
            math.log1p(len(local)),
            math.log1p(len(c)),
            max(c.values()) / len(local),
            math.log1p(min(a for _, a in local)),
            math.log1p(mass),
            mass / len(local),
        ]
        out[22:] = [c[y] / len(local), sum(2 ** (-a / 64) for w, a in local if w == y) / mass]
    return out


def check(bin_dir, root):
    rng = random.Random(112358)

    def run(*args, fail=False):
        result = subprocess.run(
            [bin_dir / args[0], *args[1:]], cwd=root, capture_output=True, check=False
        )
        if bool(result.returncode) != fail:
            raise RuntimeError(result.stderr[:160])

    def build(t):
        np.array(t, dtype="<u2").tofile(root / "m")
        run("build", "m", "idx")

    def extract(q):
        np.array(q, dtype="<u2").tofile(root / "q")
        run("extract", "m", "idx", "q", "o")
        return np.fromfile(root / "o", dtype="<f4").reshape(len(q) - 1, 8, 24)

    total = 0
    for train, q in [
        ([0], [0] * 30),
        ([50255, 50256, 50256, 27, 50255], [50255, 27, 50256, 0, 50255, 50256]),
        ([0, 1, 1, 0] * 137 + [0, 1, 4], [0, 1, 1, 0] * 280 + [4, 2, 1]),
        ([rng.randrange(6) for _ in range(1171)], [rng.randrange(8) for _ in range(96)]),
    ]:
        build(train)
        actual = extract(q)
        checks = (
            list(range(1, len(q)))
            if len(q) < 200
            else [1, 3, 7, 8, 14, 511, 1023, 1024, 1025, 1118, 1120, 1122]
        )
        for i in checks:
            expected = [check_cell(train, q, i, k) for k in range(8)]
            np.testing.assert_allclose(actual[i - 1], expected, atol=1e-7, rtol=2e-6)
            total += 8
        for i in checks[::3]:
            # Change the target, replace every future token, compare features.
            revised = q[:i] + [(q[i] + 19) % 50257] + [49000] * 7
            shifted = extract(revised)
            np.testing.assert_array_equal(actual[: i - 1], shifted[: i - 1])
            np.testing.assert_array_equal(actual[i - 1, :, :F], shifted[i - 1, :, :F])
        if len(q) > W + 1:
            np.asarray(q, dtype="<u2").tofile(root / "q")
            run("extract", "m", "idx", "q", "o", "--block", "block")
            blocked = np.fromfile(root / "block", dtype="<f4").reshape(len(q) - 1, 8, 24)
            np.testing.assert_array_equal(blocked[:W], actual[:W])
            np.testing.assert_array_equal(blocked[W:], extract(q[W:]))
    train = [rng.randrange(9) for _ in range(1098)]
    build(train)
    mass_checks = 0
    for prefix in [[1], [0, 3], [2] * 8, [8, 1, 0, 8, 1, 0, 8, 1, 0], [0, 1, 8, 1] * 270]:
        all_probs = np.stack([extract(prefix + [y])[-1, :, F:] for y in range(9)])
        mass = all_probs.astype(np.float64).sum(0)
        np.testing.assert_allclose(mass[mass > 0], 1, atol=2e-7, rtol=0)
        mass_checks += int((mass > 0).sum())
    bad_idx = np.zeros(len(train), dtype="<u4")
    bad_idx.tofile(root / "bad")
    run("extract", "m", "bad", "q", "o", fail=True)
    (root / "bad").write_bytes(b"\x01")
    run("build", "bad", "idx", fail=True)
    np.array([50257], dtype="<u2").tofile(root / "bad")
    run("build", "bad", "idx", fail=True)
    print(
        total,
        "history cells matched including window boundaries,",
        mass_checks,
        "non-empty expert distributions normalized. Causality and malformed-input tests passed.",
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        check(Path(sys.argv[1]).resolve(), Path(td))
