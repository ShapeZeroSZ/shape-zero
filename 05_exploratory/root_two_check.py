#!/usr/bin/env python3
"""
root_two_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31), asked whether the leftover past 8 parts has
a size of its own: "It's the square root of 2 applied over and over".

MARK, WRITTEN BEFORE RUNNING, from the owner's words: the largest stretch |x y| for x, y of size 1 is
      1 up to 8 parts, then sqrt(2)^(doublings past 8): 1.4142, 2, 2.8284, 4 at 16, 32, 64, 128 parts.
  HIT if each is reached to 1e-6 and none is exceeded. (Seen before: random tries gave 1.407 at 16 and 1.769 at 32, so the
  16 is not blind. 64 and 128 are.)
Method: |x y| = max over z of <x y, z>; improve x, y, z in turn from many random starts. This gives values reached, so a
lower bound; "not exceeded" is over these starts, not a proof.
usage: python3 root_two_check.py
"""
from collections import Counter
import numpy as np
from keep_folding_test import tables

rng = np.random.default_rng(0)
nrm = lambda v: v / np.linalg.norm(v)


def climb(T, n, steps):
    x, y = nrm(rng.normal(size=n)), nrm(rng.normal(size=n)); old = 0
    for i in range(steps):
        A = np.tensordot(x, T, (0, 0)); z = nrm(y @ A); y = nrm(A @ z); x = T.reshape(n, n * n) @ np.outer(y, z).ravel(); c = np.linalg.norm(x); x /= c
        if c - old < 1e-14 and i > 20: break
        old = c
    return c, x, y


def main():
    print("parts   largest stretch reached   sqrt(2)^k     miss      starts reaching it   where starts end up")
    for n, T in tables(128):
        if n < 8: continue
        k = max(0, int(np.log2(n)) - 3); R = [climb(T, n, 3000 if n < 128 else 1200) for _ in range({8: 40, 16: 200, 32: 200, 64: 120, 128: 40}[n])]
        c = np.array([r[0] for r in R]); best = R[int(np.argmax(c))]
        print("%5d   %23.9f   %9.6f   %+.0e   %5d of %-5d   %s" % (n, c.max(), 2 ** (k / 2), c.max() - 2 ** (k / 2), (c > c.max() - 1e-6).sum(), len(c), dict(sorted(Counter(np.round(c, 3).tolist()).items(), reverse=True)[:6])), flush=True)

    print("After the run (no mark): where the full stretch is reached, how is x split between a whole and its doubled half?")
    for n, T in tables(64):
        if n < 16: continue
        X = np.array([climb(T, n, 3000)[1:] for _ in range(60)]); h = (X[:, :, :n // 2] ** 2).sum(2)
        print("   %2d parts: share of x and y in the first half: %.4f to %.4f (0.5 = the equal blend, 1/sqrt(2) each)" % (n, h.min(), h.max()))
    for n, T in tables(16): pass
    print("   16 parts, x fixed as a blend cos(t) a + sin(t) b l of plain directions a, b at right angles: largest stretch")
    a, b = np.eye(16)[1], np.eye(16)[10]
    for t in (0, 15, 30, 45, 60, 90):
        x = np.cos(np.radians(t)) * a + np.sin(np.radians(t)) * b; m = np.linalg.svd(np.tensordot(x, T, (0, 0)), compute_uv=False)
        print("     t = %2d: largest %.4f, smallest %.4f, sqrt(1 + sin 2t) = %.4f" % (t, m[0], m[-1], np.sqrt(1 + np.sin(np.radians(2 * t)))))


if __name__ == "__main__":
    main()
