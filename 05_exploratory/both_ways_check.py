#!/usr/bin/env python3
"""
both_ways_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "It does supply both because at any time you can play the piano in the
opposite direction, any and all of the keys are available."
  1  does playing two keys in the other order give the opposite?   2  is the whole piano played backwards still the same piano?
  3  8 parts, 7 clocks, each may run either way: 2^7 = 128 settings. Which keep the clock in every combination, and do they differ only by reversed keys?
usage: python3 both_ways_check.py        No marks were written: known algebra, counted.
"""
import itertools
import numpy as np
from triad_chain_checks import table

LINES = [(i, j, i ^ j) for i in range(1, 8) for j in range(i + 1, 8) if (i ^ j) > j]


def build(way):
    T = np.zeros((8, 8, 8)); T[0] = np.eye(8); T[:, 0] = np.eye(8)
    for i in range(1, 8): T[i, i] = 0; T[i, i, 0] = -1
    for (a, b, c), w in zip(LINES, way):
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)): T[p, q, r] = w; T[q, p, r] = -w
    return T


def main():
    for n in (4, 8, 16, 32):
        T = table(n); a = all(np.array_equal(T[i, j], -T[j, i]) for i in range(1, n) for j in range(1, n) if i != j); s = np.r_[1, -np.ones(n - 1)]
        print("%2d parts: other order gives the opposite: %s;  every key reversed = whole piano played backwards: %s" % (n, a, np.array_equal(T * s[:, None, None] * s[None, :, None] * s, T.transpose(1, 0, 2))))
    rng = np.random.default_rng(2); X, Y = rng.normal(size=(2, 40, 8)); X[:, 0] = 0; X /= np.linalg.norm(X, axis=1)[:, None]; Y[:, 0] = 0; Y -= (X * Y).sum(1)[:, None] * X; Y /= np.linalg.norm(Y, axis=1)[:, None]
    good = set()
    for way in itertools.product((1, -1), repeat=7):
        P = lambda x, y, T=build(way): np.einsum("ai,ijk,aj->ak", x, T, y); Z = P(X, Y)
        if np.allclose(P(Y, Z), X) and np.allclose(P(Z, X), Y): good.add(way)
    w0 = min(good); rev = {tuple(w * f[a - 1] * f[b - 1] * f[c - 1] for w, (a, b, c) in zip(w0, LINES)) for f in itertools.product((1, -1), repeat=7)}
    print("settings of the seven clocks: 128;  keep the clock in every combination: %d;  reached from any one of them by reversing keys: %d;  the same ones: %s" % (len(good), len(rev), rev == good))
    print("each of them run fully backwards is also among them:", all(tuple(-x for x in w) in good for w in good))


if __name__ == "__main__":
    main()
