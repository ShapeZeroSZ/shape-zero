#!/usr/bin/env python3
"""
clock_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "all we need is something like the DNA of the world that keeps a three step
clock in every combination. And maybe it's like a piano ... not every set of keys makes a song."
Reading (this side's): the keys are the directions other than 1. Two things x, y at right angles keep a three-step clock if, with z = xy,
    xy = z,  yz = x,  zx = y     (all of size 1).
Chords: single keys, and two keys struck together, (e_i +- e_j)/sqrt2.
usage: python3 clock_check.py        No marks were written: a count.
"""
import itertools
import numpy as np
from triad_chain_checks import table


def main():
    rng = np.random.default_rng(5)
    for n in (4, 8, 16, 32):
        T = table(n).astype(np.float32); E = np.eye(n, dtype=np.float32); P = lambda x, y: np.einsum("ai,ijk,aj->ak", x, T, y, optimize=True)
        def clock(x, y):
            z = P(x, y); return (np.abs(P(y, z) - x).max(1) < 1e-4) & (np.abs(P(z, x) - y).max(1) < 1e-4), np.linalg.norm(z, axis=1)
        a, b = np.array(list(itertools.combinations(range(1, n), 2))).T; ok, _ = clock(E[a], E[b])
        C = np.array([(E[i] + s * E[j]) / np.sqrt(2) for i, j in itertools.combinations(range(1, n), 2) for s in (1, -1)]); G = np.abs(C @ C.T) < 1e-6; I, J = np.nonzero(np.triu(G, 1)); k = m = 0; sizes = {}
        for q in range(0, len(I), 20000):
            o, sz = clock(C[I[q:q + 20000]], C[J[q:q + 20000]]); k += o.sum(); u, c = np.unique(sz.round(3), return_counts=True)
            for v, w in zip(u, c): sizes[float(v)] = sizes.get(float(v), 0) + int(w)
        x = rng.normal(size=(2000, n)).astype(np.float32); x[:, 0] = 0; x /= np.linalg.norm(x, axis=1)[:, None]; y = rng.normal(size=(2000, n)).astype(np.float32); y[:, 0] = 0; y -= (x * y).sum(1)[:, None] * x; y /= np.linalg.norm(y, axis=1)[:, None]
        print("%2d parts, %2d keys: single keys %d of %d pairs keep the clock; two-key chords %d of %d (%.1f%%); any mixture, drawn at random: %.1f%%" % (n, n - 1, ok.sum(), len(ok), k, len(I), 100 * k / len(I), 100 * clock(x, y)[0].mean()))
        print("          size of the third, for two-key chords:", {v: sizes[v] for v in sorted(sizes)})


if __name__ == "__main__":
    main()
