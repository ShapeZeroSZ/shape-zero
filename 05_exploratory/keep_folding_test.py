#!/usr/bin/env python3
"""
keep_folding_test.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "keep going, keep folding".
crossover_test.py carried on to 64 and 128 parts, same settling (added by hand), even random starts.

MARKS, WRITTEN BEFORE RUNNING
  K1  new kinds of distinction appear with further folds (more than "which of 7" and "which copy").
  K2  a weak pair appears: turns of the copies that do not commute with each other (any su(2)).
  K3  the 7 narrows by itself: fewer than its 21 turns are kept (colour would be 8).
  K4  something cannot settle: starts left with a cost above zero, i.e. folding forces a leftover.
Expected: K1 no, K2 no, K3 no, K4 no. (The known smooth symmetries stop growing at 8 parts.)
Two repairs after the first run, before anything was recorded: a cut-off that failed at 16 parts, and states too
close to the circle to constrain the turns (they gave a false "non-commuting" reading at 128). The circle
measure was added after seeing the first run, so it is not a marked result.
usage: python3 keep_folding_test.py [largest size, default 128]
"""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "4")
import itertools
from collections import Counter
import numpy as np
from crossover_test import settle, normal

rng = np.random.default_rng(2)


def tables(top):
    T = np.ones((1, 1, 1)); n = 1
    while n < top:
        s = -np.ones(n); s[0] = 1                        # conjugation
        N = np.zeros((2 * n,) * 3)
        N[:n, :n, :n] = T                                # p r
        N[n:, n:, :n] = -np.einsum("j,jik->ijk", s, T)   # - s* q
        N[:n, n:, n:] = np.einsum("jik->ijk", T)         # s p
        N[n:, :n, n:] = np.einsum("j,ijk->ijk", s, T)    # q r*
        T, n = N, 2 * n
        yield n, T


def copy_turns(X, normals):
    """Turns of the form (turn of the 7) + (turn of the copies) + (turn of the plain parts) that keep the settled set."""
    n = X.shape[1]; m = n // 8; gens = []
    for i, j in itertools.combinations(range(7), 2):
        A = np.zeros((8, 8)); A[i + 1, j + 1], A[j + 1, i + 1] = 1, -1; gens.append(("7", np.kron(np.eye(m), A)))
    I7 = np.diag([0.] + [1] * 7); I1 = np.eye(8) - I7
    for a, b in itertools.combinations(range(m), 2):
        S = np.zeros((m, m)); S[a, b], S[b, a] = 1, -1; gens += [("c", np.kron(S, I7)), ("p", np.kron(S, I1))]
    A = np.vstack([np.array([N @ (M @ x) for _, M in gens]).T for x, N in zip(X, normals)])
    w, V = np.linalg.eigh(A.T @ A); B = V[:, w < 1e-7 * max(w[-1], 1.0)].T
    k7 = [i for i, (t, _) in enumerate(gens) if t == "7"]; kc = [i for i, (t, _) in enumerate(gens) if t == "c"]
    rk = lambda K: np.linalg.matrix_rank(B[:, K], tol=1e-6)
    C = []
    for v in B[:, kc]:
        S = np.zeros((m, m))
        for c, (a, b) in zip(v, itertools.combinations(range(m), 2)): S[a, b], S[b, a] = c, -c
        C.append(S)
    comm = max((np.abs(a @ b - b @ a).max() for a, b in itertools.combinations(C, 2)), default=0)
    return len(B), rk(k7), rk(kc), comm


def main():
    top = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    for n, T in tables(top):
        if n < 16: continue
        m = n // 8; k = {16: 60, 32: 60, 64: 120}.get(n, 150)
        S = [settle(T, (lambda v: v / np.linalg.norm(v))(rng.normal(size=n)), 1500) for _ in range(k)]
        X = np.array([x for x, c in S if c < 1e-13])
        im = X.reshape(-1, m, 8)[:, :, 1:]; share = (im ** 2).sum((1, 2))
        circle = X[:, 0] ** 2 + X[:, n // 2] ** 2                          # start (1) and newest fold (l)
        print("%3d parts: settled %d of %d; share of size left in the 7s: median %.2f; on the circle (start, newest fold): median %.2f, chance level %.2f"
              % (n, len(X), k, np.median(share), np.median(circle), 2 / n), flush=True)
        # states with almost nothing left in the 7s constrain the turns only at rounding level: leave them out, and say how many
        good = [i for i in range(len(X)) if share[i] > .02]
        sv = np.array([np.linalg.svd(z, compute_uv=False) for z in im[good]])
        N = [normal(T, X[i]) for i in good]
        d, a, b, cm = copy_turns(X[good], N)
        print("           %d states with share > 0.02: second 7-direction at most %.0e, directions free %s; kept turns of the 7: %d, of the copies: %d, non-commuting part %.0e"
              % (len(good), sv[:, 1:].max(), dict(Counter(n - len(q) for q in N)), a, b, cm), flush=True)


if __name__ == "__main__":
    main()
