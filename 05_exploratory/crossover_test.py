#!/usr/bin/env python3
"""
crossover_test.py -- EXPLORATORY, not part of the model. The owner's idea (2026-12-31): put in enough
crossover and distinctions have to take place, "like compressing until something has to emerge".

ADDED BY HAND: a state settles where combining it with every other state keeps sizes.
  cost(x) = mean over all y of (|x y|^2 - 1)^2 = 0 exactly when x combines cleanly with everything.
Everything starts even: random states, no direction preferred.

MARKS, WRITTEN BEFORE RUNNING
  M1  distinctions emerge:  settled states carry labels that random ones do not, at 16 and not at 8.
  M2  colour emerges:       the turns that keep the settled set contain su(3) but no more than su(3) in the 7.
  M3  a weak pair emerges:  they contain an su(2) acting between the two 8s.
  M4  it chooses:           from many even starts the settled states share one common direction.
Expected: M1 yes; M2, M3, M4 no.
usage: python3 crossover_test.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import itertools
import numpy as np
from triad_chain_checks import table, mul

rng = np.random.default_rng(1)


def settle(T, x, steps=4000):
    """Lower cost(x) = |L^T L - 1|^2, L = left multiplication by x, on unit states."""
    n = len(x); lr = .02
    def cg(x):
        L = np.tensordot(x, T, (0, 0)); D = L @ L.T - np.eye(n)          # rows y, |x y|^2 = |y L|^2
        return (D * D).sum() / n, 4 * np.tensordot(T, D @ L, ((1, 2), (0, 1))) / n
    c, g = cg(x)
    for _ in range(steps):
        g -= (g @ x) * x; y = x - lr * g; y /= np.linalg.norm(y); cy, gy = cg(y)
        if cy <= c: x, c, g = y, cy, gy; lr *= 1.15
        else: lr *= .4
        if c < 1e-22 or lr < 1e-14: break
    return x, c


def labels(x):
    """Imaginary parts of the 8s as a table (which 8) x (which of 7): singular values."""
    s = np.linalg.svd(x.reshape(-1, 8)[:, 1:], compute_uv=False)
    return s


def keepers(X, normals):
    """dim and basis of antisymmetric M with M x tangent to the settled set at every sampled x."""
    n = X.shape[1]; idx = list(itertools.combinations(range(n), 2)); rows = []
    for x, N in zip(X, normals):
        rows.append(np.array([N[:, i] * x[j] - N[:, j] * x[i] for i, j in idx]).T)
    A = np.vstack(rows); w, V = np.linalg.eigh(A.T @ A); B = V[:, w < 1e-7 * w[-1]].T; out = []
    for v in B:
        M = np.zeros((n, n))
        for c, (i, j) in zip(v, idx): M[i, j], M[j, i] = c, -c
        out.append(M)
    return out


def normal(T, x):
    """Directions that raise the cost at a settled x (rows): the settled set's normal space."""
    n = len(x); L = np.tensordot(x, T, (0, 0))
    G = np.array([(lambda K: (K @ L.T + L @ K.T - 2 * x[i] * np.eye(n)).ravel())(T[i]) for i in range(n)])
    w, V = np.linalg.eigh(G @ G.T)
    return V[:, w > 1e-6].T


def main():
    for n in (8, 16, 32):
        T = table(n); st = [settle(T, (lambda v: v / np.linalg.norm(v))(rng.normal(size=n))) for _ in range(40)]
        c0 = np.mean([settle(T, (lambda v: v / np.linalg.norm(v))(rng.normal(size=n)), 0)[1] for _ in range(40)])
        X = np.array([x for x, c in st if c < 1e-14]); print("%d parts: cost before %.3f, settled to 0: %d of 40" % (n, c0, len(X)))
        if n == 8 or not len(X): continue
        s = np.array([labels(x) for x in X]); print("   which-8 x which-of-7 table, sizes (largest, second, ...) at worst:", np.round(s[:, 0].min(), 3), np.round(s[:, 1:].max(0), 9))
        r = np.array([labels((lambda v: v / np.linalg.norm(v))(rng.normal(size=n))) for _ in range(40)]); print("   the same for unsettled states, typical:", np.round(np.median(r, 0), 3))
        N = [normal(T, x) for x in X]; print("   directions still free at a settled state:", sorted({n - len(k) for k in N}), "of", n)
        B = keepers(X, N); print("   turns that keep the settled set: dim", len(B))
        im = [8 * h + k for h in range(n // 8) for k in range(1, 8)]
        S7 = [np.einsum("hihj->ij", M[np.ix_(im, im)].reshape(n // 8, 7, n // 8, 7)) * 8 / n for M in B]
        S2 = [np.einsum("hiki->hk", M[np.ix_(im, im)].reshape(n // 8, 7, n // 8, 7)) / 7 for M in B]
        split = max(np.abs(M[np.ix_(im, im)] - np.kron(np.eye(n // 8), a) - np.kron(b, np.eye(7))).max() for M, a, b in zip(B, S7, S2))
        rk = lambda Z: np.linalg.matrix_rank(np.array([z.ravel() for z in Z]), tol=1e-6)
        print("   on the 7s x copies each is (turn of the 7) + (turn of the copies), miss %.0e: dims %d and %d" % (split, rk(S7), rk(S2)))
        u = np.array([np.linalg.svd(x.reshape(-1, 8)[:, 1:])[2][0] for x in X]); m = np.linalg.eigvalsh(u.T @ u / len(u))[-1]
        print("   do different starts share one direction of the 7? strongest share %.2f (1 = yes, %.2f = none)" % (m, 1 / 7))


if __name__ == "__main__":
    main()
