#!/usr/bin/env python3
"""
two_meets_three.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "It might need the square of 2 equals the square of 3".
4 is not 9. Checked instead: 2^3 = 3^2 - 1. Eight by doubling three times; eight as the 3 x 3 tables with the plain part taken out.
  A  the tables with Okubo's product (known, 1978):   x*y = m xy + m' yx - tr(xy)/3,   m = 1/2 + i/(2 sqrt3)
  B  the chain's numbers at 8 parts, used with the inversion and a three-step clock t of the whole (known, Petersson):   x*y = t(x') t(t(y'))
usage: python3 two_meets_three.py        No marks were written: known algebra, checked.
"""
import numpy as np
from triad_chain_checks import conj, mul, table


def okubo():
    M = []
    for i in range(3):
        for j in range(i): a = np.zeros((3, 3), complex); a[i, j] = a[j, i] = 1; M.append(a); a = np.zeros((3, 3), complex); a[i, j] = 1j; a[j, i] = -1j; M.append(a)
    M += [np.diag([1, -1, 0]).astype(complex), np.diag([1, 1, -2]).astype(complex) / np.sqrt(3)]; M = np.array(M) * np.sqrt(3); m = .5 + .5j / np.sqrt(3); T = np.zeros((8, 8, 8))
    for i, x in enumerate(M):
        for j, y in enumerate(M): z = m * x @ y + m.conjugate() * y @ x - np.trace(x @ y) / 3 * np.eye(3); T[i, j] = [(np.trace(z @ w) / 6).real for w in M]
    return T


def clock():
    """A third of a turn by the key 7, on the six keys other than 7."""
    t = np.eye(8); a = 2 * np.pi / 3; E = np.eye(8)
    for k in range(1, 7): t[:, k] = np.cos(a) * E[k] + np.sin(a) * mul(E[7], E[k])
    return t


def clock3():
    """The other kind: keys 1, 2, 3 (one whole three) held still; the other four turned a third of a turn by key 1."""
    t = np.eye(8); a = 2 * np.pi / 3; E = np.eye(4)
    for k in range(4): t[4:, 4 + k] = np.cos(a) * E[k] + np.sin(a) * mul(E[1], E[k])
    return t


def worst(T): r = np.random.default_rng(0); x, y = r.normal(size=(2, 2000, 8)); z = np.einsum("ai,ijk,aj->ak", x, T, y); return np.abs(np.linalg.norm(z, axis=1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1) - 1).max()


def moves(T, also=None):
    """How many independent ways the whole can be turned without changing the product (and, if given, keeping `also`)."""
    I = np.eye(8); A = np.einsum("ijm,lk->ijlkm", T, I).transpose(0, 1, 2, 4, 3) * 0; R = np.zeros((8, 8, 8, 8, 8))
    R += np.einsum("ijm,lk->ijlkm", T, I) - np.einsum("mjl,ik->ijlmk", T, I) - np.einsum("iml,jk->ijlmk", T, I); R = R.reshape(512, 64)
    if also is not None: R = np.r_[R, (np.einsum("lk,ma->lakm", I, also) - np.einsum("lk,ma->lakm", also, I)).reshape(64, 64)]
    return 64 - np.linalg.matrix_rank(R, tol=1e-8)


def main():
    O = table(8); E = np.eye(8); C = np.diag([1] + [-1] * 7); A = okubo()
    for nm, T in (("doubling, plain", O), ("A: 3 x 3 tables", A)): print("%-34s sizes multiply exactly, worst miss %.0e;  independent turnings that keep it: %d" % (nm, worst(T), moves(T)))
    for nm, t in (("clock holding one key", clock()), ("clock holding a whole three", clock3())):
        auto = max(np.abs(t @ mul(E[i], E[j]) - mul(t[:, i], t[:, j])).max() for i in range(8) for j in range(8)); B = np.einsum("ijk,ia,jb->abk", O, t @ C, t @ t @ C)
        print("%s: three steps bring all back %s; keeps every product %s; holds still %d of 7;  turnings of the doubling numbers that keep it: %d" % (nm, np.allclose(t @ t @ t, E), auto < 1e-12, 7 - np.linalg.matrix_rank(t - E, tol=1e-9), moves(O, t)))
        print("   B: doubling + inversion + this clock: sizes multiply, worst miss %.0e;  independent turnings that keep it: %d" % (worst(B), moves(B)))


if __name__ == "__main__":
    main()
