#!/usr/bin/env python3
"""
missing_steps_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "I might be skipping doubling ...
or maybe not doing enough."
  A  how many independent ways to move does each version of a round reach, against all there are?
     drawn:        second sphere = exact opposite of the first, outer line fixed at 0-1
     + outer turn: the same, and the new 0-1 line of spheres may itself be turned any way
     + own turns:  the second sphere also turns on its own
  B  is the opposite of a state always wholly distinct from it?  opposite = every yes/no flipped, turns reversed
usage: python3 missing_steps_check.py        No marks were written: these are counts.
"""
import numpy as np

rng = np.random.default_rng(0)
Y = np.array([[0, 1], [-1, 0]], complex)


def opposite(p):
    k = int(np.log2(len(p))); q = p.conj().reshape((2,) * k)
    for i in range(k): q = np.moveaxis(np.tensordot(Y, q, (1, i)), 0, i)
    return q.reshape(-1)


def state(k, take, mode):
    if k == 0: return np.ones(1, complex)
    a, b = take(), take(); p = state(k - 1, take, mode)
    q = state(k - 1, take, mode) if mode == "own" else opposite(p)
    if k == 1: q = p
    s = np.concatenate([np.cos(a) * p, np.exp(1j * b) * np.sin(a) * q])
    if mode == "outer" and k > 1:
        c, d = take(), take(); U = np.array([[np.cos(c), -np.exp(-1j * d) * np.sin(c)], [np.exp(1j * d) * np.sin(c), np.cos(c)]])
        s = (U @ s.reshape(2, -1)).reshape(-1)
    return s


def freedom(k, mode):
    n = [0]
    def count(): n[0] += 1; return .3
    state(k, count, mode); x = rng.uniform(.3, 1.2, n[0])
    f = lambda x: state(k, iter(x).__next__, mode); s = f(x); C = []
    for i in range(len(x)):
        e = np.zeros(len(x)); e[i] = 1e-5; d = (f(x + e) - f(x - e)) / 2e-5; d -= s * np.vdot(s, d); C.append(np.concatenate([d.real, d.imag]))
    return np.linalg.matrix_rank(np.array(C), tol=1e-6)


def main():
    print("A. independent ways to move\n   round    drawn   + outer turn   + own turns   all there are")
    for k in range(1, 6):
        print("   %5d %8d %14d %13d %15d" % (k, freedom(k, "drawn"), freedom(k, "outer"), freedom(k, "own"), 2 ** (k + 1) - 2))
    print("B. overlap of a state with its opposite, 2000 random states (0 = wholly distinct)")
    for k in range(1, 7):
        v = []
        for _ in range(2000):
            p = rng.normal(size=2 ** k) + 1j * rng.normal(size=2 ** k); p /= np.linalg.norm(p); v.append(abs(np.vdot(p, opposite(p))))
        s = 1 if np.allclose(opposite(opposite(p)), p) else -1
        print("   after round %d: largest %.3f, typical %.3f; opposite of the opposite = %+d x itself" % (k, max(v), np.median(v), s))


if __name__ == "__main__":
    main()
