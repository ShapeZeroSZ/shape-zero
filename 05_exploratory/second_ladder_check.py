#!/usr/bin/env python3
"""
second_ladder_check.py -- EXPLORATORY, not part of the model. The owner's count (2026-12-31): "32 is two spheres
made up of spheres, then 64 is 4 and 128 is 8 -- has that even made enough to turn sideways and begin the
next dimension?"

A CLEAN TURN here: one that keeps every size exactly, moves every state at right angles to itself, and undoes
into its opposite when done twice (T^2 = -1). Independent clean turns also anticommute. How many fit in n parts?
Built explicitly below. That no more fit is the known theorem (Radon 1922, Hurwitz 1923; for turns that need not be
linear, Adams 1962). No marks were written: this checks a count, not a guess.
usage: python3 second_ladder_check.py
"""
import numpy as np
from triad_chain_checks import table

S, D, E = np.array([[0, 1.], [1, 0]]), np.diag([1., -1]), np.array([[0, -1.], [1, 0]])


def first(m):
    """1, 2, 4, 8 parts: left multiplication by the units, m - 1 clean turns."""
    T = table(m)
    return [T[i].T for i in range(1, m)]


def build(n):
    """Clean turns on n parts. 16 parts carry 8 turns and one switch that every one of them reverses."""
    if n <= 8:
        return first(n)
    inner = [np.kron(L, S) for L in first(8)] + [np.kron(np.eye(8), E)]
    switch = np.kron(np.eye(8), D); outer = build(n // 16)
    return [np.kron(np.eye(n // 16), g) for g in inner] + [np.kron(o, switch) for o in outer]


def radon_hurwitz(n):
    a = 0
    while n % 2 == 0: n //= 2; a += 1
    return 8 * (a // 4) + 2 ** (a % 4) - 1


def main():
    print("parts   = 16s   clean turns built   most possible (theorem)   from the 16s below + new ones   exact")
    n = 1
    while n <= 1024:
        G = build(n); I = np.eye(n)
        ok = all(np.array_equal(a @ a, -I) and np.array_equal(a.T, -a) for a in G) and all(
            np.array_equal(a @ b, -(b @ a)) for i, a in enumerate(G) for b in G[:i])
        full = 8 * (int(np.log2(n)) // 4)
        print("%5d  %5s  %12d  %18d  %22s  %18s" % (n, n // 16 if n >= 16 else "-", len(G), radon_hurwitz(n), "%d + %d" % (full, len(G) - full), ok))
        n *= 2


if __name__ == "__main__":
    main()
