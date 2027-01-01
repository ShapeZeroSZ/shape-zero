#!/usr/bin/env python3
"""
compute_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "this should also work as a computational system with the arrangements now
understood".
A bit is a key struck (1, is) or not struck (0, isn't). Only two moves, both read off products of the chain's own numbers:
    DIFFERENCE   strike the same key for x and for y: is the key left sounding?
    ORDER        strike one key for x and another for y, then the other way round: do the two come out opposite?
Worked out on paper first (difference = exclusive-or; order = and), so this is a check.
usage: python3 compute_check.py        No marks were written: known algebra and logic, checked.
"""
import itertools
import numpy as np
from triad_chain_checks import mul


def key(n, k, on): e = np.zeros(n); e[k if on else 0] = 1; return e


def DIFF(x, y, n=4): return int(abs(mul(key(n, 1, x), key(n, 1, y))[1]) > .5)
def ORDER(x, y, n=4): k = 2 if n > 2 else 1; p, q = key(n, 1, x), key(n, k, y); return int(np.allclose(mul(p, q), -mul(q, p)))


def reach(n):
    """Every yes/no rule of three questions that can be built from the two moves, the questions and a plain 'is'."""
    I = list(itertools.product((0, 1), repeat=3)); D = {(x, y): DIFF(x, y, n) for x in (0, 1) for y in (0, 1)}; O = {(x, y): ORDER(x, y, n) for x in (0, 1) for y in (0, 1)}
    S = {tuple(r[q] for r in I) for q in range(3)} | {(1,) * 8}
    while True:
        new = S | {tuple(M[a, b] for a, b in zip(f, g)) for f in S for g in S for M in (D, O)}
        if new == S: return len(S)
        S = new


def add(a, b, bits):
    out, c = 0, 0
    for i in range(bits + 1): x, y = a >> i & 1, b >> i & 1; d = DIFF(x, y); out |= DIFF(d, c) << i; c = DIFF(ORDER(x, y), ORDER(d, c))
    return out


def main():
    print("x y  difference  order matters")
    for x, y in itertools.product((0, 1), repeat=2): print(x, y, "     ", DIFF(x, y), "          ", ORDER(x, y))
    for n in (2, 4, 8): print("%d parts: rules of three questions that can be built: %d of 256" % (n, reach(n)))
    print("adding, every pair from 0 to 31:", all(add(a, b, 5) == a + b for a in range(32) for b in range(32)))
    def times(a, b):
        t = 0
        for i in range(5): t = add(t, sum(ORDER(a >> j & 1, b >> i & 1) << (i + j) for j in range(5)), 10)
        return t
    rng = np.random.default_rng(0); P = [(31, 31), (6, 7)] + [tuple(int(v) for v in rng.integers(0, 32, 2)) for _ in range(60)]; print("multiplying, %d pairs up to 31 x 31:" % len(P), all(times(a, b) == a * b for a, b in P), "; 6 x 7 =", times(6, 7))


if __name__ == "__main__":
    main()
