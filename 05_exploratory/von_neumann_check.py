#!/usr/bin/env python3
"""
von_neumann_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "it's like von Neumann in a way numbers
and sets are building, it's repeating a 0,1,2 but the construction is also multiplying, dividing, subtracting".

von Neumann's numbers: 0 is empty; each next number is the set of all the ones before it. 1 = {0}, 2 = {0, 1}, 3 = {0, 1, 2}.
  1  open a number up all the way: how often does each earlier number occur inside it? Compare the owner's shares.
  2  the other build, all ways of collecting what is there (the cumulative hierarchy, premise P0 of this repository)
  3  which operations need a pair
usage: python3 von_neumann_check.py        No marks were written: these are counts.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations


def number(n):
    s = frozenset()
    for _ in range(n): s = s | {s}
    return s


@lru_cache(None)
def inside(s):
    """How often each set occurs when s is opened up all the way."""
    c = Counter()
    for m in s: c[m] += 1; c.update(inside(m))
    return c


def main():
    N = [number(i) for i in range(12)]
    print("1. occurrences inside the number n, against the shares after the rounds of the owner's drawing")
    for n in (3, 5, 8):
        occ = [inside(N[n])[N[k]] for k in range(n)]; share = [F(1, 2 ** (n - 1))] + [F(1, 2 ** (n - k)) for k in range(1, n)]
        print("   n = %d: occurs %s   share %s   product %s" % (n, occ, [str(x) for x in share], [str(o * s) for o, s in zip(occ, share)]))
    V = frozenset(); sizes = [0]
    for _ in range(4):
        L = list(V); V = frozenset(frozenset(c) for r in range(len(L) + 1) for c in combinations(L, r)); sizes.append(len(V))
    sizes.append(2 ** sizes[-1]); print("2. all collections of what is there:", sizes, " step to step x", [b // a for a, b in zip(sizes[1:], sizes[2:])])
    print("   the numbers 0, 1, 2, 3 are all among the 16:", all(N[i] in V for i in range(4)))
    print("3. whole numbers: a + b and a x b always give one; 2 - 5 and 2 / 5 do not. As pairs they do:")
    sub = lambda p, q: (p[0] + q[1], p[1] + q[0]); show = lambda p: (p[0] - min(p), p[1] - min(p))
    mul = lambda p, q: (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0])
    print("   2 - 5 as (have, owe):", show(sub((2, 0), (5, 0))), "; 2 / 5 as (parts, of):", (2, 5), "; the turn, as a pair, done twice:", mul((0, 1), (0, 1)), "= the opposite of (1, 0)")


if __name__ == "__main__":
    main()
