#!/usr/bin/env python3
"""
overlap_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "the first three is 1, the second three is 2, and they overlap in every and all
directions".
Threes: the three-step clocks of clock_check.py, {i, j, difference of i and j}. Reading (this side's): can a three be treated as a one?
usage: python3 overlap_check.py [picture.png]        No marks were written: known algebra (the Fano plane), counted.
"""
import itertools
import sys
import numpy as np


def threes(n): return [(i, j, i ^ j) for i in range(1, n) for j in range(i + 1, n) if (i ^ j) > j]


def main():
    print("parts  keys  threes  threes through each key  pairs of threes that overlap")
    for n in (4, 8, 16, 32):
        L = threes(n); P = list(itertools.combinations(L, 2)); k = sum(1 for a, b in P if set(a) & set(b)); print("%4d %6d %6d %15d %20d of %d" % (n, n - 1, len(L), sum(1 in t for t in L), k, len(P)))
    L = threes(8); M = {frozenset(t): i for i, t in enumerate(L)}; through = {k: frozenset(i for i, t in enumerate(L) if k in t) for k in range(1, 8)}
    pairs = all(sum({a, b} <= s for s in through.values()) == 1 for a, b in itertools.combinations(range(7), 2))
    print("8 parts: take the seven threes as ones, and the keys as what joins them: each pair of threes lies in exactly one set of three threes:", pairs)
    got = {1, 2, 4}
    while True:
        new = got | {a ^ b for a in got for b in got if a != b}
        if new == got: break
        got = new
    print("from the doubled notes 1, 2, 4 alone, by taking differences:", sorted(got))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 6)); r = lambda d, q=1.: np.array([q * np.cos(np.radians(d)), q * np.sin(np.radians(d))])
    P = {1: r(90), 2: r(210), 4: r(330)}; P[3] = (P[1] + P[2]) / 2; P[5] = (P[1] + P[4]) / 2; P[6] = (P[2] + P[4]) / 2; P[7] = np.zeros(2)
    col = ["#2b5c8a", "#b5482f", "#c98a1b", "#4a7c4e", "#7a5a9a", "#2a8c8c", "#8a5a3a"]; t = np.linspace(0, 2 * np.pi, 300)
    for c, (a, b, d) in zip(col, threes(8)):
        Q = np.array([P[a], P[b], P[d]])
        if abs(np.linalg.det(np.c_[Q, np.ones(3)])) < 1e-9: i, j = max(itertools.combinations(range(3), 2), key=lambda q: np.linalg.norm(Q[q[0]] - Q[q[1]])); ax.plot(*Q[[i, j]].T, color=c, lw=4, zorder=1)
        else: ax.plot(.5 * np.cos(t), .5 * np.sin(t), color=c, lw=4, zorder=1)
    for k, p in P.items(): ax.plot(*p, "o", ms=34, color="black" if k in (1, 2, 4) else "white", mec="black", mew=2, zorder=3); ax.text(*p, str(k), ha="center", va="center", fontsize=17, color="white" if k in (1, 2, 4) else "black", zorder=4)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_ylim(-.72, 1.15); ax.set_title("Seven threes (one color each).\nAny two of them overlap in exactly one key.", fontsize=13); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
