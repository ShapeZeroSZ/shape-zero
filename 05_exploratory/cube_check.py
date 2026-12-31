#!/usr/bin/env python3
"""
cube_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): the cube is significant, and its cornerstone is 0.
  A  the doubling chain as line, square, cube: is part i times part j always part (i xor j), up to a sign?
  B  what is the 0 corner in it, and what are the other seven?
  C  the other cube: three alike members, each empty or full (triad_chain_checks.py, charges), by height above the 0 corner
usage: python3 cube_check.py [picture.png]        No marks were written: these identify known structure.
"""
import itertools
import sys
import numpy as np
from triad_chain_checks import conj, mul, table, unit

KIND = {0: ("0", "neutrino"), 1: ("1/3", "anti-down quark"), 2: ("2/3", "up quark"), 3: ("1", "positron")}


def main():
    print("A. parts  shape          corners   part i x part j = +- part (i xor j)   inversion undoes")
    for n, name in ((1, "point"), (2, "line"), (4, "square"), (8, "cube"), (16, "4-dim. cube")):
        T = table(n); ok = all(np.flatnonzero(T[i, j]).tolist() == [i ^ j] for i in range(n) for j in range(n))
        und = max(np.linalg.norm(mul(conj(x), mul(x, y)) - y) for x, y in ((unit(n), unit(n)) for _ in range(100)))
        print("   %5d  %-13s  %5d   %-35s   %s" % (n, name, n, ok, "yes" if und < 1e-9 else "no, off by up to %.1f" % und))
    T = table(8); print("B. corner 000 changes nothing: 0 x i = i for all:", all(np.array_equal(T[0, i], np.eye(8)[i]) and np.array_equal(T[i, 0], np.eye(8)[i]) for i in range(8)))
    L = [t for t in itertools.combinations(range(1, 8), 3) if t[0] ^ t[1] ^ t[2] == 0]
    print("   the other seven corners form", len(L), "triads, each adding to corner 000; each corner is in", {sum(c in t for t in L) for c in range(1, 8)}, "of them")
    print("   in every triad, two multiplied give the third, up to sign:", all(abs(T[a, b, c]) == 1 for a, b, c in L))
    print("C. three alike members, empty or full; height above 000 along the diagonal, in units of sqrt(3)/3")
    for h in range(4):
        c = [p for p in itertools.product((0, 1), repeat=3) if sum(p) == h]; print("   height %d: %d corner(s), charge %s, %s" % (h, len(c), *KIND[h]))
    print("   any reshuffling of the three members moves corners only within a height; 000 and 111 never move:",
          all(sum(np.array(p)[list(s)]) == sum(p) for p in itertools.product((0, 1), repeat=3) for s in itertools.permutations(range(3))))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, green, gold = "#2b5c8a", "#b5482f", "#4a7c4e", "#c98a1b"; fig = plt.figure(figsize=(13, 8.6)); V = list(itertools.product((0, 1), repeat=3))
    P = lambda p: np.array([p[0] + .42 * p[1], p[2] + .3 * p[1]])                             # a plain slanted drawing of a cube
    def edges(ax, proj, lw=1.2, c="gray"):
        for p in V:
            for k in range(3):
                if p[k] == 0: q = list(p); q[k] = 1; ax.plot(*zip(proj(p), proj(q)), color=c, lw=lw, zorder=1)
    def blank(pos, t, l, b):
        ax = fig.add_subplot(*pos); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t, fontsize=12); ax.set_xlim(*l); ax.set_ylim(*b); return ax
    dot = lambda ax, q, s, first=False: (ax.plot(*q, "o", ms=20, color="black" if first else blue, zorder=3), ax.text(*q, s, color="white", ha="center", va="center", fontsize=11, zorder=4))
    ax = blank((2, 4, 1), "2 parts: a line", (-.5, 1.7), (-.4, 1.6)); ax.plot([0, 1], [0, 0], color="gray", lw=1.2); dot(ax, (0, 0), "0", True); dot(ax, (1, 0), "1")
    ax = blank((2, 4, 2), "4 parts: a square", (-.5, 1.7), (-.4, 1.6)); ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="gray", lw=1.2)
    for i in range(4): dot(ax, (i & 1, i >> 1), str(i), i == 0)
    ax = blank((2, 2, 2), "8 parts: the cube. Everything can still be undone.\nThe black corner, 0, leaves all the others unchanged.", (-.9, 2.3), (-.25, 1.5)); edges(ax, P)
    for p in V: i = p[0] + 2 * p[1] + 4 * p[2]; dot(ax, P(p), str(i), i == 0)
    u = np.ones(3) / np.sqrt(3); e1 = np.array([1, -1, 0]) / np.sqrt(2); e2 = np.cross(u, e1); col = ("black", blue, red, gold)
    S = lambda p: np.array([np.dot(p, e1) * 1.25 + .22 * np.dot(p, e2), sum(p) * .62])           # standing on its 0 corner
    ax = blank((2, 2, 3), "Three alike, empty or full: the cube on its 0 corner.\nHeight is the charge.", (-1.5, 3.1), (-.3, 2.2)); edges(ax, S)
    for p in V: ax.plot(*S(p), "o", ms=17, color=col[sum(p)], zorder=3)
    for h in range(4): ax.text(1.45, h * .62, "charge %s: %s%s" % (KIND[h][0], KIND[h][1], ", 3 colors" if h in (1, 2) else ""), va="center", fontsize=11.5, color=col[h] if h != 3 else "#8a5e10")
    D = lambda p: np.array([np.dot(p, e1), np.dot(p, e2)]) * 1.2
    ax = blank((2, 2, 4), "The same cube from straight above:\nthe three are alike, 0 is under the center", (-2.2, 2.2), (-1.25, 1.25)); edges(ax, D)
    for p in sorted(V, key=sum): ax.plot(*D(p), "o", ms=30 if sum(p) == 0 else 15, color=col[sum(p)], zorder=3 + sum(p))
    fig.tight_layout(); fig.savefig(fn, dpi=120)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
