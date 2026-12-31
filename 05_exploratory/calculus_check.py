#!/usr/bin/env python3
"""
calculus_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "Maybe as calculus". His earlier words, taken
literally: the square root of 2 applied over and over; always missing the 2 and having to keep adding it; doubling the lines until
the circle is full.
  1  a = 0, then again and again a -> sqrt(2 + a)
  2  the cross's four ends joined up, then doubled: 4, 8, 16, ... corners in a circle of radius 1
  3  adding up slices: line, circle, sphere
  4  the turn as a rate of change
usage: python3 calculus_check.py [picture.png]        No marks were written. All known: Viete 1593, Archimedes.
"""
import sys
from decimal import Decimal, getcontext
import numpy as np

getcontext().prec = 60
R = lambda x: Decimal(x).sqrt()


def main():
    a = Decimal(0); print("1, 2.  corners   a (missing the 2)      still missing 2 - a      one side sqrt(2 - a)   half the way round")
    for k in range(1, 31):
        n = 2 ** (k + 1); side = R(2 - a); half = side * n / 2
        if k <= 7 or k in (15, 30): print("  %12d   %.14f   %.14f   %.14f   %.14f" % (n, a, 2 - a, side, half))
        a = R(2 + a)
    print("       pi = %.14f" % np.pi)
    n = 200000; r = (np.arange(n) + .5) / n; x = 2 * r - 1
    print("3. circle from rings: %.6f (pi)   ball from circles: %.6f (4 pi / 3 = %.6f)   ball from skins: %.6f" % ((2 * np.pi * r).sum() / n, (np.pi * (1 - x ** 2)).sum() * 2 / n, 4 * np.pi / 3, (4 * np.pi * r ** 2).sum() / n))
    z, m = 1 + 0j, 100000
    for _ in range(m): h = .5 * np.pi / m; z = z + h * 1j * (z + h / 2 * 1j * z)
    print("4. 'change at right angles to yourself' (dz/dt = i z) from 1, for a quarter turn: %.6f%+.6fi, size %.9f" % (z.real, z.imag, abs(z)))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, gold = "#2b5c8a", "#b5482f", "#c98a1b"; fig = plt.figure(figsize=(13, 8)); t = np.linspace(0, 2 * np.pi, 300); a = 0.; out = []
    for k in range(1, 9): out.append((2 ** (k + 1), a, np.sqrt(2 - a) * 2 ** k)); a = np.sqrt(2 + a)
    for i, (n, a, h) in enumerate(out[:4], 1):
        ax = fig.add_subplot(2, 4, i); ax.set_aspect("equal"); ax.axis("off"); ax.plot(np.cos(t), np.sin(t), color="lightgray", lw=1.5); p = np.arange(n + 1) * 2 * np.pi / n
        for q in p[:-1]: ax.plot([0, np.cos(q)], [0, np.sin(q)], color=blue, lw=.8)
        ax.plot(np.cos(p), np.sin(p), color=gold, lw=2.2); ax.set_title("%s\nhalf way round: %.4f" % (("The cross: 4 ends", "Doubled: 8", "Doubled: 16", "Doubled: 32")[i - 1], h), fontsize=11)
    ax = fig.add_subplot(2, 2, 3); K = np.arange(1, 9); ax.plot(K, [o[1] for o in out], "o-", color=blue, label="√(2 + √(2 + ...)): always short of 2"); ax.axhline(2, color=blue, ls=":", lw=1)
    ax.plot(K, [o[2] for o in out], "s-", color=gold, label="half way round, built from what is missing"); ax.axhline(np.pi, color=gold, ls=":", lw=1); ax.text(8.1, np.pi - .04, "π", color=gold, fontsize=15); ax.text(8.1, 1.96, "2", color=blue, fontsize=13)
    ax.set_xticks(K, [str(o[0]) for o in out]); ax.set_xlabel("ends"); ax.set_ylim(-.1, 3.5); ax.legend(frameon=False, loc="center right", fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    ax = fig.add_subplot(2, 2, 4); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("Change always at right angles to where you are:\nthat alone draws the circle", fontsize=11); ax.plot(np.cos(t), np.sin(t), color="lightgray", lw=1.5)
    for q in np.arange(12) * np.pi / 6:
        c, s = np.cos(q), np.sin(q); ax.plot([0, c], [0, s], color=blue, lw=.8); ax.annotate("", (c - .42 * s, s + .42 * c), (c, s), arrowprops=dict(arrowstyle="-|>", color=red, lw=1.6))
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.25, 1.25); fig.tight_layout(); fig.savefig(fn, dpi=120)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
