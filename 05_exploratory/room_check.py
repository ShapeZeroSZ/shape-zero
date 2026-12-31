#!/usr/bin/env python3
"""
room_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "It's just a repeated square root of two but I guess it's
calculus or geometry because it's doubling uses up available space, not just doing numbers, it's both".
Worked out on paper before running, so this is a check, not a blind test. All known (lattice packings; Conway and Sloane).

Take the ends of the cross, one unit out along each direction. Any two not opposite are sqrt(2) apart. Let that step repeat: all points
reached by steps from cross-end to cross-end (the checkerboard points). Put equal balls there, touching: sqrt(2) between middles.
  1  how much room is in the deepest gap, against the sqrt(2) a whole second copy needs?
  2  where the copy fits, does it fill every gap? how full is space before and after?
  3  the largest stretch of root_two_check.py against the diagonal of the cube
  4  the drawing and the equation, compared by ways to move
usage: python3 room_check.py [picture.png]
"""
import itertools
import sys
from math import gamma, pi, sqrt
import numpy as np

rng = np.random.default_rng(0)


def nearest_checker(x):
    """Nearest point whose whole coordinates add to an even number."""
    r = np.round(x); odd = (r.sum(1) % 2).astype(bool); d = x - r; k = np.argmax(np.abs(d), axis=1); i = np.arange(len(x))
    r[i[odd], k[odd]] += np.where(d[i[odd], k[odd]] >= 0, 1, -1); return r


def deepest(n, copy, tries=4000, steps=400):
    """Largest distance to the nearest ball middle, by moving points away from what is nearest."""
    x = rng.uniform(0, 2, (tries, n)); h = np.full(n, .5)
    def near(x):
        p = nearest_checker(x)
        if copy: q = nearest_checker(x - h) + h; c = ((x - q) ** 2).sum(1) < ((x - p) ** 2).sum(1); p = np.where(c[:, None], q, p)
        return p, np.linalg.norm(x - p, axis=1)
    best = 0
    for s in np.geomspace(.2, 1e-4, steps): p, d = near(x); best = max(best, d.max()); x = x + s * (x - p) / np.maximum(d, 1e-9)[:, None]
    return best


def main():
    ball = lambda n, r: pi ** (n / 2) / gamma(n / 2 + 1) * r ** n
    print("1. directions   middle of the gap: distance sqrt(n)/2   room needed sqrt(2)   a second copy")
    for n in range(2, 13): d = sqrt(n) / 2; print("   %6d %30.4f %22.4f   %s" % (n, d, sqrt(2), "overlaps" if d < sqrt(2) - 1e-12 else ("FITS EXACTLY" if abs(d - sqrt(2)) < 1e-12 else "loose, room to spare")))
    m = min(np.linalg.norm(np.array(p) + .5 - np.array(q)) for p in [(0,) * 8] for q in itertools.product((0, 1), repeat=8) if sum(q) % 2 == 0)
    r = sqrt(2) / 2; print("2. in 8 directions: nearest distance between the copy and the first balls %.6f; space filled before %.4f, after %.4f" % (m, ball(8, r) / 2, ball(8, r)))
    print("   deepest gap found by search: before the copy %.4f, after it %.4f (a ball needs %.4f): no third copy fits" % (deepest(8, False), deepest(8, True), sqrt(2)))
    print("3. parts   diagonal of the cube sqrt(n)   over the 8's sqrt(8)   largest stretch measured")
    for n, s in ((8, 1.), (16, 1.414213562), (32, 2.), (64, 2.828427125), (128, 4.)): print("   %4d %24.6f %22.6f %22.6f" % (n, sqrt(n), sqrt(n / 8), s))
    print("4. ways to move: the equation at 4, 8, 16, 32 parts, less its size and its overall turn:", [n - 2 for n in (4, 8, 16, 32)], " the drawing, rounds 1 to 4 (missing_steps_check.py):", [2, 6, 14, 30])


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, gold = "#2b5c8a", "#b5482f", "#c98a1b"; fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw=dict(width_ratios=[1, 1.35])); a = ax[0]; a.set_aspect("equal"); a.axis("off"); r = sqrt(2) / 2
    for x, y in itertools.product(range(-1, 4), repeat=2):
        if (x + y) % 2 == 0: a.add_patch(plt.Circle((x, y), r, color=blue, alpha=.35, lw=0)); a.plot(x, y, "o", color=blue, ms=5)
    a.plot([1, 2], [1, 2], color=gold, lw=3); a.text(1.36, 1.68, "√2", color=gold, fontsize=16, ha="right"); a.set_xlim(-.35, 3.1); a.set_ylim(-.35, 3.1); a.set_title("Balls on the ends of crosses, √2 apart.\nWhat room is left between them?", fontsize=12)
    b = ax[1]; n = np.linspace(1, 12.4, 200); b.plot(n, np.sqrt(n) / 2, color=blue, lw=2.5); b.axhline(sqrt(2), color=gold, lw=2); N = np.arange(2, 13); b.plot(N, np.sqrt(N) / 2, "o", color=blue, ms=6); b.plot(8, sqrt(2), "o", color=red, ms=14, zorder=5)
    b.text(1.2, 1.44, "room a second copy needs: √2", color="#8a5e10", fontsize=12); b.text(2.6, .66, "room in the gap", color=blue, fontsize=12); b.annotate("8: fits exactly.\nSpace is used up", (8, sqrt(2)), (8.5, 1.02), color=red, fontsize=13, arrowprops=dict(arrowstyle="-", color=red))
    b.set_xlabel("directions", fontsize=12); b.set_xticks(range(1, 13)); b.set_ylim(.4, 1.85); b.spines[["top", "right"]].set_visible(False); b.set_title("The room grows with each direction,\nand meets √2 only at 8", fontsize=12); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
