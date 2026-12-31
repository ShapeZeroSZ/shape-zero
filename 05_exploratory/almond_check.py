#!/usr/bin/env python3
"""
almond_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): the almond, "and I think the golden ratio is made with that image
somehow as well".
The almond of fish_check.py: 0 and 1 one apart, a circle of radius 1 round each. Now double both circles: radius 2, same two middles.
usage: python3 almond_check.py [picture.png]        No marks were written. Known: K. Hofstetter (2002) gives a construction of this kind.
"""
import sys
from fractions import Fraction
import numpy as np

PHI = (1 + np.sqrt(5)) / 2
tip = lambda r: np.sqrt(r * r - .25)                      # height where circles of radius r round (-1/2, 0), (1/2, 0) meet


def main():
    a, b = tip(1), tip(2); print("almond from circles of 1: tips at +-%.9f; doubled circles: tips at +-%.9f" % (a, b))
    print("1. whole (lower tip of the almond to the upper tip of the doubled one) : almond = %.12f; golden ratio = %.12f" % ((a + b) / (2 * a), PHI))
    print("   almond : what the doubling adds above it = %.12f" % (2 * a / (b - a)))
    print("   other enlargements of the circles do not give it:", {r: round(float((a + tip(r)) / (2 * a)), 4) for r in (1.5, 3, 4)})
    print("2. does the almond alone hold it? its two lengths are 1 and sqrt(3), ratio %.6f: no" % (2 * a))
    print("3. golden = 1 + its own inversion: %.12f = 1 + %.12f; golden x (-inversion) = %.1f" % (PHI, 1 / PHI, PHI * (-1 / PHI)))
    x = Fraction(1); L = []
    for _ in range(9): L.append(str(x)); x = 1 + 1 / x
    f = [1, 1]
    while len(f) < 40: f.append(f[-1] + f[-2])
    print("   from 1, over and over (add 1 to the inversion):", ", ".join(L), "...  short by one unit each time, sign flipping:", all(f[k + 1] ** 2 - f[k + 1] * f[k] - f[k] ** 2 == (-1) ** (k + 1) for k in range(39)))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, gold = "#2b5c8a", "#b5482f", "#c98a1b"; fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.8)); t = np.linspace(0, 2 * np.pi, 400); a, b = tip(1), tip(2)
    def almond(x, r, al):
        h = np.arccos(.5 / r); u = np.linspace(-h, h, 100); x.fill(np.r_[-.5 + r * np.cos(u), .5 - r * np.cos(u[::-1])], np.r_[r * np.sin(u), r * np.sin(u[::-1])], color=gold, alpha=al, lw=0)
    for i, x in enumerate(ax):
        x.set_aspect("equal"); x.axis("off"); x.set_xlim(-2.65, 2.65); x.set_ylim(-2.2, 2.35)
        for r in (1, 2) if i else (1,):
            for c, k in ((-.5, blue), (.5, red)): x.plot(c + r * np.cos(t), r * np.sin(t), color=k, lw=1.8 if r == 1 else 1.1)
        almond(x, 1, .35)
        for c, k, s in ((-.5, blue, "0"), (.5, red, "1")): x.plot(c, 0, "o", color=k, ms=7, zorder=5); x.text(c + (-.2 if s == "0" else .2), -.09, s, ha="center", fontsize=13, color=k)
    ax[0].set_title("The almond", fontsize=13); ax[1].set_title("Double the circles:\ngold to black is the golden ratio", fontsize=13); x = ax[1]
    x.plot([0, 0], [-a, a], color=gold, lw=5, solid_capstyle="butt"); x.plot([0, 0], [a, b], color="black", lw=5, solid_capstyle="butt")
    for y in (-a, a, b): x.plot(0, y, "o", color="black", ms=6, zorder=6)
    x.text(.12, .32, "1.618", fontsize=13, color="#8a5e10"); x.text(.12, 1.3, "1", fontsize=13); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
