#!/usr/bin/env python3
"""
standing_cross_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "The cross is longer on the bottom, I'd say put it below.
That may be significant".
The figure of almond_check.py with the part added by doubling below the almond instead of above it; the crossbar is the line 0-1.
usage: python3 standing_cross_check.py [picture.png]        No marks were written: geometry, checked.
"""
import sys
import numpy as np
from almond_check import PHI, tip


def main():
    up, low = tip(1), tip(2)
    print("crossbar 1;  above it %.9f;  below it %.9f" % (up, low))
    print("below : above = %.12f;  sqrt(5) = %.12f" % (low / up, np.sqrt(5)))
    print("whole upright : almond = %.12f;  golden ratio = (1 + sqrt(5)) / 2 = %.12f" % ((up + low) / (2 * up), PHI))
    print("the same with the long part above:  above : below = %.12f, so the lengths alone do not say which way up" % (low / up))
    print("a sun touching the ends of the crossbar reaches %.6f; the upright stands out %.6f above it and %.6f below" % (.5, up - .5, low - .5))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, gold = "#2b5c8a", "#b5482f", "#c98a1b"; fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.8)); t = np.linspace(0, 2 * np.pi, 400); a, b = tip(1), tip(2); u = np.linspace(-np.pi / 3, np.pi / 3, 100)
    for i, x in enumerate(ax):
        x.set_aspect("equal"); x.axis("off"); x.set_xlim(-2.65, 2.65); x.set_ylim(-2.2, 2.2)
        for r in (1, 2):
            for c, k in ((-.5, blue), (.5, red)): x.plot(c + r * np.cos(t), r * np.sin(t), color=k, lw=1.6 if r == 1 else 1, alpha=1 if i == 0 else .22)
        x.fill(np.r_[-.5 + np.cos(u), .5 - np.cos(u[::-1])], np.r_[np.sin(u), np.sin(u[::-1])], color=gold, alpha=.3 if i == 0 else .14, lw=0)
    x = ax[0]; x.set_title("The doubling put below:\nthe upright is cut in the golden ratio", fontsize=13); x.plot([0, 0], [-a, a], color=gold, lw=5, solid_capstyle="butt"); x.plot([0, 0], [-b, -a], color="black", lw=5, solid_capstyle="butt"); x.text(.12, .32, "1.618", fontsize=13, color="#8a5e10"); x.text(.12, -1.5, "1", fontsize=13)
    for y in (-b, -a, a): x.plot(0, y, "o", color="black", ms=6, zorder=6)
    for c, k, s in ((-.5, blue, "0"), (.5, red, "1")): x.plot(c, 0, "o", color=k, ms=7, zorder=7); x.text(c + (-.2 if s == "0" else .2), -.09, s, ha="center", fontsize=13, color=k)
    x = ax[1]; x.set_title("The cross as it stands, with the sun:\nbelow the bar is √5 times above", fontsize=13); x.plot([0, 0], [-b, a], color="black", lw=6, solid_capstyle="butt"); x.plot([-.5, .5], [0, 0], color="black", lw=6, solid_capstyle="butt")
    for q in np.arange(24) * np.pi / 24: x.plot([-.5 * np.cos(q), .5 * np.cos(q)], [-.5 * np.sin(q), .5 * np.sin(q)], color=gold, lw=1.3, zorder=3)
    x.text(.6, .5, "1", fontsize=14); x.text(.6, -1.1, "√5", fontsize=14)
    for y0, y1 in ((.02, a), (-b, -.02)): x.annotate("", (.5, y1), (.5, y0), arrowprops=dict(arrowstyle="<->", color="gray", lw=1))
    fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
