#!/usr/bin/env python3
"""
spiral_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "where does the golden ratio spiral start that way. I'm
thinking what if these all interact".
The standing cross: top at a = sqrt(3)/2, foot at -b = -sqrt(15)/2, crossing at 0. A golden spiral needs a golden rectangle; the figure offers
one without choosing a size: as tall as the upright, as wide as the almond is tall. Its first square is centred on the crossing.
usage: python3 spiral_check.py [picture.png]        No marks were written: geometry, checked.
"""
import sys
import numpy as np
from almond_check import PHI, tip

a, b = tip(1), tip(2); s = b - a
STEP = np.array([[0, 1], [-1, 0]]) / PHI                  # a quarter turn (clockwise) and smaller by the golden ratio
P0, P1 = np.array([-a, a]), np.array([a, -a])             # two opposite corners of the first square
EYE = np.linalg.solve(np.eye(2) - STEP, P1 - STEP @ P0)   # the one point the step leaves where it is
G = 2 * np.log(PHI) / np.pi                               # growth of size per unit of turn


def spiral(t):
    v = P0 - EYE; r, q = np.hypot(*v), np.arctan2(v[1], v[0]); return EYE[:, None] + r * np.exp(-G * t) * np.array([np.cos(q - t), np.sin(q - t)])


def main():
    print("rectangle %.6f by %.6f, ratio %.9f; first square centred on the crossing, side sqrt(3) = %.6f" % (a + b, 2 * a, (a + b) / (2 * a), 2 * a))
    p = [P0]
    for _ in range(4): p.append(EYE + STEP @ (p[-1] - EYE))
    print("each next corner is a quarter turn on and 1/1.618 the size: third corner", p[2].round(6), " expected on the rectangle's floor", np.array([a - s, -b]).round(6), np.allclose(p[2], (a - s, -b)))
    print("the eye:", EYE.round(6), "= sqrt(15)/10 x", (EYE / (np.sqrt(15) / 10)).round(9), "; between the almond's lower tip %.4f and the foot %.4f: %s" % (-a, -b, -b < EYE[1] < -a))
    print("mirrored, the spiral has its eye at", (EYE * [-1, 1]).round(6), ": two equal ones, left and right")
    print("size left after n full turns inward:", ["%.1e" % PHI ** (-4 * n) for n in (1, 2, 5, 10)], " never 0: it has no start")
    print("the first step, corner to corner, passes through the crossing: %s; its length is sqrt(2) x sqrt(3) = %.6f" % (np.allclose(P0 + P1, 0), np.linalg.norm(P1 - P0)))
    t = 1.3; h = 1e-6; x = spiral(np.array([t]))[:, 0] - EYE; v = (spiral(np.array([t + h])) - spiral(np.array([t - h])))[:, 0]
    print("direction of travel against the line to the eye: %.4f degrees; a circle has exactly 90. Lean %.4f degrees" % (np.degrees(np.arccos(-(x @ v) / np.linalg.norm(x) / np.linalg.norm(v))), np.degrees(np.arctan(G))))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, gold, g = "#2b5c8a", "#b5482f", "#c98a1b", "#4a7c4e"; fig, ax = plt.subplots(1, 2, figsize=(11, 6)); t = np.linspace(0, 2 * np.pi, 400); T = np.linspace(-.9, 25, 4000)
    for i, x in enumerate(ax):
        x.set_aspect("equal"); x.axis("off"); x.set_xlim(-2.6, 2.6); x.set_ylim(-2.35, 2.2)
        for r in (1, 2):
            for c, k in ((-.5, blue), (.5, red)): x.plot(c + r * np.cos(t), r * np.sin(t), color=k, lw=1, alpha=.28)
        x.plot([0, 0], [-b, a], color="black", lw=4.5, solid_capstyle="butt", alpha=.85 if i == 0 else .3); x.plot([-.5, .5], [0, 0], color="black", lw=4.5, solid_capstyle="butt", alpha=.85 if i == 0 else .3)
    x = ax[0]; X0, X1, Y0, Y1 = -a, a, -b, a
    x.plot([X0, X1, X1, X0, X0], [Y0, Y0, Y1, Y1, Y0], color="gray", lw=1)
    for k in range(7):                                   # cut squares: top, right, bottom, left, ...
        w = min(X1 - X0, Y1 - Y0); m = k % 4
        if m == 0: Y1 -= w; q = ([X0, X1], [Y1, Y1])
        elif m == 1: X1 -= w; q = ([X1, X1], [Y0, Y1])
        elif m == 2: Y0 += w; q = ([X0, X1], [Y0, Y0])
        else: X0 += w; q = ([X0, X0], [Y0, Y1])
        x.plot(*q, color="gray", lw=1)
    x.plot(*spiral(T), color=gold, lw=3); x.plot(*EYE, "o", color=g, ms=8, zorder=6); x.annotate("the eye", EYE, (1.35, -2.2), fontsize=13, color=g, arrowprops=dict(arrowstyle="-", color=g)); x.set_title("The spiral on the standing cross", fontsize=13)
    x = ax[1]; S = spiral(T)
    for m, k in ((1, gold), (-1, "#7a5a9a")): x.plot(m * S[0], S[1], color=k, lw=2.6); x.plot(m * EYE[0], EYE[1], "o", color=g, ms=7, zorder=6)
    x.set_title("There are two, mirror images,\nand the figure offers both", fontsize=13); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
