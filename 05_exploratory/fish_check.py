#!/usr/bin/env python3
"""
fish_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "the cross is three things and yet 1 ... it breaks its own rule when
drawn and I have to draw another cross and eventually it looks like a sun on the cross if I have my vertical line longer ... And my net has
caught the fish", asking whether the fish was the square root of three.
0 and 1 are placed one apart, each with a circle of radius 1 round it, so each circle passes through the other's middle.
usage: python3 fish_check.py [picture.png]        No marks were written: school geometry (Euclid I.1), checked.
"""
import sys
import numpy as np

O, I = np.array([-.5, 0]), np.array([.5, 0])
H = np.sqrt(3) / 2
A, B = np.array([0, H]), np.array([0, -H])
d = lambda p, q: float(np.linalg.norm(p - q))


def main():
    on = [abs(d(p, c) - 1) for p in (A, B) for c in (O, I)]
    print("1. the two circles meet at two points (miss %.0e): the tips of the fish. Tip to tip %.9f = sqrt(3); across %.0f" % (max(on), d(A, B), d(O, I)))
    print("   the fish's own two axes are a cross with the upright longer: %.6f to 1, crossing at right angles: %s" % (d(A, B) / d(O, I), abs((A - B) @ (O - I)) < 1e-12))
    print("2. distances among 0, 1 and a tip:", [round(d(p, q), 9) for p, q in ((O, I), (I, A), (O, A))], " all alike, so the tip is a third equal to the other two")
    S = [np.array([0, .5]), np.array([0, -.5])]
    print("   on the even cross instead, 0-1 is 1 and 2 is", round(d(O, S[0]), 9), "= 1/sqrt(2) from each: a middle between them, not an equal")
    turn = lambda q: np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]])
    rays = lambda q: sorted({int(round(np.degrees(k * q) % 180)) for k in range(400)})
    print("3. lines through the crossing, by doubling the right angle: %s ... ; by the fish's corner (60 degrees): %s, and it stops" % (rays(np.pi / 4), rays(np.pi / 3)))
    m = (O + I + A) / 3; t = [turn(2 * np.pi / 3) @ (p - m) + m for p in (O, I, A)]
    print("   a third of a turn about the middle of the three carries 0 to 1, 1 to 2, 2 to 0:", all(np.allclose(a, b) for a, b in zip(t, (I, A, O))))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, gold, g = "#2b5c8a", "#b5482f", "#c98a1b", "#4a7c4e"; fig, ax = plt.subplots(1, 4, figsize=(14, 4.6)); t = np.linspace(0, 2 * np.pi, 300); a = np.linspace(-np.pi / 3, np.pi / 3, 80)
    T = ("Two joined circles,\neach through the other's middle", "The fish between them holds a cross\nwith a longer upright: √3 to 1", "Keep drawing crosses:\na sun on the cross", "0, 1 and the tip: three alike,\nand one figure")
    for i, x in enumerate(ax):
        x.set_aspect("equal"); x.axis("off"); x.set_xlim(-1.6, 1.6); x.set_ylim(-1.25, 1.25); x.set_title(T[i], fontsize=11.5); lw, al = (2, 1) if i == 0 else (1, .35)
        for c, k in ((O, blue), (I, red)): x.plot(c[0] + np.cos(t), c[1] + np.sin(t), color=k, lw=lw, alpha=al)
        if i: x.fill(np.r_[-.5 + np.cos(a), .5 - np.cos(a[::-1])], np.r_[np.sin(a), np.sin(a[::-1])], color=gold, alpha=.2, lw=0)
        if i in (0, 1, 3):
            for c, k, s in ((O, blue, "0"), (I, red, "1")): x.plot(*c, "o", color=k, ms=7, zorder=5); x.text(c[0] + (-.15 if s == "0" else .15), c[1] - .06, s, fontsize=14, ha="center", color=k)
        if i in (1, 2): x.plot([0, 0], [-H, H], color="black", lw=3.5); x.plot([-.5, .5], [0, 0], color="black", lw=3.5)
        if i == 1: x.text(.09, .42, "√3", fontsize=14, color="#8a5e10")
        if i == 2:
            for q in np.arange(32) * np.pi / 32: x.plot([-.5 * np.cos(q), .5 * np.cos(q)], [-.5 * np.sin(q), .5 * np.sin(q)], color=gold, lw=1.4)
        if i == 3:
            for p, q in ((O, I), (I, A), (A, O)): x.plot(*zip(p, q), color="black", lw=2.5)
            x.plot(*A, "o", color=g, ms=7, zorder=5); x.text(0, H + .1, "2", fontsize=14, ha="center", color=g)
    fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
