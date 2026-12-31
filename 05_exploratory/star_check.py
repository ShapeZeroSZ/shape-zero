#!/usr/bin/env python3
"""
star_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "You build your cube at the head with the 0 at the zero in the middle
and you have a star of David and your building block ratios ... It's like a halo".
The cube of cube_check.py part C, standing on its 0 corner, seen from straight above, laid on the crossing of the standing cross.
usage: python3 star_check.py [picture.png]        No marks were written: geometry, checked.
"""
import itertools
import sys
import numpy as np
from almond_check import tip

u = np.ones(3) / np.sqrt(3); E1 = np.array([1, -1, 0]) / np.sqrt(2); E2 = np.cross(u, E1)
V = np.array(list(itertools.product((0, 1), repeat=3))); H = V.sum(1); FLAT = np.array([V @ E1, V @ E2]).T
if FLAT[(H == 1)][:, 1].min() > -np.abs(FLAT[H == 1][:, 1]).max() + 1e-9: FLAT = FLAT * [1, -1]


def main():
    print("corners 000 and 111 both land in the middle:", np.allclose(FLAT[(H == 0) | (H == 3)], 0))
    for h, n in ((1, "one full (charge 1/3)"), (2, "two full (charge 2/3)")):
        P = FLAT[H == h]; print("  %s: a triangle, sides %s, all sqrt(2) of the cube's edge; angles seen from the middle %s" % (n, sorted({round(float(np.linalg.norm(p - q)), 6) for p, q in itertools.combinations(P, 2)}), sorted(np.degrees(np.arctan2(P[:, 1], P[:, 0])).round() % 360)))
    r = np.linalg.norm(FLAT[H == 1][0]); print("  the two are opposite: %s; all six on one circle, radius sqrt(2/3) = %.6f; triangle side / radius = %.6f = sqrt(3)" % (np.allclose(np.sort(FLAT[H == 1], 0), np.sort(-FLAT[H == 2], 0)), r, np.sqrt(2) / r))
    x = tip(1) / r; print("laid on the crossing so that two points sit on the almond's tips: cube edge %.6f = 3 / (2 sqrt(2)), triangle side %.6f" % (x, x * np.sqrt(2)))

    from spiral_check import EYE, spiral
    print("the star's own inner corners are sqrt(3) nearer the middle: %.6f, on the crossbar's line: exactly the places of 0 and 1 (+-0.5)" % (tip(1) / np.sqrt(3)))
    t = np.linspace(-1.2, 12, 400001); X = spiral(t); k = np.flatnonzero(np.diff(np.sign(X[0]))); y = [float(np.interp(0, *(lambda i: (np.sort(X[0][[i, i + 1]]), X[1][[i, i + 1]][np.argsort(X[0][[i, i + 1]])]))(i))) for i in k]
    print("the spiral and its mirror image cross on the upright at heights", np.round(y, 6), " top of the cross %.6f, foot %.6f" % (tip(1), -tip(2)))
    top = max(y); print("   the upper crossing is %.4f of the way from the bar to the top, %.4f of the whole upright from the foot; it is inside the halo and above the bar" % (top / tip(1), (top + tip(2)) / (tip(1) + tip(2))))
    near = {"1/2 the way": .5, "golden share 0.618": 1 / 1.618033988749895, "sqrt(2)/2": .5 ** .5, "3/4": .75, "sqrt(3)/2": .75 ** .5}; print("   nearest plain fraction of the head part:", min(near, key=lambda q: abs(near[q] - top / tip(1))), "- off by %.4f, so no exact match" % min(abs(v - top / tip(1)) for v in near.values()))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, gold = "#2b5c8a", "#b5482f", "#c98a1b"; fig, ax = plt.subplots(1, 3, figsize=(14, 5.6)); t = np.linspace(0, 2 * np.pi, 400); a, b = tip(1), tip(2); S = FLAT * a / np.sqrt(2 / 3)
    tri = lambda x, h, k, lw=3: x.fill(*S[H == h].T, fill=False, edgecolor=k, lw=lw, zorder=4)
    for x in ax: x.set_aspect("equal"); x.axis("off"); x.set_xlim(-1.35, 1.35)
    for x in ax[:2]: x.set_ylim(-1.2, 1.2)
    x = ax[0]; x.set_title("The cube on its 0 corner,\nseen from straight above", fontsize=13)
    for i, j in itertools.combinations(range(8), 2):
        if np.abs(V[i] - V[j]).sum() == 1: x.plot(*S[[i, j]].T, color="gray", lw=1.4)
    col = {0: "black", 1: blue, 2: red, 3: gold}
    for i in np.argsort(H): x.plot(*S[i], "o", ms=30 if H[i] == 0 else 15, color=col[H[i]], zorder=5 + H[i])
    x = ax[1]; x.set_title("Join the like corners: two triads,\nopposite, round the 0", fontsize=13); tri(x, 1, blue); tri(x, 2, red); x.plot(0, 0, "o", ms=17, color="black"); x.plot(0, 0, "o", ms=8, color=gold)
    x.text(-1.32, -1.17, "blue: charge 1/3     red: charge 2/3", fontsize=11, color="gray")
    x = ax[2]; x.set_ylim(-2.15, 1.35); x.set_title("On the head of the cross,\nwith its halo", fontsize=13); x.plot([0, 0], [-b, a], color="black", lw=6, solid_capstyle="butt"); x.plot([-.5, .5], [0, 0], color="black", lw=6, solid_capstyle="butt")
    tri(x, 1, blue, 2.4); tri(x, 2, red, 2.4); x.plot(a * np.cos(t), a * np.sin(t), color=gold, lw=3.5); x.plot(0, 0, "o", ms=11, color="white", mec="black", mew=2, zorder=6)
    from spiral_check import spiral
    T = np.linspace(-.35, 14, 2000); W = spiral(T)
    for m, k in ((1, "#8a6d2a"), (-1, "#7a5a9a")): x.plot(m * W[0], W[1], color=k, lw=1.3, alpha=.8, zorder=3)
    fig.tight_layout(); fig.savefig(fn, dpi=110)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
