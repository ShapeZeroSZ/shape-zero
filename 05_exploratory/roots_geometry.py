#!/usr/bin/env python3
"""
roots_geometry.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "They're 3 things and yet they're 1, so maybe I'm
really looking for the square root of 3 but either way I wanted to visually complete it as geometry, not just math
because it would give dimensions that way".
usage: python3 roots_geometry.py [picture.png]        No marks were written: school geometry, checked.
"""
import itertools
import sys
import numpy as np

A = np.eye(3)                                            # three edges of length 1, each at right angles to the rest
ONE = A.sum(0)                                           # the diagonal made of all three


def main():
    print("1. add a 1 at right angles to everything so far; the length across is")
    d = np.zeros(0)
    for k in range(1, 9):
        d = np.r_[d, 1.]; print("   %d dimension%s  %.6f  = sqrt(%d)%s" % (k, " " if k == 1 else "s", np.linalg.norm(d), k, "   a whole again" if k in (1, 4) else ""))
    u = ONE / np.sqrt(3); flat = A - np.outer(A @ u, u)
    ang = [np.degrees(np.arccos(flat[i] @ flat[j] / np.linalg.norm(flat[i]) / np.linalg.norm(flat[j]))) for i, j in ((0, 1), (1, 2), (0, 2))]
    print("2. looking straight down the diagonal of the cube: the three edges are", np.round(ang, 6), "degrees apart, all of length", np.round(np.linalg.norm(flat, axis=1), 6), "; they add to", np.round(flat.sum(0), 12) + 0.)
    turn = np.roll(np.eye(3), 1, axis=0); print("   a third of a turn about it swaps the three in a circle and leaves the diagonal alone:", np.allclose(turn @ ONE, ONE), np.allclose(np.linalg.matrix_power(turn, 3), np.eye(3)), "share of each edge in it:", (u ** 2).round(6))
    cross = np.vstack([A, -A]); cube = np.array(list(itertools.product((1, -1), repeat=3))) / np.sqrt(3)
    near = lambda P, Q: sorted({round(float(np.linalg.norm(p - q)), 6) for p in P for q in Q if np.linalg.norm(p - q) > 1e-9})[0]
    print("3. in one ball of radius 1: the 6 points of the cross are sqrt(2) = %.6f apart; the 8 corners of the cube 2/sqrt(3) = %.6f" % (near(cross, cross), near(cube, cube)))
    G = np.random.default_rng(0).normal(size=(200000, 3)); G /= np.linalg.norm(G, axis=1)[:, None]; f = (G @ cross.T).max(1)
    print("   the point farthest from all 6 cross points has a largest share of %.6f; a cube corner has 1/sqrt(3) = %.6f" % (f.min(), 1 / np.sqrt(3)))
    y = np.sqrt(1 - .25); print("4. two circles of radius 1, each through the other's centre: the fish is %.6f tall and 1 wide: sqrt(3)" % (2 * y))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red, green, gold = "#2b5c8a", "#b5482f", "#4a7c4e", "#c98a1b"; C = (blue, red, green); fig = plt.figure(figsize=(13, 8.6))
    def flat(i, t, lim=((-.35, 1.35), (-.35, 1.35))):
        ax = fig.add_subplot(2, 3, i); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_title(t, fontsize=12); return ax
    def solid(i, t, e, a, lim, zoom=.82):
        ax = fig.add_subplot(2, 3, i, projection="3d", proj_type="ortho"); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1), zoom=zoom); ax.view_init(e, a); ax.set_title(t, fontsize=12)
        for f in (ax.set_xlim, ax.set_ylim, ax.set_zlim): f(*lim)
        return ax
    seg = lambda ax, p, q, **k: ax.plot(*zip(p, q), **k)
    ax = flat(1, "One line\n1"); seg(ax, (.5, 0), (.5, 1), color=blue, lw=3); ax.text(.5, 1.06, "0", ha="center", fontsize=14); ax.text(.5, -.16, "1", ha="center", fontsize=14)
    ax = flat(2, "A second, at right angles\nacross: √2")
    seg(ax, (0, 0), (1, 0), color=red, lw=3); seg(ax, (0, 0), (0, 1), color=blue, lw=3); seg(ax, (1, 0), (1, 1), color="gray", lw=1); seg(ax, (0, 1), (1, 1), color="gray", lw=1); seg(ax, (0, 0), (1, 1), color=gold, lw=3); ax.text(.38, .56, "√2", color=gold, fontsize=16, ha="center")
    def cube(ax, lw=1):
        for p in itertools.product((0, 1), repeat=3):
            for k in range(3):
                if p[k] == 0: q = list(p); q[k] = 1; seg(ax, p, q, color="gray", lw=lw)
        for k in range(3): seg(ax, (0, 0, 0), A[k], color=C[k], lw=3)
    ax = solid(3, "A third, flipped sideways\nacross: √3", 20, 28, (0, 1)); cube(ax); seg(ax, (0, 0, 0), (1, 1, 1), color=gold, lw=3); ax.text(.42, .42, .68, "√3", color=gold, fontsize=16)
    ax = solid(4, "The same cube, seen straight down √3:\nthree alike, meeting in one", np.degrees(np.arcsin(1 / np.sqrt(3))), 45, (0, 1)); cube(ax); ax.scatter([1], [1], [1], color=gold, s=90, depthshade=False)
    ax = solid(5, "Inside one ball: the cross (√2 apart)\nand the cube (corners on √3 lines)", 18, 28, (-.82, .82), 1.25); u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color=blue, alpha=.06, linewidth=0); X = np.vstack([A, -A]); K = np.array(list(itertools.product((1, -1), repeat=3))) / np.sqrt(3)
    for P, l, c in ((X, np.sqrt(2), red), (K, 2 / np.sqrt(3), gold)):
        for p, q in itertools.combinations(P, 2):
            if abs(np.linalg.norm(p - q) - l) < 1e-9: seg(ax, p, q, color=c, lw=1.6)
        ax.scatter(*P.T, color=c, s=28, depthshade=False)
    ax = flat(6, "Two circles, each through the other's middle\nthe fish: √3 tall, 1 wide", ((-1.75, 1.75), (-1.6, 1.6))); t = np.linspace(0, 2 * np.pi, 200); y = np.sqrt(3) / 2
    for x, c in ((-.5, blue), (.5, red)): ax.plot(x + np.cos(t), np.sin(t), color=c, lw=1.6)
    a = np.linspace(-np.pi / 3, np.pi / 3, 60); ax.fill(np.r_[-.5 + np.cos(a), .5 - np.cos(a[::-1])], np.r_[np.sin(a), np.sin(a[::-1])], color=gold, alpha=.25, lw=0); seg(ax, (0, -y), (0, y), color=gold, lw=3); seg(ax, (-.5, 0), (.5, 0), color="gray", lw=1.5); ax.text(.1, .35, "√3", color=gold, fontsize=16); ax.text(-.32, -.2, "1", color="gray", fontsize=13)
    fig.tight_layout(); fig.savefig(fn, dpi=120)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
