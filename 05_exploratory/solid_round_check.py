#!/usr/bin/env python3
"""
solid_round_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31), on the picture of spheres joined in
the middle: "Yes, that's one dimension, then flip and do it again until you double enough to create another
solid sphere."
  1  how much of the whole is reached on the page alone, and after the flip? (round after round)
  2  drawn as balls: do the joined balls fill one solid ball, and is the next middle the same point?
usage: python3 solid_round_check.py [picture.png]        No marks were written: these are counts.
"""
import sys
import numpy as np

rng = np.random.default_rng(0)


def grow(p, a, b):
    """One round: blend everything so far with a new, wholly distinct middle. a: turn in the page, b: flip."""
    return np.concatenate([np.exp(1j * b) * np.sin(a) * p, [np.cos(a)]])


def freedom(rounds, flip):
    """Independent ways to move. flip = False: the newest round is turned in the page only."""
    def f(x):
        p = np.ones(1, complex)
        for k in range(rounds):
            last = k == rounds - 1
            p = grow(p, x[2 * k], 0. if (last and not flip) else x[2 * k + 1])
        return p
    x = rng.uniform(.3, 1.2, 2 * rounds); s = f(x); C = []
    for i in range(len(x)):
        e = np.zeros(len(x)); e[i] = 1e-5; d = (f(x + e) - f(x - e)) / 2e-5; d -= s * np.vdot(s, d); C.append(np.r_[d.real, d.imag])
    return np.linalg.matrix_rank(np.array(C), tol=1e-6)


def main():
    print("1. independent ways to move\n   round   distinct things   page only   with the flip   all there are")
    for k in range(1, 5):
        print("   %5d %14d %13d %14d %15d" % (k, k + 1, freedom(k, False), freedom(k, True), 2 * k))
    P = rng.normal(size=(20000, 3)); P /= np.linalg.norm(P, axis=1)[:, None]; P *= 2 * rng.uniform(size=(20000, 1)) ** (1 / 3)   # points in the ball of radius 2
    print("2. balls of size 1 joined at the middle, inside a ball of size 2")
    def dirs(n, m):
        out = [(np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)) for t in np.arange(2 * n) * np.pi / n for a in np.arange(m) * np.pi / m]
        return np.unique(np.round(out, 9), axis=0)
    for name, n, m in (("split", 1, 1), ("page, doubled 4 times", 16, 1), ("flip once", 16, 2), ("flip, doubled", 16, 4), ("flip, doubled again", 16, 8), ("and again", 32, 32)):
        c = dirs(n, m); r = np.linalg.norm(P, axis=1); hit = ((P @ c.T) >= (r ** 2)[:, None] / 2).any(1)
        print("   %-22s %4d balls: %.0f%% filled" % (name, len(c), 100 * hit.mean()))
    print("   a ball's joining point is on its own skin, not at its centre: so when the big ball splits, the new joining point is not the old middle")


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 4)); u, v = np.mgrid[0:2 * np.pi:25j, 0:np.pi:13j]; S = np.array([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)]); blue, red = "#2b5c8a", "#b5482f"
    for i, (n, m, t) in enumerate(((1, 1, "1. Splits, joined\nin the middle"), (4, 1, "2. Doubled on the page:\none dimension"), (4, 2, "3. Flip sideways\nand do it again"), (6, 6, "4. Another solid\nsphere")), 1):
        ax = fig.add_subplot(1, 4, i, projection="3d"); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1)); ax.view_init(16, 28); ax.set_title(t, fontsize=11)
        for w in (ax.set_xlim, ax.set_ylim, ax.set_zlim): w(-1.55, 1.55)
        for a in np.arange(m) * np.pi / m + np.pi / 2:
            for j, th in enumerate(np.arange(2 * n) * np.pi / n):
                c = np.array([np.sin(th) * np.cos(a), np.sin(th) * np.sin(a), np.cos(th)])
                ax.plot_surface(*(S + c[:, None, None]), color=blue if j < n else red, alpha={1: .5, 2: .2}.get(m if n > 1 else 1, .06), linewidth=0, shade=True)
        ax.scatter([0], [0], [0], color="k", s=25)
    fig.tight_layout(); fig.savefig(fn, dpi=130)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
