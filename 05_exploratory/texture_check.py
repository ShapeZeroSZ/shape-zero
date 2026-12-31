#!/usr/bin/env python3
"""
texture_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "The middle is every two spheres touching
in all of the doubling until it's a full 3d sphere. So space inside ends up being highly [textured] and made from many
lines and spheres built from them."

Each round spreads its lines evenly over every sphere (page and flip), then builds the next round on what is there.
QUESTION, AND EXPECTATION WRITTEN BEFORE RUNNING: do the three middles of rounds 2 to 4 end up alike (as colour's three
are), or does the texture remember their order?  Expected: it remembers.  Alike = equal shares within the error.
usage: python3 texture_check.py [picture.png]
"""
import sys
import numpy as np

rng = np.random.default_rng(0)


def built(rounds, n):
    """n states laid down by the rounds: member shares; order 0, 1, first middle, second middle, ..."""
    p = np.ones((n, 1))
    for _ in range(rounds):
        c = rng.uniform(size=(n, 1)); p = np.hstack([p * c, 1 - c])         # even over a sphere = even in cos^2
    return p


def even(d, n):
    z = np.abs(rng.normal(size=(n, d)) + 1j * rng.normal(size=(n, d))) ** 2
    return z / z.sum(1, keepdims=True)


def balls(n):
    """Lines of small balls joined at the middle, as points in the big ball: along lines through each small ball's centre."""
    u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1)[:, None]; v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    return u + v * rng.uniform(-1, 1, (n, 1))


def main():
    n = 400000
    print("1. average share of each member after the rounds (error about 0.0005)")
    for k in range(1, 5):
        print("   round %d: as built %s   if perfectly even %s" % (k, np.round(built(k, n).mean(0), 3), np.round(even(k + 1, n).mean(0), 3)))
    p, e = built(2, n), even(3, n); b = np.linspace(0, 1, 6); h = np.histogram(p[:, 2], b)[0] / np.histogram(e[:, 2], b)[0]
    print("2. how thick the texture is, going from far off to the middle (1 = even): round 2", np.round(h, 2))
    r = np.linalg.norm(balls(2000000), axis=1); b = np.linspace(0, 2, 11); d = np.histogram(r, b)[0] / (b[1:] ** 3 - b[:-1] ** 3); d /= d[-1]
    print("3. drawn as balls: line density from the middle outwards (outer skin = 1):", np.round(d, 1))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2)); P = balls(9000000); s = P[np.abs(P[:, 1]) < .03]
    H, _, _ = np.histogram2d(s[:, 0], s[:, 2], bins=260, range=[[-2.05, 2.05]] * 2); im = ax[0].imshow(np.log1p(H.T), cmap="Blues", extent=[-2.05, 2.05] * 2, origin="lower")
    ax[0].set_title("Cut through the solid sphere:\nhow thickly the lines are laid", fontsize=11); ax[0].axis("off")
    q = built(4, 400000).mean(0); ax[1].bar(["0", "1", "1st\nmiddle", "2nd\nmiddle", "3rd\nmiddle"], q, color=["#b5482f"] * 2 + ["#2b5c8a"] * 3); ax[1].axhline(.2, color="k", lw=1, ls="--"); ax[1].text(-.4, .21, "all alike", fontsize=10)
    for i, v in enumerate(q): ax[1].text(i, v + .008, "%.3f" % v, ha="center", fontsize=10)
    ax[1].set_title("Average share of each member after four rounds", fontsize=11); ax[1].spines[["top", "right"]].set_visible(False); ax[1].set_ylim(0, .56)
    fig.tight_layout(); fig.savefig(fn, dpi=130)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
