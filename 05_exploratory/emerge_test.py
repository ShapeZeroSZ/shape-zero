#!/usr/bin/env python3
"""
emerge_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "Enough noise and random chance would cause a structure like ours to emerge which
holds then begins to shape the noise around it. Either that or randomly it would already be there many times over".
Marks: EMERGE_PREDICTIONS.md, committed before the measured run. Settings were picked in a trial with other random numbers.

A square field; each place is quiet (0) or holds one of the five other arrangements. Noise: every place is redrawn at random each round, a given arrangement with
weight Z against 1 for quiet, times e^J for each neighbour that is its partner (its inversion). Nothing else is supplied; the field starts all quiet.
usage: python3 emerge_test.py [picture.png]
"""
import sys
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import label
from partners_check import INV

J, Z = 2.9, .0045
BIG = 60                                                  # a cluster this large counts as a structure that has emerged


def rounds(s, rng, j=J, z=Z):
    n = len(s); par = np.add.outer(np.arange(n), np.arange(n)) % 2
    for c in (0, 1):
        w = np.ones((6, n, n)); nb = [INV[np.roll(s, d, a)] for d in (1, -1) for a in (0, 1)]
        for k in range(1, 6): w[k] = z * np.exp(j * sum(q == k for q in nb))
        w = w.cumsum(0); u = rng.random((n, n)) * w[-1]; s = np.where(par == c, (u > w).sum(0), s)
    return s


def phase(s):
    """Which of the five alternating patterns each place belongs to (0 = quiet)."""
    par = np.add.outer(np.arange(len(s)), np.arange(len(s))) % 2; return np.where(par == 0, s, INV[s])


def clusters(s):
    p = phase(s); out = []
    for k in range(1, 6): L, m = label(p == k); out += list(np.bincount(L.ravel())[1:])
    return np.array(sorted(out, reverse=True) or [0])


def emerge(a):
    seed, n, j, limit = a; rng = np.random.default_rng(seed); s = np.zeros((n, n), int); first = None
    for t in range(1, limit + 1):
        s = rounds(s, rng, j)
        if t % 10 == 0:
            c = clusters(s)
            if first is None and c[0] >= BIG: first = t; many = int((c >= BIG).sum())
            if first and c[:20].sum() > .5 * n * n: return first, t, int((c >= BIG).sum())
    return first or limit, -1, 0                          # never took over (corrected after the first run: was reported as emerged)


def planted(a):
    seed, size = a; rng = np.random.default_rng(seed); n = 40; s = np.zeros((n, n), int); q = slice(20 - size // 2, 20 - size // 2 + size); par = np.add.outer(np.arange(n), np.arange(n)) % 2; s[q, q] = np.where(par == 0, 3, INV[3])[q, q]
    for t in range(3000):
        s = rounds(s, rng)
        if t % 10 == 0:
            c = clusters(s)[0]
            if c > 400: return 1
            if c < 4 and t > 20: return 0
    return 0


def shaping(seed):
    """Around a grown structure: pieces that noise puts on quiet places touching it, and far from it, in one round."""
    rng = np.random.default_rng(seed); n = 60; s = np.zeros((n, n), int); par = np.add.outer(np.arange(n), np.arange(n)) % 2; q = slice(22, 38); s[q, q] = np.where(par == 0, 3, INV[3])[q, q]; near = fit = room = far = froom = 0
    for t in range(150):
        L, m = label(phase(s) == 3); big = L == np.bincount(L.ravel())[1:].argmax() + 1; touch = sum(np.roll(big, d, a) for d in (1, -1) for a in (0, 1)) > 0; z = rounds(s, rng); new = (s == 0) & (z > 0) & (par == 0); ok = (s == 0) & (par == 0)
        near += (new & touch).sum(); room += (ok & touch).sum(); fit += (new & touch & (phase(z) == 3)).sum(); far += (new & ~touch).sum(); froom += (ok & ~touch).sum(); s = z
    return near, fit, room, far, froom


def main():
    with Pool(4) as p:
        R = np.array(p.map(emerge, [(i, 40, J, 10000) for i in range(40)], chunksize=1)); e = R[R[:, 1] > 0]; w, g = e[:, 0], e[:, 1] - e[:, 0]
        print("small field 40 x 40, 40 runs, up to 10000 rounds: a structure emerged and filled the field in %d; waiting: median %.0f (%.0f to %.0f), spread/mean %.2f; growing after that: median %.0f; runs with one structure at takeover: %d of %d" % (len(e), np.median(w), w.min(), w.max(), w.std() / w.mean(), np.median(g), (e[:, 2] == 1).sum(), len(e)))
        C = np.array(p.map(emerge, [(i, 40, 0., 3000) for i in range(8)], chunksize=1)); print("same noise, pieces do not care who is beside them: emerged in %d of 8" % (C[:, 1] > 0).sum())
        print("planted by hand, share that goes on to grow:", {k: "%d of 40" % sum(p.map(planted, [(100 * k + i, k) for i in range(40)], chunksize=2)) for k in (2, 4, 6, 8, 10)})
        H = np.array(p.map(shaping, range(8))).sum(0); print("pieces noise puts beside a structure: %.0f%% fit it (chance 20%%); noise lands there %.1f times as often as far away" % (100 * H[1] / H[0], (H[0] / H[2]) / (H[3] / H[4])))
        B = np.array(p.map(emerge, [(i, 160, J, 3000) for i in range(8)], chunksize=1)); print("large field 160 x 160, 8 runs: structures at takeover:", B[:, 2].tolist(), " waiting:", B[:, 0].tolist())


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cm = ListedColormap(["white", "#2b5c8a", "#c98a1b", "#1f9e89", "#7a5a9a", "#b5482f"]); fig, ax = plt.subplots(1, 4, figsize=(14, 4)); n = 160; s = np.zeros((n, n), int); rng = np.random.default_rng(3); k = 0; marks = (.02, .15, .45, .8)
    for t in range(6000):
        s = rounds(s, rng)
        if t % 5 == 0 and k < 4 and clusters(s)[:30].sum() >= marks[k] * n * n: ax[k].imshow(phase(s), cmap=cm, vmin=0, vmax=5, interpolation="nearest"); ax[k].set_title("round %d" % t, fontsize=13); k += 1
    for a in ax: a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Noise alone at first. A few structures take hold, and shape what is around them.", fontsize=14); fig.tight_layout(); fig.savefig(fn, dpi=105)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
