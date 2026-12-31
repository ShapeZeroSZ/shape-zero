#!/usr/bin/env python3
"""
scale_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): keep repeating, and "eventually the
information inside would have to create scale within itself which is what matter and relativity needs".

EXPECTATIONS, WRITTEN BEFORE RUNNING
  S1  relative scale: a ladder of different sizes appears inside.                          Expected: yes
  S2  a size of its own: one step of the ladder stands out from the rest.                  Expected: no (every step alike)
  S3  the drawn skins pile up, one more per round, like rings.                             Expected: no, they blur
  S4  worked out on paper before the run, so not a blind expectation: the chance that two independently built states
      are found the same settles at 1/3 instead of falling to 0.
By hand, as in texture_check.py: lines laid evenly each round; a new middle each round.
usage: python3 scale_check.py [picture.png]
"""
import sys
import numpy as np

rng = np.random.default_rng(0)


def shares(k, n):
    p = np.ones((n, 1))
    for _ in range(k):
        c = rng.uniform(size=(n, 1)); p = np.hstack([p * c, 1 - c])
    return p


def states(k, n):
    p = shares(k, n)
    return np.sqrt(p) * np.exp(2j * np.pi * rng.uniform(size=p.shape))


def sphere(n):
    u = rng.normal(size=(n, 3)); return u / np.linalg.norm(u, axis=1)[:, None]


def drawn(k, n):
    """Points of lines after k rounds, in units of the big ball: (previous + a unit joining direction) / 2."""
    x = sphere(n) * rng.uniform(0, 1, (n, 1))
    for _ in range(k - 1): x = (x + sphere(n)) / 2
    return x


def main():
    print("S1, S2. average share of each middle, newest first, and the step from one to the next")
    for k in (2, 4, 8, 12):
        m = shares(k, 400000).mean(0)[::-1][:-2] if k > 2 else shares(k, 400000).mean(0)[::-1][:2]
        print("   round %2d: %s  steps %s" % (k, np.round(m[:8], 4), np.round(m[:-1] / m[1:], 2)[:7]))
    print("S3. density of the drawn texture by distance from the joining point (0 = the point, 1 = outer skin), average = 1")
    b = np.array([0, .1, .2, .3, .4, .48, .52, .6, .7, .8, .9, 1.])
    print("   from-to:  " + " ".join("%4.2f" % x for x in b[1:]))
    for k in range(2, 8):
        n = 4000000; h = np.histogram(np.linalg.norm(drawn(k, n), axis=1), b)[0]
        print("   round %d:  " % k + " ".join("%4.2f" % x for x in h / n / (b[1:] ** 3 - b[:-1] ** 3)) + "   (points in the innermost part: %d)" % h[0])
    print("S4. chance that two independently built states are found the same; 1 / that = how many members it acts like")
    for k in (1, 2, 3, 4, 6, 8, 12):
        a, b = states(k, 400000), states(k, 400000); c = (np.abs((a.conj() * b).sum(1)) ** 2).mean(); pr = np.r_[.5 ** np.arange(1, k + 1), .5 ** k]
        print("   round %2d: %.4f -> acts like %.3f (exact %.3f); an evenly filled one: %d; by a different count (entropy): %.2f"
              % (k, c, 1 / c, 1 / (pr ** 2).sum(), k + 1, 2 ** -(pr * np.log2(pr)).sum()))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6)); K = np.arange(1, 11); pr = lambda k: np.r_[.5 ** np.arange(1, k + 1), .5 ** k]
    ax[0].bar(np.arange(1, 9), .5 ** np.arange(1, 9), color="#2b5c8a"); ax[0].set_yscale("log", base=2); ax[0].set_xlabel("middle, newest first"); ax[0].set_ylabel("average share"); ax[0].set_title("Scale inside: every step is half the last,\nand no step stands out", fontsize=11)
    ax[1].plot(K, K + 1, "--", color="gray", label="members really there"); ax[1].plot(K, [1 / (pr(k) ** 2).sum() for k in K], "o-", color="#b5482f", label="members it acts like"); ax[1].axhline(3, color="k", lw=.8, ls=":"); ax[1].set_ylim(1.5, 6.5); ax[1].set_xlabel("round"); ax[1].set_title("Two built states compared:\nit acts like three, however long you go on", fontsize=11); ax[1].legend(frameon=False)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(fn, dpi=130)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
