#!/usr/bin/env python3
"""
shared_middle_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): the spheres "don't separate, they
would be connected in the middle and the doubling after that would eventually overlap the spheres to fill in
all the space again".

Read exactly: a sphere = all blends of two wholly distinct things. Take many spheres that share one point, the middle M.
The states of THREE wholly distinct things M, 0, 1 are checked against that description. (Known: complex projective plane.)
  1  does every state lie on a sphere through the middle, and on only one?
  2  do two of those spheres meet anywhere else? do any two spheres at all meet, and in how many points?
  3  what do the spheres themselves form?
  4  turns: of one sphere, of the filled whole, and of the whole with the middle held
usage: python3 shared_middle_check.py [picture.png]        No marks were written: this identifies a shape.
"""
import sys
import numpy as np

rng = np.random.default_rng(0)
cu = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)
unit = lambda v: v / np.linalg.norm(v)
M = np.array([1, 0, 0], complex)


def rank_c(*v):
    return np.linalg.matrix_rank(np.array(v), tol=1e-9)


def main():
    one, other, meet = 0, 0, 0
    for _ in range(500):
        s = cu(3); far = unit(np.array([0, s[1], s[2]]))                 # the far point of the sphere through M and s
        one += rank_c(M, far, s) == 2                                     # s is a blend of M and far
        t = unit(cu(3) * [0, 1, 1]); other += rank_c(M, t, s) == 2        # does another sphere through M contain it?
        A, B = cu(2, 3), cu(2, 3)                                         # two arbitrary spheres: blends of A's, of B's
        null = 4 - rank_c(*A, *B); meet += null == 1
    print("1. states on a sphere through the middle: %d of 500; also on a second, random one: %d" % (one, other))
    print("2. two spheres picked anywhere meet in exactly one point: %d of 500; two through the middle meet only there" % meet)
    print("3. each sphere through the middle has one far point, a blend of 0 and 1: so the spheres form a sphere themselves")
    def turns(n, hold=None):
        G = []
        for i in range(n):
            for j in range(i, n):
                m = np.zeros((n, n), complex)
                if i == j:
                    if i: m[0, 0], m[i, i] = 1j, -1j; G.append(m)
                else:
                    a = m.copy(); a[i, j], a[j, i] = 1, -1; b = m.copy(); b[i, j] = b[j, i] = 1j; G += [a, b]
        if hold is None: return len(G)
        off = np.array([np.r_[(g @ hold - np.vdot(hold, g @ hold) * hold).real, (g @ hold - np.vdot(hold, g @ hold) * hold).imag] for g in G])
        return len(G) - np.linalg.matrix_rank(off)
    print("4. turns: one sphere %d; the filled whole %d; the whole with its middle held %d, moving the middle %d"
          % (turns(2), turns(3), turns(3, M), turns(3) - turns(3, M)))
    print("   members wholly distinct from each other: one sphere 2, the filled whole 3")


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 3.9)); th = np.linspace(0, 2 * np.pi, 80); blue, red = "#2b5c8a", "#b5482f"
    for i, (k, t) in enumerate(((1, "1. Full: it splits,\nstill joined in the middle"), (2, "2. Double"), (4, "3. Double again:\nthey overlap"), (16, "4. All the space\nis filled again")), 1):
        ax = fig.add_subplot(1, 4, i); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-2.15, 2.15); ax.set_ylim(-2.15, 2.15); ax.set_title(t, fontsize=11)
        for j in range(2 * k):
            a = np.pi / 2 - j * np.pi / k; c = np.array([np.cos(a), np.sin(a)]); col = blue if j < k else red
            ax.fill(c[0] + np.cos(th), c[1] + np.sin(th), color=col, alpha=.28 if k < 4 else (.16 if k < 16 else .06), lw=0); ax.plot(c[0] + np.cos(th), c[1] + np.sin(th), color=col, lw=1.1 if k < 16 else .5)
        ax.plot(0, 0, "o", color="k", ms=6, zorder=5)
    fig.tight_layout(); fig.savefig(fn, dpi=130)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
