#!/usr/bin/env python3
"""
drawing_check.py -- EXPLORATORY, not part of the model. The owner's drawing (2026-12-31): 0 above, 1 below, a line; a
cross; keep doubling the lines to a circle; flip it sideways and repeat to a sphere; mirror it, which gives a
new 0 and 1 made of spheres; begin again.
  1  how far must the lines be doubled before flipping sideways fills the sphere?
  2  is the mirror really the only move left?
  3  what does one full round add?  (each round: cos(t) |0> x + e^(i phi) sin(t) |1> x')
usage: python3 drawing_check.py [picture.png]
No marks were written: these are checks of a construction.
"""
import itertools
import sys
import numpy as np


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == 0 else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def reach(angle, cap=20000):
    """Points reached from 0 (the pole) by turning in the page and turning sideways, both by `angle`."""
    pts = {(0., 0., 1.)}; new = [np.array([0, 0, 1.])]; M = [rot(0, angle), rot(1, angle)]
    while new and len(pts) < cap:
        nxt = []
        for p in new:
            for m in M:
                q = np.round(m @ p, 9) + 0.; k = tuple(q)
                if k not in pts: pts.add(k); nxt.append(q)
        new = nxt
    return np.array(list(pts)), not new


def rounds(k):
    """2k + 1 mutually perpendicular lines on k yes/no choices."""
    X, Y, Z, I = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex), np.eye(2)
    def kr(L):
        o = np.eye(1)
        for m in L: o = np.kron(o, m)
        return o
    return [kr([Z] * i + [P] + [I] * (k - 1 - i)) for i in range(k) for P in (X, Y)] + [kr([Z] * k)]


def main():
    rng = np.random.default_rng(0); T = rng.normal(size=(1500, 3)); T /= np.linalg.norm(T, axis=1)[:, None]
    print("1. double the lines, then flip sideways and repeat")
    for name, lines, a in (("the line", 1, np.pi), ("the cross", 2, np.pi / 2), ("doubled once more", 4, np.pi / 4)):
        P, closed = reach(a); gap = np.degrees(np.arccos(np.clip((T @ P.T).max(1), -1, 1)).max())
        print("   %-18s %d line(s): %s points%s, largest hole %.1f degrees" % (name, lines, len(P), ", and it stops there" if closed else " and still growing", gap))
    print("   the circle by doubling alone: 2^k lines, never all of it; after 10 doublings the gap is %.3f degrees" % (180 / 2 ** 10))
    print("2. sign of the mirror (sphere to its opposite) %+d, of any turn %+d" % (round(np.linalg.det(-np.eye(3))), round(np.linalg.det(rot(0, .7) @ rot(1, 1.3)))))
    print("3. rounds: states, mutually perpendicular lines (checked)")
    for k in range(1, 6):
        G = rounds(k); N = 2 ** k
        ok = all(np.allclose(a @ a, np.eye(N)) for a in G) and all(np.allclose(a @ b + b @ a, 0) for a, b in itertools.combinations(G, 2))
        print("   %d round(s): %2d states, %2d lines, %s" % (k, N, len(G), ok))
    print("4. room inside: most lines all at right angles to each other, and a try at one more")
    for k in (1, 2):
        N = 2 ** k; G = rounds(k); H = [np.zeros((N, N), complex) for _ in range(N * N)]; q = 0
        for a in range(N):
            for b in range(a, N):
                for z in ((1,) if a == b else (1, 1j)): H[q][a, b] += z; H[q][b, a] += np.conj(z); H[q] = H[q] / (1 + (a == b)); q += 1
        A = np.array([np.concatenate([(h @ g + g @ h).ravel() for g in G]) for h in H]).T; A = np.vstack([A.real, A.imag])
        print("   %d round(s): %d fit; directions left for another: %d" % (k, len(G), N * N - np.linalg.matrix_rank(A, tol=1e-9)))
    print("5. inside points: two joined spheres, each seen alone")
    w = 0
    for _ in range(500):
        z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); z /= np.linalg.norm(z); P = rounds(1)
        d = [np.linalg.norm([np.trace(r @ p).real for p in P]) for r in (z @ z.conj().T, z.T @ z.conj())]
        w = max(w, abs(d[0] - d[1]), abs(d[0] - np.sqrt(max(0, 1 - 4 * abs(np.linalg.det(z)) ** 2))))
    print("   both sit at the same depth, sqrt(1 - joining^2), to %.0e; on the skin only when not joined" % w)


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 7.2)); th = np.linspace(0, 2 * np.pi, 200); blue, red = "#2b5c8a", "#b5482f"
    def flat(i, t, n):
        ax = fig.add_subplot(2, 4, i); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45); ax.set_title(t, fontsize=11)
        for a in np.arange(n) * np.pi / max(n, 1): ax.plot([np.sin(a), -np.sin(a)], [np.cos(a), -np.cos(a)], color=blue, lw=1.4 if n < 9 else .7)
        ax.text(0, 1.12, "0", ha="center", fontsize=14); ax.text(0, -1.36, "1", ha="center", fontsize=14)
    flat(1, "1. A line from 0 to 1", 1); flat(2, "2. A cross", 2); flat(3, "3. Keep doubling", 8); flat(4, "4. A full circle", 90)
    def solid(i, t, lim=1.05):
        ax = fig.add_subplot(2, 4, i, projection="3d"); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1)); ax.view_init(14, 35); ax.set_title(t, fontsize=11)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim); return ax
    def full(ax, c, r, col, k):                          # lines through the middle, filling the whole inside
        for a in np.arange(k) * np.pi / k:
            for b in np.arange(k) * np.pi / k:
                d = r * np.array([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)]); ax.plot(*[[c[i] - d[i], c[i] + d[i]] for i in range(3)], color=col, lw=.45)
    ax = solid(5, "5. Flip sideways, repeat")
    for a in (0, np.pi / 3, 2 * np.pi / 3):
        for b in np.arange(16) * np.pi / 16: d = np.array([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)]); ax.plot(*[[-x, x] for x in d], color=blue, lw=.6)
    full(solid(6, "6. Filled right through"), (0, 0, 0), 1, blue, 26)
    ax = solid(7, "7. No room left: it splits", 1.25); full(ax, (0, 0, .75), .55, blue, 20); full(ax, (0, 0, -.75), .55, red, 20); ax.plot([0, 0], [0, 0], [-.2, .2], color="k", lw=1.5)
    ax.text(0, 0, 1.42, "0", ha="center", fontsize=14); ax.text(0, 0, -1.62, "1", ha="center", fontsize=14)
    ax = solid(8, "8. Begin again, with spheres", 1.25)
    for j in range(8): a = j * np.pi / 4; full(ax, (0, np.sin(a), np.cos(a)), .3, blue if j < 4 else red, 9)
    ax.view_init(8, 12); fig.tight_layout(); fig.savefig(fn, dpi=130)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
