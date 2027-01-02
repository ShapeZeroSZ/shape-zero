#!/usr/bin/env python3
"""
crossed_wheels_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "Does the weird wheel in Ezekiel help at all? It sounds like four arrangements
of our wheel." Read as: a wheel in the middle of a wheel = two wheels crossing at right angles, each able to go both ways (four ways in all).
A page with a turn in it is a direction on a sphere (up = no, down = yes). What can it reach?
EXPECTED, from known geometry, committed before the run:
  one wheel: only a circle.  Two crossed: the whole sphere.  Two crossed, clicking in quarter turns: 24 positions of the whole, 6 directions.
  Two crossed, clicking in eighth turns: no end to the positions, the sphere is filled as finely as one likes.
usage: python3 crossed_wheels_check.py
"""
import numpy as np


def wheel(axis, t):
    c, s = np.cos(t), np.sin(t); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) if axis else np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def clicks(t, axes, most):
    G = [wheel(a, s * t) for a in axes for s in (1, -1)]; seen = {tuple(np.round(np.eye(3).ravel(), 6) + 0.0)}; new = [np.eye(3)]
    while new and len(seen) < most:
        nx = []
        for M in new:
            for g in G:
                Q = g @ M; k = tuple(np.round(Q.ravel(), 6) + 0.0)
                if k not in seen: seen.add(k); nx.append(Q)
        new = nx
    return np.array(list(seen)).reshape(-1, 3, 3), not new


if __name__ == "__main__":
    r = np.random.default_rng(0); up = np.array([0, 0, 1.0]); far = r.normal(size=(2000, 3)); far /= np.linalg.norm(far, axis=1)[:, None]
    gap = lambda P: np.degrees(np.arccos(np.clip((far @ P.T).max(1), -1, 1))).max()
    one = np.array([wheel(0, a) @ up for a in np.linspace(0, 2 * np.pi, 720)]); two = np.array([wheel(0, a) @ wheel(1, b) @ up for a in np.linspace(0, 2 * np.pi, 180) for b in np.linspace(0, 2 * np.pi, 180)])
    print("smooth, one wheel: some direction is %.0f degrees out of reach; two crossed: %.1f" % (gap(one), gap(two)))
    for nm, t in (("quarter", np.pi / 2), ("eighth", np.pi / 4)):
        for axes in ((0,), (0, 1)):
            for most in ((100, 1000, 10000, 60000) if t < 1 and len(axes) == 2 else (100,)): M, end = clicks(t, axes, most); P = np.unique(np.round(M @ up, 5), axis=0); print("clicks of a %s turn, %d wheel(s): positions %s%d, directions %d, farthest direction missed by %.1f degrees" % (nm, len(axes), "" if end else "at least ", len(M), len(P), gap(P)))
