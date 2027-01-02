#!/usr/bin/env python3
"""
central_pull_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "Looks like its supposed to be a model for light or mass so it's why I
wondered about the central pull because that might make a difference in the force".
  1  the two whirls of spiral_physics_check.py, with a third, purely inward pull of strength q added at the crossing or midway between the eyes
  2  light and mass: a state read as amount and direction. What is left, amount^2 - direction^2, is mass^2 (known).
usage: python3 central_pull_check.py        No marks were written: measurements. The central pull is ADDED BY HAND.
"""
import numpy as np
from spiral_check import EYE, G
from spiral_physics_check import flow

S = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


def push(y, q, c, h=1e-5):
    f = lambda z: flow(np.zeros(1), np.array([z]))[1][0] - q * (z - c) / ((z - c) ** 2)
    return f(y) * (f(y + h) - f(y - h)) / (2 * h)


def main():
    print("1. push down the upright above the head, without and with a central pull (each whirl draws in with %.3f)" % G)
    for nm, c in (("at the crossing", 0.), ("midway between the eyes", EYE[1])):
        for q in (0., 2 * G, 10 * G):
            Y = np.array([.6136, 2., 8., 80., 800.]); P = -np.array([push(y, q, c) for y in Y]); d = Y - c; e = 1e-3
            pw = (np.log(push(800 * (1 + e), q, c) / push(800 * (1 - e), q, c)) / np.log((800 * (1 + e) - c) / (800 * (1 - e) - c)))
            print("   %-24s q = %5.2f: at %s -> %s   far off, power of distance %.2f" % (nm, q, Y.tolist()[:4], " ".join("%.2e" % x for x in P[:4]), pw))
    v = lambda *p: np.array([sum(np.vdot(a, m @ a).real for a in p) for m in S]); m2 = lambda w: w[0] ** 2 - (w[1:] ** 2).sum()
    two = lambda t: (np.array([1, 0], complex), np.array([np.cos(np.radians(t) / 2), np.sin(np.radians(t) / 2)], complex))
    print("2. one alone: mass %.0e" % np.sqrt(abs(m2(v(two(0)[0])))))
    for t in (0, 30, 90, 150, 180): w = v(*two(t)); print("   two together, heading %3d degrees apart: amount %.2f, mass %.3f, still moving on at %.3f of light's speed" % (t, w[0], np.sqrt(max(0, m2(w))), np.linalg.norm(w[1:]) / w[0]))


if __name__ == "__main__":
    main()
