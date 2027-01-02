#!/usr/bin/env python3
"""
four_spirals_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "sounds like we would need two more spirals to get 1/4. I guess if it
were 3 dimensional maybe the other side has two more since no one is crucified in 2 dimensions."
Only the INWARD part of each spiral is used (the round parts cancel far off). It is taken to spread evenly over all directions there are: strength
1/r on a page, 1/r^2 in space. Two more eyes: the same pair given a quarter turn about the upright. Known in advance: Gauss's law.
Two readings of "the force": A, the push on something carried by the run (its change of speed); B, the inward run itself.
usage: python3 four_spirals_check.py        No marks were written.
"""
import numpy as np
from spiral_check import EYE

w, y0 = abs(EYE[0]), EYE[1]
TWO = np.array([[-w, y0, 0], [w, y0, 0]]); FOUR = np.vstack([TWO, [[0, y0, -w], [0, y0, w]]]); FLAT4 = np.vstack([TWO, [[-w, y0 - 2 * w, 0], [w, y0 - 2 * w, 0]]])


def run(y, eyes, dim):
    d = np.array([0, y, 0]) - eyes; r = np.linalg.norm(d, axis=1); return -(d[:, 1] / r ** dim).sum()


def main():
    print("on the upright; 'twice as far' is measured from the eyes, far off (200 -> 400)")
    for nm, e, dim in (("page, two spirals", TWO, 2), ("page, four spirals", FLAT4, 2), ("space, two spirals", TWO, 3), ("space, four spirals", FOUR, 3)):
        h = 1e-4; A = lambda y: abs(run(y, e, dim) * (run(y + h, e, dim) - run(y - h, e, dim)) / (2 * h)); B = lambda y: abs(run(y, e, dim)); c = e[:, 1].mean()
        print("  %-20s A push on what is carried: 1/%.2f    B the run itself: 1/%.2f    B at the head %.3f" % (nm, A(c + 200) / A(c + 400), B(c + 200) / B(c + 400), B(.6136)))
    q = np.linspace(0, 2 * np.pi, 9)[:-1]
    for nm, e in (("two", TWO), ("four", FOUR)):
        v = []
        for a in q: d = np.array([2 * np.cos(a), y0, 2 * np.sin(a)]) - e; v.append(np.linalg.norm((d / np.linalg.norm(d, axis=1)[:, None] ** 3).sum(0)))
        print("  space, %s: unevenness going round the upright at distance 2: %.1f%%" % (nm, 100 * (max(v) - min(v)) / np.mean(v)))


if __name__ == "__main__":
    main()
