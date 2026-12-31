#!/usr/bin/env python3
"""
six_orders_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "I'm pretty sure there's 6 arrangements of 0,1,2 which would look for and
expect different things. Backwards would be 1,0,2 if we're doubling the other direction."
An arrangement a,b,c is read: start from a, then b, expect c.
usage: python3 six_orders_check.py        No marks were written: known algebra and geometry, checked.
"""
import itertools
import numpy as np
from triad_chain_checks import table


def main():
    T = table(4); cross = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0]], float); fish = np.array([[np.cos(a), np.sin(a), 0] for a in np.radians([90, 210, 330])])
    D = lambda P: np.linalg.norm(P[:, None] - P[None], axis=2)
    print("order   clock    expects   fits the cross (0, 1 opposite, 2 between)   fits the three equals")
    for o in itertools.permutations(range(3)):
        a, b, c = o; w = T[a + 1, b + 1, c + 1]; f = [np.allclose(D(P), D(P)[np.ix_(o, o)]) for P in (cross, fish)]
        print("%d,%d,%d   %-8s %d %20s %40s" % (a, b, c, "forward" if w > 0 else "backward", c, *f))
    v = lambda s: np.array([2 * (s[0].conj() * s[1]).real, 2 * (s[0].conj() * s[1]).imag, abs(s[0]) ** 2 - abs(s[1]) ** 2])
    for d in (0, 90, 180, 40): s = np.array([1, np.exp(1j * np.radians(d))]) / np.sqrt(2); r = s[::-1]; m = lambda z: round(float(np.degrees(np.arctan2(v(z)[1], v(z)[0]))) + 0., 6); print("the 2 with turn %3d: swap 0 and 1 and its turn is %g" % (d, m(r)))


if __name__ == "__main__":
    main()
