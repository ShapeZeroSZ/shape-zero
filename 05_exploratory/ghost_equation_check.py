#!/usr/bin/env python3
"""
ghost_equation_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31), of the ghost: "It's for the equation we had before".
    next = cos(t) old + sin(t) (inversion of old) l,    l a new direction each time, l^2 = -1
Is the old self still in it, and how much of it?
usage: python3 ghost_equation_check.py        No marks were written: algebra, checked.
"""
import numpy as np
from triad_chain_checks import conj, mul


def main():
    rng = np.random.default_rng(1); first = rng.normal(size=2); first /= np.linalg.norm(first); x = first; c = s = np.sqrt(.5)
    print("parts  whole  size of the very first self   its direction kept   l turned twice")
    for n in range(1, 7):
        old = x; x = np.r_[c * old, s * conj(old)]; l = np.zeros(len(x)); l[len(old)] = 1; f = x[:2]
        up = np.r_[old, 0 * old]; turn = mul(mul(up, l), l)
        print("%5d  %.3f  %.6f = 1/sqrt2^%d %s        %s                 minus itself: %s" % (len(x), np.linalg.norm(x), np.linalg.norm(f), n, np.isclose(np.linalg.norm(f), .5 ** (n / 2)), np.allclose(f / np.linalg.norm(f), first), np.allclose(turn, -up)))
        assert np.isclose(up @ mul(up, l), 0)
    print("a quarter turn by l is at right angles to the old self at every step: yes (asserted)")


if __name__ == "__main__":
    main()
