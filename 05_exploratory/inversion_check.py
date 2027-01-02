#!/usr/bin/env python3
"""
inversion_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "It's not a new set, it's an inversion
added because it's doubling a whole".

Rule read: next = a whole and its inversion, blended. For a state x of size 1 the inversion is the one that undoes it,
x^-1 = x* (the mirror of the chain's rule).
  1  are the inversion and the mirror the same thing, at every size?
  2  where do a whole and its inversion touch (x = x^-1)?
  3  does the inversion really undo: x^-1 (x y) = y ?
  4  the shares, laid evenly each round as in texture_check.py: ranked or alike? what does it act like?
usage: python3 inversion_check.py        No marks were written: these are checks.
"""
import numpy as np
from triad_chain_checks import conj, mul, unit

rng = np.random.default_rng(0)


def main():
    print("parts   mirror x* is the inversion   touching points   inversion undoes: worst | x^-1 (x y) - y |")
    for n in (1, 2, 4, 8, 16, 32):
        one = np.eye(n)[0]; inv = max(np.linalg.norm(mul(conj(x), x) - one) for x in (unit(n) for _ in range(200)))
        C = np.array([conj(e) for e in np.eye(n)]).T; fixed = n - np.linalg.matrix_rank(C - np.eye(n))     # fixed directions: 1 means only +1, -1
        und = max(np.linalg.norm(mul(conj(x), mul(x, y)) - y) for x, y in ((unit(n), unit(n)) for _ in range(200)))
        print("%5d   %-26s   %-15s   %.0e%s" % (n, "yes, to %.0e" % inv, "+1 and -1 only" if fixed == 1 else "more", und, "" if und < 1e-9 else "   FAILS"))
    print("4. average shares when each round blends the whole with its inversion, all parts laid evenly")
    m = 200000; p = np.ones((m, 1)); q = np.ones((m, 1))
    for k in range(1, 6):
        def step(p):
            n = p.shape[1]; c = rng.uniform(size=(m, 1)); r = p[rng.permutation(m)]                          # the other half: a state of the same kind, inverted
            return np.hstack([p * c, r * (1 - c)])
        p, q = step(p), step(q); s = p.mean(0)
        a, b = (np.sqrt(v) * np.exp(2j * np.pi * rng.uniform(size=v.shape)) for v in (p, q)); o = (np.abs((a.conj() * b).sum(1)) ** 2).mean()
        print("   round %d: %2d members, shares from %.4f to %.4f; acts like %.2f" % (k, len(s), s.min(), s.max(), 1 / o))


if __name__ == "__main__":
    main()
