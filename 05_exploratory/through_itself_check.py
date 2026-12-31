#!/usr/bin/env python3
"""
through_itself_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31), asked why a whole cannot just sit still: "I think It can run
forward and backwards through itself".
usage: python3 through_itself_check.py        No marks were written: algebra, checked (known: these numbers are power-associative at every size).
"""
import numpy as np
from triad_chain_checks import conj, mul

rng = np.random.default_rng(3)


def unit(n): x = rng.normal(size=n); return x / np.linalg.norm(x)


def run(x, t):
    """x taken t times, any real t: a turn in the plane of 1 and x's own direction."""
    a = np.arccos(np.clip(x[0], -1, 1)); d = x.copy(); d[0] = 0; d /= np.linalg.norm(d); y = np.sin(t * a) * d; y[0] = np.cos(t * a); return y


def main():
    print("largest error over 50 random wholes")
    print("parts  7 forward then 7 back,      through something else: forward by x, back by its inversion   both ways at once: anything left but a plain number")
    for n in (2, 4, 8, 16, 32, 64):
        A = B = C = 0.
        for _ in range(50):
            x, y = unit(n), unit(n); z = x
            for _ in range(7): z = mul(z, x)
            assert np.allclose(z, run(x, 8))
            for _ in range(7): z = mul(z, conj(x))
            A = max(A, np.abs(z - x).max()); B = max(B, np.linalg.norm(mul(mul(y, x), conj(x)) - y)); C = max(C, np.abs((run(x, 2.3) + run(x, -2.3))[1:]).max())
        print("%5d  through itself: %.0e        %.0e %50.0e" % (n, A, B, C))
    print("both ways at once, equal shares: x^t + x^-t = 2 cos(t a): it stays in one place and only swells and fades (a standing wave)")
    x = unit(16); a = np.arccos(x[0]); print("   16 parts, t from 0 in quarter rounds:", [round(float((run(x, q * np.pi / 2 / a) + run(x, -q * np.pi / 2 / a))[0]), 6) + 0. for q in range(5)])


if __name__ == "__main__":
    main()
