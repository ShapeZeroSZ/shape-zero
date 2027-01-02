#!/usr/bin/env python3
"""
always_missing_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "after having a new whole I'm missing
the 2 and have to keep adding it but the act of adding it creates a new 1".

Compared with the side and diagonal numbers of the Greeks (Theon of Smyrna, 2nd century): start with side 1, diagonal 1;
new side = side + diagonal, new diagonal = 2 sides + diagonal. For a true square, diagonal^2 = 2 side^2.
usage: python3 always_missing_check.py        No marks were written: exact whole-number arithmetic.
"""
from math import isqrt


def main():
    s, d = 1, 1; ok = True
    print(" step        side    diagonal   diagonal/side     diagonal^2 - 2 side^2")
    for k in range(1, 201):
        gap = d * d - 2 * s * s; ok &= gap == (-1) ** k
        if k <= 8: print("%5d %11d %11d   %.10f   %+d" % (k, s, d, d / s, gap))
        s, d = s + d, 2 * s + d
    print("off by exactly 1, with the sign flipping every time, for 200 steps:", ok)
    print("any side up to 100000 for which it is off by 0:", any(isqrt(2 * n * n) ** 2 == 2 * n * n for n in range(1, 100001)))
    print("the step [side, diagonal] -> [side + diagonal, 2 side + diagonal] has sign", 1 * 1 - 1 * 2, "(a mirror, as in triad_chain_checks.py part 9)")


if __name__ == "__main__":
    main()
