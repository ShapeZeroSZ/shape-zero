#!/usr/bin/env python3
"""
root_two_proof.py -- EXPLORATORY, not part of the model. Machine check of the steps in ROOT_TWO_PROOF.md.
Claim (the owner's prediction): in the doubling (p + q l)(r + s l) = (p r - s* q) + (s p + q r*) l, the largest |xy| / (|x||y|) is exactly sqrt2 ^ (k - 3) at 2^k
parts, k >= 3.       usage: python3 root_two_proof.py
"""
import numpy as np
from triad_chain_checks import mul


def main():
    e = np.eye(8); a, c, b = e[1], e[2], e[4]; d = -mul(mul(a, c), b); ok = lambda x, y: np.array_equal(x, y)
    print("start, 8 parts: a, b, c, d are single keys, d = key", int(np.flatnonzero(d)[0]), "; ac = db:", ok(mul(a, c), mul(d, b)), "; da = cb:", ok(mul(d, a), mul(c, b)))
    i, j, k4 = np.eye(4)[1:]; print("the same start at 4 parts fails:", not any(np.array_equal(mul(i, j), mul(s * x, k4)) and np.array_equal(mul(s * x, i), mul(j, k4)) for x in np.eye(4)[1:] for s in (1, -1)), "(there d would have to be the plain 1, which is not allowed)")
    for k in range(3, 10):
        P, Q = mul(a, c), mul(d, a); s = float(np.sqrt((P @ P) / ((a @ a) * (c @ c))))
        print("%4d parts: ac = db %s, da = cb %s, all without a plain part %s, needed right angles %s; stretch squared %g = 2^%d" % (2 ** k, ok(P, mul(d, b)), ok(Q, mul(c, b)), all(v[0] == 0 for v in (a, b, c, d)), (a @ c, d @ b, d @ a, c @ b) == (0, 0, 0, 0), s * s + 0., k - 3)); assert round(s * s) == 2 ** (k - 3) and P @ P == Q @ Q
        a, b, c, d = np.r_[a, b], np.r_[b, -a], np.r_[c, d], np.r_[d, -c]
    g = np.linspace(0, np.pi / 2, 401); A, B = np.meshgrid(g, g); print("upper half, the one inequality used: largest cos^2(u - v) + sin^2(u + v) = %.12f (at 45, 45 degrees)" % (np.cos(A - B) ** 2 + np.sin(A + B) ** 2).max())


if __name__ == "__main__":
    main()
