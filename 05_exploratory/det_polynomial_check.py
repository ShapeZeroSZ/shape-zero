#!/usr/bin/env python3
"""
det_polynomial_check.py -- part of the base, not yet joined to the model. POST-HOC, after J2's run (2027-01-02): not a pre-registered test.
J2 (stretch_ceiling_check.py) found |det L_a| = (1 - 4t^2)^2 at the model's 12,000 points, with t^2 = (u3 - u1^2)(1 - u3 - u2^2) - (u4 - u1 u2)^2 in the
model's invariants u = (Re a, Re q, |p|^2, p.q). Only afterwards was that set beside 03_current/LADDER_TWO.md section 5, which says, with no script in the
repository behind it: "det(L_a) is a degree-6 polynomial in the invariants with 33 nonzero integer coefficients (64, -64, 32, -40, all multiples of 8)".
This expands (1 - 4t^2)^2 exactly, in whole numbers, and checks it against the model's own Lmat at 200 random points. Two polynomials in the four invariants
that give |det L_a| across the domain, which has an inside, are the same polynomial.
usage: python3 det_polynomial_check.py        (under a second)
"""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "04_scripts" / "session"))
import d16_spectrum_v2 as d16                         # noqa: E402  the model's D16 spectrum


def poly(terms): return {k: v for k, v in terms.items() if v}      # a polynomial in u1..u4: {powers: whole-number coefficient}
def scale(c, p): return {k: c * v for k, v in p.items()}
def value(p, u): return sum(v * np.prod([x ** e for x, e in zip(u, k)]) for k, v in p.items())


def add(*ps):
    r = defaultdict(int)
    for p in ps:
        for k, v in p.items(): r[k] += v
    return poly(r)


def times(a, b):
    r = defaultdict(int)
    for ka, va in a.items():
        for kb, vb in b.items(): r[tuple(x + y for x, y in zip(ka, kb))] += va * vb
    return poly(r)


def written(p):
    term = lambda k: " ".join("u%d%s" % (i + 1, "^%d" % e if e > 1 else "") for i, e in enumerate(k) if e)
    return " ".join("%s %d%s" % ("-" if v < 0 else "+", abs(v), " " + term(k) if any(k) else "") for k, v in sorted(p.items(), key=lambda kv: (sum(kv[0]), kv[0][::-1])))


def main():
    one = {(0, 0, 0, 0): 1}; u1, u2, u3, u4 = ({tuple(int(i == j) for i in range(4)): 1} for j in range(4))
    t2 = add(times(add(u3, scale(-1, times(u1, u1))), add(one, scale(-1, u3), scale(-1, times(u2, u2)))),
             scale(-1, times(add(u4, scale(-1, times(u1, u2))), add(u4, scale(-1, times(u1, u2))))))
    D = add(one, scale(-4, t2)); det = times(D, D); vals = sorted(set(det.values())); deg = max(map(sum, det))
    print("1 - 4t^2 = %s   (%d terms, degree %d)" % (written(D), len(D), max(map(sum, D))))
    print("(1 - 4t^2)^2: degree %d, %d nonzero whole-number coefficients, taking the values %s" % (deg, len(det), vals))
    eights = all(v % 8 == 0 for k, v in det.items() if any(k))
    print("LADDER_TWO.md section 5's words: degree 6: %s; 33 coefficients: %s; 64, -64, 32 and -40 among them: %s; all multiples of 8: %s, the constant term being %d"
          % (deg == 6, len(det) == 33, all(x in vals for x in (64, -64, 32, -40)), "all but the constant term" if eights else "no", det[(0, 0, 0, 0)]))
    rng = np.random.default_rng(5); A = rng.normal(size=(200, 16)); A /= np.linalg.norm(A, axis=1, keepdims=True)
    miss = max(abs(abs(np.linalg.det(d16.Lmat(a))) - value(det, d16.invs(a))) for a in A)
    print("against the model's Lmat at 200 random points: largest miss in |det L_a| %.1e" % miss)


if __name__ == "__main__":
    main()
