#!/usr/bin/env python3
"""
square_rule_check.py -- EXPLORATORY, not part of the model. Is settling by the SQUARE of the size the only rule that keeps the whole whole?  Proof: SQUARE_RULE.md
Checked here on a grid: amounts (sizes squared) k/N. Unknown: the chance g(k/N) of an answer with that amount. Demands: g(0) = 0 and chances add to 1 for every split.
EXPECTED, from the proof, committed before the run:  split in two only: about N/2 free choices are left.  Split in three: none, and g(k/N) = k/N.
usage: python3 square_rule_check.py
"""
import numpy as np


def demands(N, parts):
    rows = [np.eye(N + 1)[0]]; rhs = [0.0]
    for a in range(N + 1):
        for b in range(a, N - a + 1):
            c = N - a - b
            if parts == 2 and a: continue
            r = np.zeros(N + 1); r[a] += 1; r[b] += 1; r[c] += 1; rows.append(r); rhs.append(1.0)
    return np.array(rows), np.array(rhs)


if __name__ == "__main__":
    for N in (12, 60, 120):
        for parts in (2, 3):
            A, y = demands(N, parts); g, *_ = np.linalg.lstsq(A, y, rcond=None); free = N + 1 - np.linalg.matrix_rank(A)
            print("N = %3d, split in %d: free choices left %2d%s" % (N, parts, free, "" if free else "; chance = amount, worst miss %.0e" % np.abs(g - np.arange(N + 1) / N).max()))
    f = lambda t: 3 * t ** 2 - 2 * t ** 3; print("another rule, 3t^2 - 2t^3: split 0.3 + 0.7 adds to %.3f; split 0.2 + 0.3 + 0.5 adds to %.3f" % (f(.3) + f(.7), f(.2) + f(.3) + f(.5)))
