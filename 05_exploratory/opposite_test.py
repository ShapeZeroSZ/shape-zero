#!/usr/bin/env python3
"""
opposite_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "what's opposite of each point says what it's negative is".
The wheel of wheel_test.py: 12 characters, each an arrangement that goes on yes or the same one that goes on no (its negative), three workers each (left, own, right).
  OPPOSITE   each character faces its negative across the wheel, 6 places away.     BESIDE  each stands next to its negative.     ANY  characters shuffled freely.
The three workers of a character stay together in every case. Count: how many of the 256 rules one single turn can do.
PREDICTIONS, committed before any run.
  OPPOSITE wheels do all 256 in one turn more often than BESIDE wheels, and do more rules on average. Whether they beat ANY is not known to this side.
  HALF-TURN  (true by how it is built) on an OPPOSITE wheel, moving every mark to the place across, and starting there, does the same job for pages with yes and no changed over. 200 of 200.
usage: python3 opposite_test.py
"""
import numpy as np
from row_computes_test import IN, TURN
from select_test import NO, YES
from wheel_test import turns


def wheel(ch): return [(e, w, i) for e, w in ch for i in range(3)]


def make(kind, r):
    es = [int(v) for v in r.permutation(6)]; f = [int(v) for v in r.integers(0, 2, 6)]
    if kind == "OPPOSITE": return list(zip(es, f)) + [(e, 1 - v) for e, v in zip(es, f)]
    if kind == "BESIDE": return [c for e, v in zip(es, f) for c in ((e, v), (e, 1 - v))]
    c = [(e, v) for e in range(6) for v in (0, 1)]; return [c[j] for j in r.permutation(12)]


def page(W, marks, x):
    q = NO
    for (e, want, i), m in zip(W, marks):
        if m and x[i] == want: q = int(TURN[q][e])
    return q


def main():
    r = np.random.default_rng(0)
    for kind in ("OPPOSITE", "BESIDE", "ANY"): N = [turns(wheel(make(kind, r)), 1)[0] for _ in range(1000)]; print("%-9s 1,000 wheels, one turn: all 256 in %3d; average %.0f, lowest %d" % (kind, sum(v == 256 for v in N), np.mean(N), min(N)), flush=True)
    ok = 0
    for _ in range(200):
        W = wheel(make("OPPOSITE", r)); m = [int(v) for v in r.integers(0, 2, 36)]; A = W[18:] + W[:18]; ok += all(page(W, m, x) == page(A, m, tuple(1 - v for v in x)) for x in IN)
    print("HALF-TURN: the same job with yes and no changed over: %d of 200" % ok)


if __name__ == "__main__":
    main()
