#!/usr/bin/env python3
"""
bound_reached_check.py -- part of the base; not yet joined to the model. Written for FOUR_DOUBLE_WHEELS_HANDOFF.md (2027-01-01) as a check, coded apart
from four_at_once_test.py, of its claim that the least number of boxes asked at once can always be reached. Here it is done in the box of Wu and Duan
(arXiv 0709.3627, Phys. Rev. A 78, 012303), which has no "ask nothing" slot.

THE BOX for hiding place t of N turns the sign of t: O_t = I - 2|t><t| on C^N. p copies are asked at once, one question each: the pages are
O_t (x) ... (x) O_t applied to one start state on (C^N)^p. The place can be named for certain exactly when the N pages are wholly unlike (their Gram
matrix is the identity). Wu and Duan proved that this needs p >= (N - sqrt N)/2 and wrote that they did not know whether that bound is tight.
four_at_once_test.py reached it with a start state that may also ask nothing; their box has no such slot.

THE START STATE (this side's): with chance q, p different places, every p-set equally likely; with chance 1 - q, a question that tells at most one place
apart: for even p, place 0 asked p times; for odd p, a place j (all equally likely) asked once and place 0 the other p - 1 times. q is set so that the
chance that exactly one of two places is asked an odd number of times is 1/2. Asking one place twice more changes nothing, so p + 2 boxes can do whatever
p can.

PREDICTIONS, committed before any run.
  FORMULA  for every N from 4 to 60, in exact fractions: q lies in [0, 1] at p = the least whole number >= (N - sqrt N)/2 and at one more, so the bound is
           reached for every N from 4 to 60 and for every larger p.
  VECTORS  the start state built on (C^N)^p and asked in every register, at (N, p) = (4, 1), (6, 2), (9, 3), (11, 4), (13, 5), (16, 6), (18, 7), (20, 8):
           length 1 and the pages' Gram matrix the identity, both within 1e-12. (6, 2) is Wu and Duan's own example.
  BELOW    (12, 4) with every 4-set equally likely: pages alike 1/33, best reading 99.78 in a hundred; (32, 4): alike 17/31, best 61.40, as in
           four_at_once_test.py.
  SURE     the most places that 1, 2, ..., 14 boxes at once make sure: 4, 6, 9, 11, 13, 16, 18, 20, 22, 25, 27, 29, 31, 33, as in four_at_once_test.py.
What a pass would mean: reaching the bound does not need the "ask nothing" slot. What it would not: that the lower bound is right (Wu and Duan's proof,
re-derived in four_at_once_test.py), or that this is not already in print (three searches found nothing that settles it).
usage: python3 bound_reached_check.py
"""
import itertools
from fractions import Fraction as Fr
from math import comb
import numpy as np


def c_sets(N, p):
    """The chance that exactly one of two given places is in a random p-set."""
    return Fr(2 * comb(N - 2, p - 1), comb(N, p))


def mix(N, p):
    """q for the start state above, or None if no q in [0, 1] works."""
    cp, c0 = c_sets(N, p), (Fr(0) if p % 2 == 0 else Fr(2, N))
    if cp == c0: return Fr(1) if cp == Fr(1, 2) else None
    q = (Fr(1, 2) - c0) / (cp - c0)
    return q if 0 <= q <= 1 else None


def least(N):
    """The least whole p with p >= (N - sqrt N)/2, that is, with 4p(N - p) >= N(N - 1)."""
    p = 1
    while 4 * p * (N - p) < N * (N - 1): p += 1
    return p


def start(N, p, q=None):
    """The start state: {what each register asks: amplitude}."""
    q = mix(N, p) if q is None else Fr(q); st = {}
    for S in itertools.combinations(range(N), p): st[S] = st.get(S, 0) + np.sqrt(float(q) / comb(N, p))
    rest = [((0,) * p, float(1 - q))] if p % 2 == 0 else [((j,) + (0,) * (p - 1), float(1 - q) / N) for j in range(N)]
    for S, w in rest: st[S] = st.get(S, 0) + np.sqrt(w)
    return st


def pages(N, st):
    """Length of the start state, and the Gram matrix of the N pages O_t(x)...(x)O_t |start>."""
    T = np.array(list(st)); a = np.array(list(st.values()))
    odd = np.stack([(T == t).sum(1) % 2 for t in range(N)], 1)            # is place t asked an odd number of times, per basis state
    P = a[:, None] * (1 - 2 * odd); return float(np.sqrt(a @ a)), P.T @ P


def best(G):
    """The square-root reading of pages with Gram matrix G: its chance of naming the place."""
    w, V = np.linalg.eigh(G); R = (V * np.sqrt(np.clip(w, 0, None))) @ V.T; return float(np.mean(np.diag(R) ** 2))


def main():
    ok = [(N, mix(N, least(N)) is not None, mix(N, least(N) + 1) is not None) for N in range(4, 61)]
    print("FORMULA  N from 4 to 60: reached at the least p for %d of %d, and at one more for %d of %d; least p for N = 6, 11, 12, 32: %s"
          % (sum(a for _, a, _ in ok), len(ok), sum(b for _, _, b in ok), len(ok), [least(N) for N in (6, 11, 12, 32)]))
    for N, p in ((4, 1), (6, 2), (9, 3), (11, 4), (13, 5), (16, 6), (18, 7), (20, 8)):
        n, G = pages(N, start(N, p)); print("VECTORS  N = %2d, p = %d: q = %-7s least p %d; basis states used %7d; length - 1 = %.0e; largest |Gram - identity| = %.0e"
                                           % (N, p, mix(N, p), least(N), len(start(N, p)), n - 1, np.abs(G - np.eye(N)).max()))
    for N in (12, 32):
        n, G = pages(N, start(N, 4, q=1)); print("BELOW    N = %2d, p = 4, every 4-set equally likely: pages alike %s (exactly %s); best reading %.2f in a hundred"
                                                % (N, Fr(float(G[0, 1])).limit_denominator(1000), 1 - 2 * c_sets(N, 4), 100 * best(G)))
    print("SURE     most places made sure by 1..14 at once: %s; fewest for 32 places: %d" % (", ".join(str(max(N for N in range(4, 200) if least(N) <= p)) for p in range(1, 15)), least(32)))


if __name__ == "__main__":
    main()
