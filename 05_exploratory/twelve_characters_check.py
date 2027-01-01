#!/usr/bin/env python3
"""
twelve_characters_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "the relative information of their position so that they're 12 unique
characters with each of them having 3 subordinates unique to their origin".
A  Relative position only: two points are the same character if some turn or flip of the whole figure carries one onto the other. How many characters are there,
   and how many different workers (each point has three, 120 degrees apart, the same three directions for all), when something more is given?
B  One way (this side's) to give the 12 and their 3 a job in the six arrangements: a character is an arrangement x together with one of the two triangles;
   its three workers are the three arrangements of that triangle, each taking x somewhere.
usage: python3 twelve_characters_check.py        No marks were written: plain geometry and counting.
"""
import itertools
import numpy as np
from twelve_test import CROSS, M, ODD, TIPS, WAYS

PTS = CROSS + TIPS; turn = lambda p: (-p[1], p[0] + p[1]); flip = lambda p: (p[1], p[0])      # a sixth of a turn; a mirror


def moves():
    out = []
    for f, k in itertools.product((0, 1), range(6)):
        def g(p, f=f, k=k):
            p = flip(p) if f else p
            for _ in range(k): p = turn(p)
            return p
        out.append((f, g))
    return out


def kinds(things, G): return len({min(tuple(map(g, t)) for g in G) for t in things})


def main():
    all_ = moves(); assert all({g(p) for p in PTS} == set(PTS) for _, g in all_); W = [(p, w) for p in PTS for w in WAYS]; first = TIPS[0]
    ways = lambda g: {g(w) for w in WAYS} == set(WAYS); cr = CROSS[0]
    for nm, ok in (("nothing more", lambda f, g: True), ("the middle marked", lambda f, g: g((0, 0)) == (0, 0)), ("a way round", lambda f, g: not f), ("one tip first", lambda f, g: g(first) == first), ("one crossing first", lambda f, g: g(cr) == cr), ("one first, and a way round", lambda f, g: g(first) == first and not f)):
        G = [g for f, g in all_ if ok(f, g)]; K = [g for g in G if ways(g)]
        print("given %-27s bare points: %2d different of 12;  with the three directions there: %2d of 12, and %2d of 36 workers" % (nm + ":", kinds([(p,) for p in PTS], G), kinds([(p,) for p in PTS], K), kinds(W, K)))
    C = [(x, t) for x in range(6) for t in (0, 1)]; J = {(x, t): [int(M[x, y]) for y in range(6) if ODD[y] == t] for x, t in C}
    print("B: characters %d, workers %d, all different meetings: %s" % (len(C), sum(map(len, J.values())), len({(x, y) for x, t in C for y in range(6) if ODD[y] == t}) == 36))
    print("   each character's three workers lead to the three corners of one triangle: %s; each of the six is reached by %s workers" % (all(len(set(v)) == 3 and len({int(ODD[z]) for z in v}) == 1 for v in J.values()), sorted({sum(v.count(z) for v in J.values()) for z in range(6)})))


if __name__ == "__main__":
    main()
